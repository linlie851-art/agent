"""版本族识别测试（M4-3）。

M4-1/M4-2 解决"是不是同一篇"——判定为同一篇就合并成一条。这一层解决另一个
问题：**两篇不同的论文，是不是同一项工作的不同版本**（预印本 → 会议版 → 期刊版）。

两者方向相反，混在一起会同时犯两种错：

- 把预印本和期刊版合成一条 → 丢掉版本信息，读者不知道哪个是定稿；
- 把同一篇论文的多源记录当成不同版本 → 证据重复计数。

**这一层最危险的信号是"标题相似"。** 学术标题高度模板化，不同团队撞名是常态：
真实检索里有两篇都叫 LongRAG 的论文（Ziyan Jiang 等 与 Qi Zhao 等，2024 年），
关键词相似度 0.40——如果按"关键词相似 + DOI 不同"建族，这两篇会被并成一族。
但它们的作者重叠是 0.00。所以**作者才是主判据，标题只是门槛**。
"""

from __future__ import annotations

from datetime import datetime, timezone

import pytest

from paper_evidence_qa.dedup.versions import (
    AUTHOR_OVERLAP_THRESHOLD,
    YEAR_GAP_LIMIT,
    VersionGroup,
    author_surnames,
    find_version_groups,
    title_keywords,
    version_type_of,
)
from paper_evidence_qa.schemas import (
    DocType,
    OAStatus,
    PaperRecord,
    SourceName,
    VersionType,
)

NOW = datetime(2026, 12, 1, 8, 0, 0, tzinfo=timezone.utc)


def _pid(number: int) -> str:
    """构造格式合法的确定性 paper_id（契约要求 16 位小写十六进制）。"""
    return f"ppr_{number:016x}"


def make_version_paper(
    number: int,
    *,
    title: str,
    authors: list[str],
    year: int | None = 2024,
    doi: str | None = None,
    arxiv_id: str | None = None,
    venue: str | None = None,
    doc_type: DocType = DocType.OTHER,
    sources: tuple[SourceName, ...] = (SourceName.ARXIV,),
    citation_count: int | None = None,
) -> PaperRecord:
    """构造一篇用于版本族判定的论文。

    默认 ``oa_status=UNKNOWN``：``PaperRecord`` 禁止 open 无链接、closed 带链接，
    UNKNOWN 是唯一不触发跨字段校验的状态，适合只关心版本关系的用例。
    """
    return PaperRecord(
        paper_id=_pid(number),
        title=title,
        authors=authors,
        year=year,
        venue=venue,
        doi=doi,
        arxiv_id=arxiv_id,
        doc_type=doc_type,
        sources=list(sources),
        oa_status=OAStatus.UNKNOWN,
        citation_count=citation_count,
        first_seen_at=NOW,
        last_refreshed_at=NOW,
    )


# ---------------------------------------------------------------- 作者姓氏提取


class TestAuthorSurnames:
    """作者是主判据，提取得准，否则整层判定都歪。"""

    def test_takes_last_token_of_normal_name(self) -> None:
        """``Given Family`` 格式取最后一段。"""
        assert author_surnames(["Ziyan Jiang", "Xueguang Ma"]) == {"jiang", "ma"}

    def test_handles_comma_reversed_format(self) -> None:
        """部分源用 ``Family, Given``，取逗号前那段，不能取最后一段。

        真实数据里这个格式差异会让同一作者被算成两个人（重叠率凭空掉一半）。
        """
        assert author_surnames(["Jiang, Ziyan"]) == {"jiang"}

    def test_drops_organizational_pseudo_authors(self) -> None:
        """版权行/机构名会被上游当成作者塞进列表，必须剔除。

        真实案例：ACL Anthology 的某条记录作者首项是
        ``Association for Computational Linguistics 2025`` —— 留着会稀释重叠率，
        让本该同族的两条记录掉到阈值以下。
        """
        surnames = author_surnames(
            ["Association for Computational Linguistics 2025", "Alex Laitenberger"]
        )
        assert surnames == {"laitenberger"}

    def test_case_and_whitespace_normalized(self) -> None:
        """大小写与多余空格不影响匹配。"""
        assert author_surnames(["  JIANG ,  Ziyan "]) == {"jiang"}

    def test_empty_list_returns_empty_set(self) -> None:
        """没有作者信息时不炸，返回空集（后续按"无证据"处理）。"""
        assert author_surnames([]) == set()


# ---------------------------------------------------------------- 标题关键词


class TestTitleKeywords:
    def test_drops_stopwords_keeps_content_words(self) -> None:
        """介词、冠词等虚词不参与相似度，否则所有英文标题都会天然相似。"""
        keywords = title_keywords("Retrieval-Augmented Generation for Long Documents")
        assert "retrieval" in keywords
        assert "generation" in keywords
        assert "for" not in keywords

    def test_empty_title_returns_empty_set(self) -> None:
        assert title_keywords("") == set()


# ---------------------------------------------------------------- 版本形态判定


class TestVersionTypeOf:
    def test_arxiv_doi_wins_over_contradicting_doc_type(self) -> None:
        """``10.48550`` 是 arXiv 自分配 DOI，出现即说明这是预印本。

        有些源把 arXiv 记录标成 conference（它投过会），但我们在意的是
        "这条记录本身是哪个形态"，arXiv DOI 是比 doc_type 更硬的证据。
        """
        paper = make_version_paper(
            1,
            title="T",
            authors=["A B"],
            doi="10.48550/arxiv.2406.15319",
            doc_type=DocType.CONFERENCE_PAPER,
        )
        assert version_type_of(paper) is VersionType.PREPRINT

    def test_conference_doc_type(self) -> None:
        paper = make_version_paper(
            1, title="T", authors=["A B"], doc_type=DocType.CONFERENCE_PAPER
        )
        assert version_type_of(paper) is VersionType.CONFERENCE

    def test_journal_doc_type(self) -> None:
        paper = make_version_paper(
            1, title="T", authors=["A B"], doc_type=DocType.JOURNAL_ARTICLE
        )
        assert version_type_of(paper) is VersionType.JOURNAL

    def test_venue_proceedings_implies_conference(self) -> None:
        """doc_type 缺省时，会议名是最直接的线索。"""
        paper = make_version_paper(
            1,
            title="T",
            authors=["A B"],
            venue="Proceedings of the 2024 Conference on Empirical Methods",
            doc_type=DocType.OTHER,
        )
        assert version_type_of(paper) is VersionType.CONFERENCE

    def test_venue_journal_implies_journal(self) -> None:
        paper = make_version_paper(
            1,
            title="T",
            authors=["A B"],
            venue="IEEE Transactions on Knowledge and Data Engineering",
            doc_type=DocType.OTHER,
        )
        assert version_type_of(paper) is VersionType.JOURNAL

    def test_arxiv_source_only_implies_preprint(self) -> None:
        """没有任何 DOI/venue 线索，但来源只有 arXiv → 预印本。"""
        paper = make_version_paper(
            1,
            title="T",
            authors=["A B"],
            sources=(SourceName.ARXIV,),
            doc_type=DocType.OTHER,
        )
        assert version_type_of(paper) is VersionType.PREPRINT


# ---------------------------------------------------------------- 建族：真族


class TestFindVersionGroups:
    def test_preprint_and_conference_version_form_one_group(self) -> None:
        """典型版本族：预印本投中会议，标题加了副标题、作者补了一人。"""
        preprint = make_version_paper(
            1,
            title="LongRAG: Enhancing Retrieval-Augmented Generation with Long-context LLMs",
            authors=["Ziyan Jiang", "Xueguang Ma", "Wenhu Chen"],
            year=2024,
            arxiv_id="2406.15319",
            doc_type=DocType.PREPRINT,
        )
        conference = make_version_paper(
            2,
            title="LongRAG: A Dual-Perspective Retrieval-Augmented Generation Paradigm",
            authors=["Ziyan Jiang", "Xueguang Ma", "Wenhu Chen"],
            year=2024,
            doi="10.18653/v1/2024.emnlp-main.1259",
            doc_type=DocType.CONFERENCE_PAPER,
        )

        groups = find_version_groups([preprint, conference])

        assert len(groups) == 1
        assert {paper.paper_id for paper in groups[0].members} == {
            preprint.paper_id,
            conference.paper_id,
        }

    def test_three_member_family_preprint_conference_journal(self) -> None:
        """预印本 → 会议版 → 期刊版，一个族三个成员。"""
        common_authors = ["Ziyan Jiang", "Xueguang Ma", "Wenhu Chen", "Chen Wang"]
        family = [
            make_version_paper(
                1,
                title="Retrieval Augmented Generation for Long Documents",
                authors=common_authors,
                year=2023,
                arxiv_id="2306.00001",
                doc_type=DocType.PREPRINT,
            ),
            make_version_paper(
                2,
                title="Retrieval-Augmented Generation for Long Documents",
                authors=common_authors,
                year=2024,
                doi="10.18653/v1/2024.emnlp-main.1",
                doc_type=DocType.CONFERENCE_PAPER,
            ),
            make_version_paper(
                3,
                title="Retrieval Augmented Generation for Very Long Documents",
                authors=common_authors,
                year=2025,
                doi="10.1109/tkde.2025.1234567",
                doc_type=DocType.JOURNAL_ARTICLE,
            ),
        ]

        groups = find_version_groups(family)

        assert len(groups) == 1
        assert len(groups[0].members) == 3
        assert [relation.version_type for relation in groups[0].relations] == [
            VersionType.PREPRINT,
            VersionType.CONFERENCE,
            VersionType.JOURNAL,
        ]


# ---------------------------------------------------------------- 建族：假族必须拒绝


class TestRefusesFalseFamilies:
    def test_same_acronym_different_authors_is_not_a_family(self) -> None:
        """**这是本层最重要的用例。**

        真实检索里有两篇论文都叫 LongRAG，同年、同主题、关键词相似度 0.40，
        但出自两个完全不同的团队（作者重叠 0.00）。标题相似不能作为判据，
        否则会把两个独立工作合成一族，导致"独立证据"被误判成"同一工作的多版本"。
        """
        our_longrag = make_version_paper(
            1,
            title="LongRAG: Enhancing Retrieval-Augmented Generation with Long-context LLMs",
            authors=["Ziyan Jiang", "Xueguang Ma", "Wenhu Chen"],
            year=2024,
            arxiv_id="2406.15319",
            doc_type=DocType.PREPRINT,
        )
        other_longrag = make_version_paper(
            2,
            title="LongRAG: A Dual-Perspective Retrieval-Augmented Generation Paradigm",
            authors=["Qi Zhao", "Ruobing Wang", "Yukuo Cen"],
            year=2024,
            doi="10.18653/v1/2024.emnlp-main.1259",
            doc_type=DocType.CONFERENCE_PAPER,
        )

        assert find_version_groups([our_longrag, other_longrag]) == []

    def test_same_authors_completely_different_title_is_not_a_family(self) -> None:
        """同一作者的两项不同工作：作者全同但标题无交集 → 不是版本关系。

        这是"作者优先"策略必须配一个标题门槛的原因——否则一位作者的所有论文
        会被串成一条链。
        """
        first = make_version_paper(
            1,
            title="Graph Neural Networks for Molecular Property Prediction",
            authors=["Wei Zhang", "Hao Liu"],
            year=2024,
            doc_type=DocType.CONFERENCE_PAPER,
        )
        second = make_version_paper(
            2,
            title="Retrieval Augmented Generation for Long Documents",
            authors=["Wei Zhang", "Hao Liu"],
            year=2024,
            doc_type=DocType.JOURNAL_ARTICLE,
        )

        assert find_version_groups([first, second]) == []

    def test_year_gap_beyond_limit_is_not_a_family(self) -> None:
        """同一作者隔了三年以上的同名工作，通常是续作而不是版本。"""
        older = make_version_paper(
            1,
            title="Retrieval Augmented Generation for Long Documents",
            authors=["Wei Zhang", "Hao Liu"],
            year=2019,
            doc_type=DocType.CONFERENCE_PAPER,
        )
        newer = make_version_paper(
            2,
            title="Retrieval Augmented Generation for Long Documents",
            authors=["Wei Zhang", "Hao Liu"],
            year=2019 + YEAR_GAP_LIMIT + 1,
            doc_type=DocType.JOURNAL_ARTICLE,
        )

        assert find_version_groups([older, newer]) == []

    def test_chain_does_not_transitively_merge(self) -> None:
        """链式陷阱：A~B、B~C 各自成立，但 A~C 不成立 → 不能把三者并成一族。

        朴素并查集会无条件传递，把 A 和 C 并进同一连通分量，尽管它们的
        作者重叠只有 0.25。必须逐对验证后才允许挂靠。
        """
        a = make_version_paper(
            1,
            title="Graph Retrieval Augmented Generation for Long Documents",
            authors=["Alice Smith", "Bob Lee"],
            year=2023,
            doc_type=DocType.PREPRINT,
        )
        b = make_version_paper(
            2,
            title="Retrieval Augmented Generation for Long Documents",
            authors=["Alice Smith", "Bob Lee", "Carol Wang"],
            year=2024,
            doc_type=DocType.CONFERENCE_PAPER,
        )
        c = make_version_paper(
            3,
            title="Query Planning for Retrieval Augmented Generation",
            authors=["Bob Lee", "Carol Wang", "Dan Chen"],
            year=2025,
            doc_type=DocType.JOURNAL_ARTICLE,
        )

        groups = find_version_groups([a, b, c])

        assert len(groups) == 1
        assert {paper.paper_id for paper in groups[0].members} == {
            a.paper_id,
            b.paper_id,
        }
        # c 不能因为与 b 相似就被拖进族里
        assert all(c.paper_id not in {p.paper_id for p in g.members} for g in groups)


# ---------------------------------------------------------------- 权威版本


class TestCanonicalVersion:
    def test_conference_beats_preprint(self) -> None:
        """正式发表版优先于预印本——用户已确认的规则。"""
        preprint = make_version_paper(
            1,
            title="Retrieval Augmented Generation for Long Documents",
            authors=["Wei Zhang", "Hao Liu"],
            year=2023,
            arxiv_id="2306.00001",
            doc_type=DocType.PREPRINT,
        )
        conference = make_version_paper(
            2,
            title="Retrieval Augmented Generation for Long Documents",
            authors=["Wei Zhang", "Hao Liu"],
            year=2024,
            doi="10.18653/v1/2024.emnlp-main.1",
            doc_type=DocType.CONFERENCE_PAPER,
        )

        group = find_version_groups([preprint, conference])[0]

        assert group.canonical is not None
        assert group.canonical.paper_id == conference.paper_id

    def test_journal_beats_conference(self) -> None:
        """期刊版通常是会议版的扩写定稿，优先级更高。"""
        conference = make_version_paper(
            1,
            title="Retrieval Augmented Generation for Long Documents",
            authors=["Wei Zhang", "Hao Liu"],
            year=2024,
            doi="10.18653/v1/2024.emnlp-main.1",
            doc_type=DocType.CONFERENCE_PAPER,
        )
        journal = make_version_paper(
            2,
            title="Retrieval Augmented Generation for Long Documents",
            authors=["Wei Zhang", "Hao Liu"],
            year=2025,
            doi="10.1109/tkde.2025.1234567",
            doc_type=DocType.JOURNAL_ARTICLE,
        )

        group = find_version_groups([conference, journal])[0]

        assert group.canonical is not None
        assert group.canonical.paper_id == journal.paper_id

    def test_canonical_ignores_citation_count(self) -> None:
        """引用数不参与权威版本选择。

        预印本常因发布早而引用更多，但"传播广"不等于"版本权威"。
        这条用例钉住：正式版即使引用少，仍是 canonical。
        """
        preprint = make_version_paper(
            1,
            title="Retrieval Augmented Generation for Long Documents",
            authors=["Wei Zhang", "Hao Liu"],
            year=2023,
            arxiv_id="2306.00001",
            doc_type=DocType.PREPRINT,
            citation_count=500,
        )
        journal = make_version_paper(
            2,
            title="Retrieval Augmented Generation for Long Documents",
            authors=["Wei Zhang", "Hao Liu"],
            year=2025,
            doi="10.1109/tkde.2025.1234567",
            doc_type=DocType.JOURNAL_ARTICLE,
            citation_count=3,
        )

        group = find_version_groups([preprint, journal])[0]

        assert group.canonical is not None
        assert group.canonical.paper_id == journal.paper_id

    def test_exactly_one_canonical_per_group(self) -> None:
        """契约要求族内至多一个 ``is_canonical=True``，本层保证恰好一个。"""
        family = [
            make_version_paper(
                index,
                title="Retrieval Augmented Generation for Long Documents",
                authors=["Wei Zhang", "Hao Liu"],
                year=2023 + index - 1,
                doc_type=doc_type,
            )
            for index, doc_type in enumerate(
                [DocType.PREPRINT, DocType.CONFERENCE_PAPER], start=1
            )
        ]

        group = find_version_groups(family)[0]

        assert sum(1 for relation in group.relations if relation.is_canonical) == 1


# ---------------------------------------------------------------- 输出契约


class TestOutputContract:
    def test_single_paper_produces_no_group(self) -> None:
        """没有兄弟版本就不建族。``version_group_id`` 留空表示"独立一篇"，
        比给每篇都编一个只含自己的族更有信息量。"""
        paper = make_version_paper(
            1,
            title="Retrieval Augmented Generation for Long Documents",
            authors=["Wei Zhang"],
            doc_type=DocType.PREPRINT,
        )

        assert find_version_groups([paper]) == []

    def test_empty_input_returns_empty_list(self) -> None:
        assert find_version_groups([]) == []

    def test_group_id_is_deterministic_and_prefixed(self) -> None:
        """同一批输入两次调用必须得到同一个 ``vgr_`` 标识，否则落库会重复建族。"""
        family = [
            make_version_paper(
                1,
                title="Retrieval Augmented Generation for Long Documents",
                authors=["Wei Zhang", "Hao Liu"],
                year=2023,
                arxiv_id="2306.00001",
                doc_type=DocType.PREPRINT,
            ),
            make_version_paper(
                2,
                title="Retrieval Augmented Generation for Long Documents",
                authors=["Wei Zhang", "Hao Liu"],
                year=2024,
                doi="10.18653/v1/2024.emnlp-main.1",
                doc_type=DocType.CONFERENCE_PAPER,
            ),
        ]

        first = find_version_groups(family)[0].group_id
        second = find_version_groups(list(reversed(family)))[0].group_id

        assert first.startswith("vgr_")
        assert first == second, "输入顺序不应影响族标识"

    def test_every_member_has_one_relation_with_matching_group_id(self) -> None:
        """每个成员恰好一条关系记录，且 ``group_id`` 与所属族一致。"""
        family = [
            make_version_paper(
                1,
                title="Retrieval Augmented Generation for Long Documents",
                authors=["Wei Zhang", "Hao Liu"],
                year=2023,
                arxiv_id="2306.00001",
                doc_type=DocType.PREPRINT,
            ),
            make_version_paper(
                2,
                title="Retrieval Augmented Generation for Long Documents",
                authors=["Wei Zhang", "Hao Liu"],
                year=2024,
                doi="10.18653/v1/2024.emnlp-main.1",
                doc_type=DocType.CONFERENCE_PAPER,
            ),
        ]

        group = find_version_groups(family)[0]

        assert isinstance(group, VersionGroup)
        assert len(group.relations) == len(group.members) == 2
        assert {relation.paper_id for relation in group.relations} == {
            paper.paper_id for paper in group.members
        }
        assert all(relation.group_id == group.group_id for relation in group.relations)

    def test_relation_carries_evidence_and_confidence(self) -> None:
        """判定依据必须可回溯：答辩问"凭什么说这两篇同族"，答案在 relation 里。"""
        family = [
            make_version_paper(
                1,
                title="Retrieval Augmented Generation for Long Documents",
                authors=["Wei Zhang", "Hao Liu"],
                year=2023,
                arxiv_id="2306.00001",
                doc_type=DocType.PREPRINT,
            ),
            make_version_paper(
                2,
                title="Retrieval Augmented Generation for Long Documents",
                authors=["Wei Zhang", "Hao Liu"],
                year=2024,
                doi="10.18653/v1/2024.emnlp-main.1",
                doc_type=DocType.CONFERENCE_PAPER,
            ),
        ]

        group = find_version_groups(family)[0]

        for relation in group.relations:
            assert relation.relation_evidence
            assert 0.0 <= relation.confidence <= 1.0
        assert all(relation.confidence >= 0.6 for relation in group.relations)


def test_thresholds_are_frozen_values() -> None:
    """阈值一旦写进契约就必须稳定，改了等于改了判定标准，需升版本号。"""
    assert AUTHOR_OVERLAP_THRESHOLD == 0.5
    assert YEAR_GAP_LIMIT == 2
