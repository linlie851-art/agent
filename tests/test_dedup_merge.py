"""合并裁决测试（M4-2）。

M4-1 把"同一篇论文的多条候选"分了组，这一层要把组压成**一条**记录。
难点不在合并本身，而在**字段冲突时听谁的**：A 源说 2023 年、B 源说 2024 年，
写谁进库？

所以每条裁决都必须是确定性的、写死在代码里的规则，并且能在测试里逐条钉住。
"可解释"在这里不是形容词，是验收标准（答辩会被问"凭什么这个标题"）。
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from paper_evidence_qa.dedup.merge import merge_candidates, merge_group
from paper_evidence_qa.schemas import DocType, OAStatus, PaperRecord, SourceName
from paper_evidence_qa.sources.base import SourceCandidate
from paper_evidence_qa.sources.normalize import derive_paper_id

NOW = datetime(2026, 9, 1, 8, 0, 0, tzinfo=timezone.utc)
LATER = NOW + timedelta(days=30)


def make_candidate(
    *,
    source: SourceName,
    doi: str | None = None,
    arxiv_id: str | None = None,
    title: str = "A Survey of Retrieval Augmented Generation",
    year: int | None = 2024,
    authors: tuple[str, ...] = ("Zhang San",),
    abstract: str | None = None,
    doc_type: DocType = DocType.OTHER,
    venue: str | None = None,
    oa_status: OAStatus = OAStatus.UNKNOWN,
    oa_url: str | None = None,
    citation_count: int | None = None,
    license: str | None = None,
    upstream_id: str | None = None,
    first_seen_at: datetime = NOW,
    last_refreshed_at: datetime = NOW,
) -> SourceCandidate:
    """构造一条合法候选。

    ``paper_id`` 用 M2 的真实规则派生（而不是硬编码占位值），
    这样"合并后 ID 是否复用 M2 规则"才测得出真东西。
    """
    try:
        paper_id = derive_paper_id(doi=doi, arxiv_id=arxiv_id, title=title, year=year)
    except ValueError:
        paper_id = "ppr_0000000000000000"  # 无标识的极端情况，仅本文件兜底用

    paper = PaperRecord(
        paper_id=paper_id,
        title=title,
        authors=list(authors),
        year=year,
        venue=venue,
        doi=doi,
        arxiv_id=arxiv_id,
        abstract=abstract,
        doc_type=doc_type,
        sources=[source],
        oa_status=oa_status,
        oa_url=oa_url,
        citation_count=citation_count,
        first_seen_at=first_seen_at,
        last_refreshed_at=last_refreshed_at,
    )
    return SourceCandidate(paper=paper, upstream_id=upstream_id, license=license)


# ---------------------------------------------------------------- 基本行为
def test_single_candidate_is_returned_as_is() -> None:
    """单条组不做任何重建：没有冲突就没有裁决，原对象直接返回。

    重建一条"看起来一样"的记录是有代价的——漏抄一个字段就丢信息，
    而且会让人误以为发生过合并。
    """
    only = make_candidate(source=SourceName.OPENALEX, doi="10.1234/abc")

    result = merge_group([only])

    assert result.candidate is only
    assert result.absorbed == 0
    assert result.decisions == ()


def test_empty_group_is_rejected() -> None:
    """空组是调用方 bug（分组不可能产出空组），明确报错而不是返回空记录。"""
    with pytest.raises(ValueError):
        merge_group([])


def test_two_candidates_with_same_doi_merge_into_one() -> None:
    a = make_candidate(source=SourceName.CROSSREF, doi="10.1234/abc")
    b = make_candidate(source=SourceName.OPENALEX, doi="10.1234/abc")

    result = merge_group([a, b])

    assert result.absorbed == 1
    assert result.paper.sources == [SourceName.CROSSREF, SourceName.OPENALEX]
    assert result.paper.doi == "10.1234/abc"


# ---------------------------------------------------------------- 字段裁决
def test_title_prefers_non_preprint_source() -> None:
    """标题取**非预印本源**的：期刊/会议版是定稿，arXiv 版是投稿版。

    arXiv 版标题常带 "Preprint" 后缀或旧副标题，不能进最终引用。
    """
    preprint = make_candidate(
        source=SourceName.ARXIV,
        arxiv_id="2401.00001",
        title="Retrieval Augmented Generation: A Preprint Draft",
        doc_type=DocType.PREPRINT,
    )
    published = make_candidate(
        source=SourceName.CROSSREF,
        doi="10.1234/abc",
        arxiv_id="2401.00001",
        title="Retrieval Augmented Generation: A Survey",
        doc_type=DocType.JOURNAL_ARTICLE,
    )

    result = merge_group([preprint, published])

    assert result.paper.title == "Retrieval Augmented Generation: A Survey"


def test_authors_take_the_longest_list() -> None:
    """作者取最长列表：短列表通常是上游截断成 "et al." 的结果。"""
    short = make_candidate(
        source=SourceName.ARXIV, arxiv_id="2401.00001", authors=("Zhang San",)
    )
    full = make_candidate(
        source=SourceName.OPENALEX,
        arxiv_id="2401.00001",
        authors=("Zhang San", "Li Si", "Wang Wu"),
    )

    result = merge_group([short, full])

    assert result.paper.authors == ["Zhang San", "Li Si", "Wang Wu"]


def test_year_takes_the_earliest() -> None:
    """年份取最早：预印本先出现，期刊晚一年。

    取"最早"还有一个好处——后续再检索到新源时，年份只可能变小或不变，
    不会因为多源加入而反复漂移。
    """
    preprint = make_candidate(source=SourceName.ARXIV, arxiv_id="2401.00001", year=2023)
    journal = make_candidate(
        source=SourceName.CROSSREF, doi="10.1234/abc", arxiv_id="2401.00001", year=2024
    )

    result = merge_group([preprint, journal])

    assert result.paper.year == 2023


def test_year_is_none_when_all_candidates_lack_it() -> None:
    """全都没有年份就留空，不许瞎猜（比如填当前年）。"""
    a = make_candidate(source=SourceName.OPENALEX, doi="10.1234/abc", year=None)
    b = make_candidate(source=SourceName.CROSSREF, doi="10.1234/abc", year=None)

    assert merge_group([a, b]).paper.year is None


def test_abstract_takes_the_longest() -> None:
    """摘要取最长：各源截断程度不同，最长的那条信息最全。"""
    short = make_candidate(
        source=SourceName.ARXIV, arxiv_id="2401.00001", abstract="短摘要。"
    )
    long = make_candidate(
        source=SourceName.OPENALEX,
        arxiv_id="2401.00001",
        abstract="更完整的长摘要，覆盖了方法、数据与结论三个部分。",
    )

    result = merge_group([short, long])

    assert result.paper.abstract == "更完整的长摘要，覆盖了方法、数据与结论三个部分。"


def test_doc_type_follows_fixed_priority() -> None:
    """类型按固定优先级取：综述 > 会议 > 期刊 > 预印本 > 其它。

    预印本排最后，因为论文正式发表后 arXiv 记录不会撤销——
    留着 preprint 标记会让"这是预印本"的误判传下去。
    """
    preprint = make_candidate(
        source=SourceName.ARXIV,
        arxiv_id="2401.00001",
        doc_type=DocType.PREPRINT,
    )
    conference = make_candidate(
        source=SourceName.SEMANTIC_SCHOLAR,
        arxiv_id="2401.00001",
        doc_type=DocType.CONFERENCE_PAPER,
    )

    result = merge_group([preprint, conference])

    assert result.paper.doc_type is DocType.CONFERENCE_PAPER


def test_citation_count_takes_the_max() -> None:
    """引用数取最大值：各源统计口径不同，最大值最接近真实传播广度。"""
    a = make_candidate(
        source=SourceName.OPENALEX, arxiv_id="2401.00001", citation_count=120
    )
    b = make_candidate(
        source=SourceName.SEMANTIC_SCHOLAR, arxiv_id="2401.00001", citation_count=98
    )
    c = make_candidate(source=SourceName.CROSSREF, arxiv_id="2401.00001")

    result = merge_group([a, b, c])

    assert result.paper.citation_count == 120


def test_sources_are_unioned_in_first_seen_order() -> None:
    """来源取并集并保持首次出现顺序，便于追溯"这条记录由哪几个源拼出来"。"""
    a = make_candidate(source=SourceName.OPENALEX, arxiv_id="2401.00001")
    b = make_candidate(source=SourceName.ARXIV, arxiv_id="2401.00001")
    c = make_candidate(source=SourceName.OPENALEX, arxiv_id="2401.00001")

    result = merge_group([a, b, c])

    assert result.paper.sources == [SourceName.OPENALEX, SourceName.ARXIV]


def test_first_seen_and_last_refreshed_take_extremes() -> None:
    """首次见到取最早，最后刷新取最晚——两个时间戳的语义方向相反。"""
    early = make_candidate(
        source=SourceName.OPENALEX,
        arxiv_id="2401.00001",
        first_seen_at=NOW,
        last_refreshed_at=NOW,
    )
    late = make_candidate(
        source=SourceName.ARXIV,
        arxiv_id="2401.00001",
        first_seen_at=LATER,
        last_refreshed_at=LATER,
    )

    result = merge_group([early, late])

    assert result.paper.first_seen_at == NOW
    assert result.paper.last_refreshed_at == LATER


# ---------------------------------------------------------------- 开放获取
def test_open_access_wins_when_one_candidate_has_download_url() -> None:
    """只要有一条"明确开放且有链接"，合并后就按开放处理。

    理由：某源说 closed 往往只是"没查"，而"有链接"是可验证的事实。
    M3 还会再过一遍合规四关卡，这里不会因此放开下载。
    """
    closed = make_candidate(
        source=SourceName.CROSSREF, doi="10.1234/abc", oa_status=OAStatus.CLOSED
    )
    opened = make_candidate(
        source=SourceName.OPENALEX,
        arxiv_id="2401.00001",
        doi="10.1234/abc",
        oa_status=OAStatus.OPEN,
        oa_url="https://example.org/paper.pdf",
        license="cc-by",
    )

    result = merge_group([closed, opened])

    assert result.paper.oa_status is OAStatus.OPEN
    assert result.paper.oa_url == "https://example.org/paper.pdf"
    assert result.candidate.license == "cc-by"


def test_license_falls_back_to_another_candidate_when_open_one_lacks_it() -> None:
    """开放那条没给许可证，另一条给了 cc-by → 用 cc-by。

    M3 的合规判定要求许可证在白名单内。若只认"开放那条"的许可证，
    OpenAlex 常把许可证留空，结果就是"能下的论文被判成不能下"。
    """
    opened = make_candidate(
        source=SourceName.OPENALEX,
        arxiv_id="2401.00001",
        oa_status=OAStatus.OPEN,
        oa_url="https://example.org/paper.pdf",
    )
    licensed = make_candidate(
        source=SourceName.CROSSREF,
        doi="10.1234/abc",
        arxiv_id="2401.00001",
        oa_status=OAStatus.CLOSED,
        license="cc-by",
    )

    result = merge_group([opened, licensed])

    assert result.candidate.license == "cc-by"


def test_group_without_open_candidate_stays_closed_and_url_less() -> None:
    """全组都没有可下载链接 → closed 且 oa_url 为空。

    这条同时守住了 `PaperRecord` 的跨字段校验：closed 带 url、open 无 url 都会炸。
    """
    a = make_candidate(source=SourceName.CROSSREF, doi="10.1234/abc", oa_status=OAStatus.CLOSED)
    b = make_candidate(source=SourceName.OPENALEX, doi="10.1234/abc", oa_status=OAStatus.CLOSED)

    result = merge_group([a, b])

    assert result.paper.oa_status is OAStatus.CLOSED
    assert result.paper.oa_url is None


def test_unknown_dominates_closed_when_no_url_exists() -> None:
    """既没 open 又没全 closed 时留 unknown：unknown 比 closed 更诚实。

    写 closed 等于断言"确定拿不到"，而我们并没有这个证据。
    """
    closed = make_candidate(source=SourceName.CROSSREF, doi="10.1234/abc", oa_status=OAStatus.CLOSED)
    unknown = make_candidate(source=SourceName.OPENALEX, doi="10.1234/abc")

    assert merge_group([closed, unknown]).paper.oa_status is OAStatus.UNKNOWN


# ---------------------------------------------------------------- paper_id 规则
def test_merged_paper_id_reuses_m2_derive_rule_with_doi() -> None:
    """合并后的 ``paper_id`` 必须等于 M2 对 DOI 派生的结果。

    这是"不引入第三套 ID 算法"的硬断言：M4 只决定"写哪条字段"，
    ID 怎么算始终只有一份实现。若哪天有人在这里加了新规则，这条会红。
    """
    a = make_candidate(source=SourceName.CROSSREF, doi="10.1234/abc")
    b = make_candidate(source=SourceName.OPENALEX, doi="10.1234/abc")

    result = merge_group([a, b])

    assert result.paper.paper_id == derive_paper_id(doi="10.1234/abc")


def test_merged_paper_id_prefers_doi_over_arxiv_when_both_present() -> None:
    """组内同时有 DOI 与 arXiv ID 时，ID 由 DOI 决定（DOI 优先级更高）。"""
    arxiv_only = make_candidate(source=SourceName.ARXIV, arxiv_id="2401.00001")
    both = make_candidate(
        source=SourceName.OPENALEX, doi="10.1234/abc", arxiv_id="2401.00001"
    )

    result = merge_group([arxiv_only, both])

    assert result.paper.paper_id == derive_paper_id(doi="10.1234/abc")
    assert result.paper.paper_id != derive_paper_id(arxiv_id="2401.00001")


# ---------------------------------------------------------------- 可解释性
def test_merge_records_a_decision_for_every_resolved_field() -> None:
    """每个被裁决的字段都要留一条 trace，说明"取了这个值、为什么"。

    答辩现场被问"标题为什么是这条"时，答案应该在代码里查得到，而不是靠回忆。
    """
    a = make_candidate(
        source=SourceName.ARXIV,
        arxiv_id="2401.00001",
        title="Preprint Title",
        year=2023,
        doc_type=DocType.PREPRINT,
    )
    b = make_candidate(
        source=SourceName.CROSSREF,
        doi="10.1234/abc",
        arxiv_id="2401.00001",
        title="Published Title",
        year=2024,
        doc_type=DocType.JOURNAL_ARTICLE,
        citation_count=42,
    )

    result = merge_group([a, b])

    trace = {decision.field: decision for decision in result.decisions}
    assert {"paper_id", "title", "year", "doc_type", "oa_status", "citation_count"} <= set(trace)
    assert trace["title"].value == "Published Title"
    assert trace["title"].origin is SourceName.CROSSREF
    assert all(decision.rule for decision in result.decisions)
    assert trace["year"].value == 2023


# ---------------------------------------------------------------- 编排
def test_merge_candidates_returns_one_result_per_group() -> None:
    """端到端：分组 + 合并，输出条数等于去重后的组数。"""
    same = [
        make_candidate(source=SourceName.OPENALEX, arxiv_id="2401.00001"),
        make_candidate(source=SourceName.ARXIV, arxiv_id="2401.00001"),
    ]
    other = make_candidate(
        source=SourceName.CROSSREF,
        doi="10.9999/zzz",
        title="A Completely Different Paper",
    )

    results = merge_candidates([*same, other])

    assert len(results) == 2
    assert results[0].absorbed == 1
    assert results[1].absorbed == 0
