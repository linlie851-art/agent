"""论文元数据链路测试。

为什么需要这条链路：M6 召回只带回 ``chunk_id`` 与 ``paper_id``（一个哈希），
M8 要做带引用的回答，必须能拼出「Pipitone 等 (2024), p.3」这种可读信息。
问题是 ``papers`` 表只记「入库了什么」（sha256、页数、块数），一个字都没记
「这篇是谁」。身份索引表（M4）设计的正是后者，却从没被入库流程调用过。

这里验证三件事：
1. 表结构能承载作者，且**存量库打开时自动补列**（不能要求用户重建库）；
2. 写入是累积语义——这轮没带作者，不能把上轮的作者抹掉；
3. 能按 ``paper_id`` 批量取元数据，给检索层一次性补齐所有命中。
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

from paper_evidence_qa.ingest.metadata import (
    ExtractedMetadata,
    parse_metadata,
    split_authors,
)
from paper_evidence_qa.schemas import PaperRecord
from paper_evidence_qa.storage.identity_store import IdentityStore, PaperMetadata
from tests.factories import make_paper


def paper(
    number: int,
    *,
    title: str = "Retrieval Augmented Generation for Long Documents",
    authors: list[str] | None = None,
    year: int | None = 2024,
    doi: str | None = None,
    arxiv_id: str | None = None,
) -> PaperRecord:
    return make_paper(
        paper_id=f"ppr_{number:016x}",
        title=title,
        authors=authors if authors is not None else ["Zhang San"],
        year=year,
        doi=doi,
        arxiv_id=arxiv_id,
        version_group_id=None,
    )


# ---------------------------------------------------------------- 表结构


class TestSchema:
    def test_authors_column_exists_on_fresh_db(self, tmp_path: Path) -> None:
        store = IdentityStore(tmp_path / "kb.sqlite3")
        try:
            columns = {
                row[1]
                for row in store._conn.execute("PRAGMA table_info(paper_identities)")
            }
            assert "authors" in columns
        finally:
            store.close()

    def test_legacy_table_without_authors_is_upgraded(self, tmp_path: Path) -> None:
        """模拟 M4 时代的旧库：没 authors 列，打开后要能用，不能报错。"""
        db = tmp_path / "legacy.sqlite3"
        conn = sqlite3.connect(db)
        conn.executescript(
            """
            CREATE TABLE paper_identities (
                paper_id         TEXT PRIMARY KEY,
                doi              TEXT,
                arxiv_id         TEXT,
                version_group_id TEXT,
                title            TEXT,
                year             INTEGER,
                updated_at       TEXT NOT NULL
            );
            """
        )
        conn.execute(
            "INSERT INTO paper_identities (paper_id, title, year, updated_at) "
            "VALUES ('ppr_0000000000000001', '旧库里的论文', 2023, '2024-01-01T00:00:00+00:00')"
        )
        conn.commit()
        conn.close()

        store = IdentityStore(db)
        try:
            columns = {
                row[1]
                for row in store._conn.execute("PRAGMA table_info(paper_identities)")
            }
            assert "authors" in columns

            cached = store.load_metadata(["ppr_0000000000000001"])
            assert cached["ppr_0000000000000001"].title == "旧库里的论文"
            assert cached["ppr_0000000000000001"].authors == ()
        finally:
            store.close()


# ---------------------------------------------------------------- 往返读写


class TestAuthorsRoundTrip:
    def test_authors_survive_save_and_load(self, tmp_path: Path) -> None:
        store = IdentityStore(tmp_path / "kb.sqlite3")
        try:
            record = paper(1, authors=["Nicholas Pipitone", "Xin Pan"])
            store.save_identities([record])

            metadata = store.load_metadata([record.paper_id])[record.paper_id]

            assert metadata.authors == ("Nicholas Pipitone", "Xin Pan")
        finally:
            store.close()

    def test_author_order_is_preserved(self, tmp_path: Path) -> None:
        """引用只展示第一作者，顺序错了会把通讯作者当第一作者。"""
        store = IdentityStore(tmp_path / "kb.sqlite3")
        try:
            record = paper(1, authors=["第一作者", "第二作者", "第三作者"])
            store.save_identities([record])

            metadata = store.load_metadata([record.paper_id])[record.paper_id]

            assert metadata.authors[0] == "第一作者"
        finally:
            store.close()

    def test_empty_authors_round_trip(self, tmp_path: Path) -> None:
        """PDF 里抽不到作者是常态，空元组要能存能读，不能变成 None。"""
        store = IdentityStore(tmp_path / "kb.sqlite3")
        try:
            record = paper(1, authors=[])
            store.save_identities([record])

            metadata = store.load_metadata([record.paper_id])[record.paper_id]

            assert metadata.authors == ()
        finally:
            store.close()


# ---------------------------------------------------------------- 累积语义


class TestAccumulateSemantics:
    def test_second_save_without_authors_keeps_previous(self, tmp_path: Path) -> None:
        """这轮只拿到标题，上轮拿到的作者不能因此失效。"""
        store = IdentityStore(tmp_path / "kb.sqlite3")
        try:
            record = paper(1, authors=["已知作者"])
            store.save_identities([record])

            store.save_identities([paper(1, authors=[])])

            metadata = store.load_metadata([record.paper_id])[record.paper_id]
            assert metadata.authors == ("已知作者",)
        finally:
            store.close()

    def test_new_authors_replace_old_when_present(self, tmp_path: Path) -> None:
        """新数据有作者时应当更新——补录的意义就在这里。"""
        store = IdentityStore(tmp_path / "kb.sqlite3")
        try:
            store.save_identities([paper(1, authors=["旧作者"])])
            store.save_identities([paper(1, authors=["新作者 A", "新作者 B"])])

            metadata = store.load_metadata(["ppr_0000000000000001"])
            assert metadata["ppr_0000000000000001"].authors == ("新作者 A", "新作者 B")
        finally:
            store.close()


# ---------------------------------------------------------------- 批量读取


class TestLoadMetadata:
    def test_returns_requested_ids_only(self, tmp_path: Path) -> None:
        store = IdentityStore(tmp_path / "kb.sqlite3")
        try:
            store.save_identities(
                [paper(1, title="论文一"), paper(2, title="论文二"), paper(3, title="论文三")]
            )

            metadata = store.load_metadata(
                ["ppr_0000000000000001", "ppr_0000000000000003"]
            )

            assert set(metadata) == {"ppr_0000000000000001", "ppr_0000000000000003"}
            assert metadata["ppr_0000000000000001"].title == "论文一"
        finally:
            store.close()

    def test_missing_ids_are_absent_not_none(self, tmp_path: Path) -> None:
        """查不到的 ID 直接不出现——让调用方能区分「没有记录」和「记录里是空值」。"""
        store = IdentityStore(tmp_path / "kb.sqlite3")
        try:
            store.save_identities([paper(1)])
            metadata = store.load_metadata(["ppr_0000000000000001", "ppr_ffffffffffffffff"])
            assert "ppr_ffffffffffffffff" not in metadata
        finally:
            store.close()

    def test_empty_request_returns_empty_dict(self, tmp_path: Path) -> None:
        store = IdentityStore(tmp_path / "kb.sqlite3")
        try:
            store.save_identities([paper(1)])
            assert store.load_metadata([]) == {}
        finally:
            store.close()

    def test_all_fields_present(self, tmp_path: Path) -> None:
        store = IdentityStore(tmp_path / "kb.sqlite3")
        try:
            record = paper(
                1,
                title="LegalBench-RAG",
                authors=["Nicholas Pipitone"],
                year=2024,
                doi="10.1234/abc",
                arxiv_id="2408.10343",
            )
            store.save_identities([record])

            metadata = store.load_metadata([record.paper_id])[record.paper_id]

            assert metadata == PaperMetadata(
                paper_id=record.paper_id,
                title="LegalBench-RAG",
                authors=("Nicholas Pipitone",),
                year=2024,
                doi="10.1234/abc",
                arxiv_id="2408.10343",
            )
        finally:
            store.close()


# ---------------------------------------------------------------- 从 PDF 提取


class TestTitleExtraction:
    """标题提取的准则是「宁可留空，不可填错」。

    引用里写错标题比不写更糟：读者会顺着错误标题去找一篇不存在的论文。
    """

    def test_uses_clean_pdf_title_when_available(self) -> None:
        info = {"Title": "LegalBench-RAG: A Benchmark for Retrieval-Augmented Generation"}
        result = parse_metadata("", info)
        assert result.title == "LegalBench-RAG: A Benchmark for Retrieval-Augmented Generation"

    def test_falls_back_to_first_page_heading(self) -> None:
        page = "Sector Rotation by Factor Model and Fundamental Analysis\nRunjia Yang, Beining Shi"
        result = parse_metadata(page, {"Title": ""})
        assert result.title == "Sector Rotation by Factor Model and Fundamental Analysis"

    def test_skips_proceedings_header(self) -> None:
        """实测：EMNLP 论文的首页首行是会议页眉，不是标题。跳过它继续找。"""
        page = (
            "Proceedings of the 2023 Conference on Empirical Methods in Natural Language Processing, pages 1-15\n"
            "The Real Title of This Paper\n"
        )
        result = parse_metadata(page, {"Title": ""})
        assert result.title == "The Real Title of This Paper"

    def test_skips_arxiv_stamp(self) -> None:
        page = "arXiv:2408.10343v1 [cs.CL] 19 Aug 2024\nA Paper About Retrieval\n"
        result = parse_metadata(page, {"Title": ""})
        assert result.title == "A Paper About Retrieval"

    def test_rejects_placeholder_title(self) -> None:
        result = parse_metadata("", {"Title": "untitled"})
        assert result.title is None

    def test_rejects_too_short_title(self) -> None:
        result = parse_metadata("", {"Title": "abc"})
        assert result.title is None

    def test_strips_whitespace_and_collapses_newlines(self) -> None:
        result = parse_metadata("", {"Title": "  A  Long\n Title Of Paper  "})
        assert result.title == "A Long Title Of Paper"

    def test_empty_input_yields_nothing(self) -> None:
        result = parse_metadata("", {})
        assert result == ExtractedMetadata()


class TestYearExtraction:
    def test_parses_creation_date(self) -> None:
        result = parse_metadata("", {"CreationDate": "D:20240821000529Z"})
        assert result.year == 2024

    def test_parses_creation_date_with_timezone(self) -> None:
        result = parse_metadata("", {"CreationDate": "D:20231207093833+08'00'"})
        assert result.year == 2023

    def test_ignores_out_of_range_year(self) -> None:
        result = parse_metadata("", {"CreationDate": "D:00010101000000Z"})
        assert result.year is None

    def test_ignores_garbage_date(self) -> None:
        result = parse_metadata("", {"CreationDate": "not a date"})
        assert result.year is None


class TestAuthorsExtraction:
    def test_splits_comma_separated(self) -> None:
        result = parse_metadata("", {"Author": "Nicholas Pipitone, Ghita Houir Alami"})
        assert result.authors == ("Nicholas Pipitone", "Ghita Houir Alami")

    def test_splits_semicolon_separated(self) -> None:
        assert split_authors("A B; C D") == ("A B", "C D")

    def test_splits_and_separated(self) -> None:
        assert split_authors("A B and C D") == ("A B", "C D")

    def test_empty_author_yields_empty_tuple(self) -> None:
        result = parse_metadata("", {"Author": "   "})
        assert result.authors == ()


class TestIdentifierExtraction:
    def test_finds_doi_in_text(self) -> None:
        page = "Published at https://doi.org/10.18653/v1/2024.emnlp-main.1 here"
        result = parse_metadata(page, {})
        assert result.doi == "10.18653/v1/2024.emnlp-main.1"

    def test_finds_arxiv_id_in_text(self) -> None:
        page = "arXiv:2408.10343v2 [cs.CL]"
        result = parse_metadata(page, {})
        assert result.arxiv_id == "2408.10343"

    def test_no_identifier_returns_none(self) -> None:
        result = parse_metadata("just some text without identifiers", {})
        assert result.doi is None
        assert result.arxiv_id is None

    def test_skips_copyright_line(self) -> None:
        """实测回归：EMNLP 首页第 2 行是版权行，形态极像标题。

        真实样本（data/files/5536c913…pdf）：
            0| Proceedings of the 2023 Conference on EMNLP , pages ...
            1| December 6-10, 2023 ©2023 Association for Computational Linguistics
            2| Active Retrieval Augmented Generation
        修复前提取到的是第 1 行，引用里会写成一篇不存在的论文。
        """
        page = (
            "Proceedings of the 2023 Conference on Empirical Methods in Natural Language Processing , pages 1-15\n"
            "December 6-10, 2023 ©2023 Association for Computational Linguistics\n"
            "Active Retrieval Augmented Generation\n"
            "Zhengbao Jiang, Frank F. Xu\n"
        )
        result = parse_metadata(page, {"Title": ""})
        assert result.title == "Active Retrieval Augmented Generation"

    def test_skips_copyright_line(self) -> None:
        """实测回归：EMNLP 首页第 2 行是版权行，形态极像标题。

        真实样本（data/files/5536c913…pdf）：
            0| Proceedings of the 2023 Conference on EMNLP , pages ...
            1| December 6-10, 2023 ©2023 Association for Computational Linguistics
            2| Active Retrieval Augmented Generation
        修复前提取到的是第 1 行，引用里会写成一篇不存在的论文。
        """
        page = (
            "Proceedings of the 2023 Conference on Empirical Methods in Natural Language Processing , pages 1-15\n"
            "December 6-10, 2023 ©2023 Association for Computational Linguistics\n"
            "Active Retrieval Augmented Generation\n"
            "Zhengbao Jiang, Frank F. Xu\n"
        )
        result = parse_metadata(page, {"Title": ""})
        assert result.title == "Active Retrieval Augmented Generation"


# ---------------------------------------------------------------- 散装写入


class TestSaveMetadata:
    """入库场景没有完整 ``PaperRecord``（那是 M2 在线检索的产物）。

    这里验证可以只给已知字段就写库——缺失的留空，不能因此拒绝写入。
    """

    def test_writes_only_given_fields(self, tmp_path: Path) -> None:
        store = IdentityStore(tmp_path / "kb.sqlite3")
        try:
            store.save_metadata(
                "ppr_0000000000000001",
                title="Active Retrieval Augmented Generation",
                year=2023,
            )

            metadata = store.load_metadata(["ppr_0000000000000001"])["ppr_0000000000000001"]
            assert metadata.title == "Active Retrieval Augmented Generation"
            assert metadata.year == 2023
            assert metadata.authors == ()
        finally:
            store.close()

    def test_none_fields_do_not_wipe_existing(self, tmp_path: Path) -> None:
        store = IdentityStore(tmp_path / "kb.sqlite3")
        try:
            store.save_metadata("ppr_0000000000000001", title="标题", authors=["作者"])
            store.save_metadata("ppr_0000000000000001", year=2024)

            metadata = store.load_metadata(["ppr_0000000000000001"])["ppr_0000000000000001"]
            assert metadata.title == "标题"
            assert metadata.authors == ("作者",)
            assert metadata.year == 2024
        finally:
            store.close()

    def test_repeated_save_keeps_single_row(self, tmp_path: Path) -> None:
        store = IdentityStore(tmp_path / "kb.sqlite3")
        try:
            store.save_metadata("ppr_0000000000000001", title="标题")
            store.save_metadata("ppr_0000000000000001", title="标题")

            rows = store._conn.execute("SELECT COUNT(*) FROM paper_identities").fetchone()[0]
            assert rows == 1
        finally:
            store.close()
