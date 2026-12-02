"""SQLite 知识库存储测试（M5-5）。

存储是"可复现"承诺的落点：入库结果必须能原样读回（chunk 逐字段相等）；
重复入库同一文件不得产生重复行；不同参数的知识库版本互不干扰。
全程使用临时库文件，不碰真实数据目录。
"""

from __future__ import annotations

from pathlib import Path

import pytest
from factories import KB_VERSION, make_chunk

from paper_evidence_qa.ingest.models import IngestOptions, IngestRequest
from paper_evidence_qa.ingest.pypdf_parser import PypdfParser
from paper_evidence_qa.ingest.service import IngestService
from paper_evidence_qa.storage.kb_store import KBStore

SAMPLE_PDF = Path(__file__).parent.parent / "fixtures" / "pdfs" / "sample_paper.pdf"


def _ingest(tmp_path: Path, chunk_size: int = 600):
    service = IngestService(parser=PypdfParser())
    request = IngestRequest(
        files=[SAMPLE_PDF],
        options=IngestOptions(chunk_size=chunk_size, chunk_overlap=100),
    )
    return service.process(request)


class TestSaveAndLoad:
    def test_save_then_load_chunks_roundtrip(self, tmp_path: Path) -> None:
        result = _ingest(tmp_path)
        store = KBStore(tmp_path / "kb.sqlite3")
        store.save_ingest(result)

        kb, chunks = store.load_kb(result.kb_version.kb_version)
        assert kb.kb_version == result.kb_version.kb_version
        assert kb.chunk_strategy == "fixed-v2"
        assert kb.chunk_size == 600
        assert len(chunks) == len(result.chunks)
        for saved, expected in zip(chunks, result.chunks, strict=True):
            assert saved.model_dump() == expected.model_dump()

    def test_duplicate_ingest_creates_no_duplicate_rows(self, tmp_path: Path) -> None:
        result_a = _ingest(tmp_path)
        result_b = _ingest(tmp_path)  # 同文件同参数再入库一次
        store = KBStore(tmp_path / "kb.sqlite3")
        store.save_ingest(result_a)
        store.save_ingest(result_b)

        _, chunks = store.load_kb(result_a.kb_version.kb_version)
        assert len(chunks) == len(result_a.chunks), "chunk 行数必须等于单次入库产出"
        assert len(store.list_kb_versions()) == 1
        papers = store.list_papers()
        assert len(papers) == 1, "同一 SHA256 的文件只允许一行 paper 记录"

    def test_different_chunk_size_yields_independent_kb_versions(
        self, tmp_path: Path
    ) -> None:
        small = _ingest(tmp_path, chunk_size=400)
        large = _ingest(tmp_path, chunk_size=1200)
        store = KBStore(tmp_path / "kb.sqlite3")
        store.save_ingest(small)
        store.save_ingest(large)

        assert len(store.list_kb_versions()) == 2
        _, chunks_small = store.load_kb(small.kb_version.kb_version)
        _, chunks_large = store.load_kb(large.kb_version.kb_version)
        small_ids = {c.chunk_id for c in chunks_small}
        large_ids = {c.chunk_id for c in chunks_large}
        assert small_ids and large_ids
        assert small_ids.isdisjoint(large_ids), (
            "不同分块参数必须产生不同 chunk_id（否则跨版本主键冲突）"
        )
        # paper_id 相同：同一篇论文跨版本共享身份
        assert {c.paper_id for c in chunks_small} == {c.paper_id for c in chunks_large}

    def test_paper_lookup_by_sha256(self, tmp_path: Path) -> None:
        result = _ingest(tmp_path)
        store = KBStore(tmp_path / "kb.sqlite3")
        store.save_ingest(result)

        paper = store.get_paper(result.papers[0].source_file_sha256)
        assert paper is not None
        assert paper["paper_id"] == result.papers[0].paper_id
        assert paper["page_count"] == result.papers[0].page_count
        assert store.get_paper("f" * 64) is None

    def test_load_missing_kb_raises_key_error(self, tmp_path: Path) -> None:
        store = KBStore(tmp_path / "kb.sqlite3")
        with pytest.raises(KeyError):
            store.load_kb("kb_does_not_exist")


class TestGetChunks:
    """召回只取命中的块，不整版全读——所以必须支持按 ID 批量取且保序。"""

    def test_preserves_requested_order(self, tmp_path: Path) -> None:
        result = _ingest(tmp_path)
        store = KBStore(tmp_path / "kb.sqlite3")
        store.save_ingest(result)
        ids = [chunk.chunk_id for chunk in reversed(result.chunks)]

        got = store.get_chunks(result.kb_version.kb_version, ids)

        assert [chunk.chunk_id for chunk in got] == ids
        assert [chunk.model_dump() for chunk in got] == [
            chunk.model_dump() for chunk in reversed(result.chunks)
        ]

    def test_skips_unknown_ids(self, tmp_path: Path) -> None:
        result = _ingest(tmp_path)
        store = KBStore(tmp_path / "kb.sqlite3")
        store.save_ingest(result)
        ids = [result.chunks[0].chunk_id, "chk_ffffffffffffffff"]

        got = store.get_chunks(result.kb_version.kb_version, ids)

        assert [chunk.chunk_id for chunk in got] == [result.chunks[0].chunk_id]

    def test_empty_request_returns_empty(self, tmp_path: Path) -> None:
        result = _ingest(tmp_path)
        store = KBStore(tmp_path / "kb.sqlite3")
        store.save_ingest(result)
        assert store.get_chunks(result.kb_version.kb_version, []) == []


class TestEmbeddingModelBinding:
    """``KBVersion.embedding_model`` 是 M1 契约给 M6 预留的位子。

    M5 建库时无从填写，M6 建完向量必须回填——否则版本表对"这版向量是谁建的"
    这件事保持沉默，同一份库换模型重跑就再也说不清结果出自哪个模型。
    """

    def test_ingest_leaves_embedding_model_unset(self, tmp_path: Path) -> None:
        result = _ingest(tmp_path)
        store = KBStore(tmp_path / "kb.sqlite3")
        store.save_ingest(result)

        kb, _ = store.load_kb(result.kb_version.kb_version)
        assert kb.embedding_model is None, "M5 只管切块，不认向量模型"

    def test_set_embedding_model_persists(self, tmp_path: Path) -> None:
        result = _ingest(tmp_path)
        store = KBStore(tmp_path / "kb.sqlite3")
        store.save_ingest(result)
        version = result.kb_version.kb_version

        store.set_embedding_model(version, "bge-m3")

        kb, _ = store.load_kb(version)
        assert kb.embedding_model == "bge-m3"

    def test_set_embedding_model_overwrites_previous(self, tmp_path: Path) -> None:
        result = _ingest(tmp_path)
        store = KBStore(tmp_path / "kb.sqlite3")
        store.save_ingest(result)
        version = result.kb_version.kb_version

        store.set_embedding_model(version, "bge-m3")
        store.set_embedding_model(version, "bge-large-zh-v1.5")

        kb, _ = store.load_kb(version)
        assert kb.embedding_model == "bge-large-zh-v1.5", "字段记录最近一次建索所用模型"

    def test_set_embedding_model_does_not_touch_chunks(self, tmp_path: Path) -> None:
        result = _ingest(tmp_path)
        store = KBStore(tmp_path / "kb.sqlite3")
        store.save_ingest(result)
        version = result.kb_version.kb_version

        _, before = store.load_kb(version)
        store.set_embedding_model(version, "bge-m3")
        _, after = store.load_kb(version)

        assert [c.model_dump() for c in before] == [c.model_dump() for c in after]

    def test_set_embedding_model_missing_version_raises(self, tmp_path: Path) -> None:
        store = KBStore(tmp_path / "kb.sqlite3")
        with pytest.raises(KeyError):
            store.set_embedding_model("kb_does_not_exist", "bge-m3")

    def test_set_embedding_model_rejects_blank(self, tmp_path: Path) -> None:
        result = _ingest(tmp_path)
        store = KBStore(tmp_path / "kb.sqlite3")
        store.save_ingest(result)
        version = result.kb_version.kb_version

        with pytest.raises(ValueError):
            store.set_embedding_model(version, "   ")


class TestMultiPaperVersion:
    """回归：一个版本放多篇论文时，chunk 不得因 ``chunk_index`` 重号而互相覆盖。

    原缺陷（2026-12-02 实库发现）：``chunks`` 主键曾是 ``(kb_version, chunk_index)``，
    而 ``chunk_index`` 是**按论文**从 0 开始编号的。4 篇论文灌进同一版本时
    211 个 chunk 只剩 91 行——后面论文的 index 0..N 直接覆盖了前面论文的行，
    向量表却存了 211 条，造成 120 个孤儿向量。
    """

    def _store_with(self, tmp_path: Path, chunks: list):  # noqa: ANN001
        from datetime import UTC, datetime
        from types import SimpleNamespace

        from paper_evidence_qa.schemas.domain import KBVersion

        store = KBStore(tmp_path / "kb.sqlite3")
        kb = KBVersion(
            kb_version=KB_VERSION,
            built_at=datetime(2026, 1, 1, tzinfo=UTC),
            paper_count=2,
            chunk_count=len(chunks),
            parser_name="fake",
            parser_version="0",
            chunk_strategy="fixed-v2",
            chunk_size=100,
            chunk_overlap=10,
        )
        store.save_ingest(SimpleNamespace(kb_version=kb, papers=[], chunks=chunks))
        return store

    def test_same_chunk_index_across_papers_both_persist(self, tmp_path: Path) -> None:
        chunks = [
            make_chunk(
                chunk_id="chk_0000000000000001",
                paper_id="ppr_0000000000000001",
                chunk_index=0,
                char_start=0,
                char_end=4,
                text="A0",
            ),
            make_chunk(
                chunk_id="chk_0000000000000002",
                paper_id="ppr_0000000000000002",
                chunk_index=0,
                char_start=0,
                char_end=4,
                text="B0",
            ),
            make_chunk(
                chunk_id="chk_0000000000000003",
                paper_id="ppr_0000000000000001",
                chunk_index=1,
                char_start=4,
                char_end=8,
                text="A1",
            ),
        ]
        store = self._store_with(tmp_path, chunks)

        _, loaded = store.load_kb(KB_VERSION)

        assert len(loaded) == 3, "两篇论文的 index 0 必须各占一行"
        assert {c.paper_id for c in loaded} == {
            "ppr_0000000000000001",
            "ppr_0000000000000002",
        }
        assert {c.text for c in loaded} == {"A0", "A1", "B0"}

    def test_legacy_single_paper_schema_is_migrated(self, tmp_path: Path) -> None:
        import sqlite3

        db = tmp_path / "old.sqlite3"
        conn = sqlite3.connect(str(db))
        conn.executescript(
            """
            CREATE TABLE chunks (
                kb_version TEXT NOT NULL,
                chunk_index INTEGER NOT NULL,
                chunk_id TEXT NOT NULL,
                paper_id TEXT NOT NULL,
                text TEXT NOT NULL,
                page_from INTEGER,
                page_to INTEGER,
                char_start INTEGER NOT NULL,
                char_end INTEGER NOT NULL,
                token_count INTEGER,
                source_file_sha256 TEXT NOT NULL,
                PRIMARY KEY (kb_version, chunk_index)
            );
            """
        )
        conn.execute(
            "INSERT INTO chunks VALUES ('kb_x',0,'chk_1','ppr_1','t',1,1,0,1,NULL,'a'*64)"
        )
        conn.commit()
        conn.close()

        store = KBStore(db)
        ddl = store._conn.execute(  # noqa: SLF001
            "SELECT sql FROM sqlite_master WHERE type='table' AND name='chunks'"
        ).fetchone()["sql"]
        assert "PRIMARY KEY (kb_version, chunk_id)" in ddl, "主键必须已迁移"
        kept = store._conn.execute(  # noqa: SLF001
            "SELECT COUNT(*) n FROM chunks_legacy_v1"
        ).fetchone()["n"]
        assert kept == 1, "旧表改名留档，不删数据"
