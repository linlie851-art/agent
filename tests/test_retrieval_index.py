"""M6-1 增量建索测试。

"只对缺向量的 chunk 调模型"不是优化，是可用性前提：全量重算一版要 4~6 分钟，
每次跑 demo 都等 5 分钟，实验就做不下去了。这里把增量行为钉死在测试里。
"""

from __future__ import annotations

import numpy as np
import pytest

from types import SimpleNamespace

from factories import make_chunk
from paper_evidence_qa.retrieval.embedder import l2_normalize
from paper_evidence_qa.retrieval.index import IndexReport, index_chunks
from paper_evidence_qa.schemas.domain import KBVersion
from paper_evidence_qa.storage.kb_store import KBStore
from paper_evidence_qa.storage.vector_store import VectorStore

KB = "kb_20261202_001"


class _FakeEmbedder:
    """满足 ``Embedder`` 协议的最小实现，记录被要求编码的文本，便于断言"没多算"。"""

    model_name = "fake-4d"
    dimension = 4

    def __init__(self) -> None:
        self.seen: list[str] = []

    def encode(self, texts, *, batch_size: int = 16):  # noqa: ANN001, ANN202
        items = list(texts)
        self.seen.extend(items)
        rows = [[float(len(t)), 1.0, 2.0, 3.0] for t in items]
        return l2_normalize(np.array(rows, dtype=np.float32))


def _chunks(count: int, *, kb_version: str = KB) -> list:
    return [
        make_chunk(
            chunk_id=f"chk_{i:016x}",
            chunk_index=i,
            kb_version=kb_version,
            text=f"第 {i} 块正文，讨论检索增强生成的长上下文退化问题。",
            char_start=i * 10,
            char_end=i * 10 + 9,
        )
        for i in range(count)
    ]


def test_first_build_embeds_everything(tmp_path):
    store = VectorStore(tmp_path / "kb.db")
    emb = _FakeEmbedder()
    chunks = _chunks(3)

    report = index_chunks(store, emb, chunks)

    assert isinstance(report, IndexReport)
    assert report.total == 3
    assert report.embedded == 3
    assert report.skipped == 0
    assert report.kb_version == KB
    assert report.model_name == "fake-4d"
    assert store.count(KB, model_name="fake-4d") == 3


def test_second_build_calls_no_model(tmp_path):
    store = VectorStore(tmp_path / "kb.db")
    chunks = _chunks(3)
    index_chunks(store, _FakeEmbedder(), chunks)

    emb = _FakeEmbedder()
    report = index_chunks(store, emb, chunks)

    assert (report.embedded, report.skipped) == (0, 3)
    assert emb.seen == [], "已建好索的 chunk 不得再进模型"


def test_only_new_chunks_are_embedded(tmp_path):
    store = VectorStore(tmp_path / "kb.db")
    index_chunks(store, _FakeEmbedder(), _chunks(2))

    emb = _FakeEmbedder()
    report = index_chunks(store, emb, _chunks(4))

    assert (report.embedded, report.skipped) == (2, 2)
    assert len(emb.seen) == 2
    assert emb.seen == [c.text for c in _chunks(4)[2:]]


def test_vectors_align_with_chunk_order(tmp_path):
    store = VectorStore(tmp_path / "kb.db")
    chunks = _chunks(3)
    index_chunks(store, _FakeEmbedder(), chunks)

    ids, matrix = store.load_matrix(KB, model_name="fake-4d", chunk_ids=[c.chunk_id for c in chunks])
    assert ids == [c.chunk_id for c in chunks]
    # 桩实现第一维是文本长度，归一化后逐块可比
    expected = l2_normalize(np.array([[float(len(c.text)), 1, 2, 3] for c in chunks], np.float32))
    assert np.allclose(matrix, expected)


def test_mixed_kb_versions_rejected(tmp_path):
    store = VectorStore(tmp_path / "kb.db")
    chunks = _chunks(2) + _chunks(1, kb_version="kb_20261202_002")
    with pytest.raises(ValueError):
        index_chunks(store, _FakeEmbedder(), chunks)


def test_empty_chunk_list_rejected(tmp_path):
    store = VectorStore(tmp_path / "kb.db")
    with pytest.raises(ValueError):
        index_chunks(store, _FakeEmbedder(), [])


def test_report_records_model_and_batch_size(tmp_path):
    store = VectorStore(tmp_path / "kb.db")
    report = index_chunks(store, _FakeEmbedder(), _chunks(5), batch_size=4)
    assert report.embedded == 5
    assert report.model_name == "fake-4d"


class TestEmbeddingModelBinding:
    """建索完成必须把模型名写回 ``kb_versions``，否则版本表说不清向量的出处。"""

    @staticmethod
    def _kb_store(tmp_path) -> KBStore:
        """只造一行 kb_versions，论文/chunk 由 ``VectorStore`` 那边单独写。"""
        store = KBStore(tmp_path / "kb.db")
        store.save_ingest(
            SimpleNamespace(
                kb_version=KBVersion(
                    kb_version=KB,
                    built_at="2026-12-02T00:00:00+00:00",
                    paper_count=1,
                    chunk_count=3,
                    parser_name="pypdf",
                    parser_version="6.21.1",
                    chunk_strategy="fixed-v2",
                    chunk_size=600,
                    chunk_overlap=100,
                ),
                papers=[],
                chunks=[],
            )
        )
        return store

    def test_binds_model_name_to_kb_version(self, tmp_path):
        kb_store = self._kb_store(tmp_path)
        index_chunks(
            VectorStore(tmp_path / "kb.db"), _FakeEmbedder(), _chunks(3), kb_store=kb_store
        )

        kb, _ = kb_store.load_kb(KB)
        assert kb.embedding_model == "fake-4d"

    def test_binds_even_when_nothing_to_embed(self, tmp_path):
        kb_store = self._kb_store(tmp_path)
        vector_store = VectorStore(tmp_path / "kb.db")
        index_chunks(vector_store, _FakeEmbedder(), _chunks(3), kb_store=kb_store)
        kb_store.set_embedding_model(KB, "stale-model")

        index_chunks(vector_store, _FakeEmbedder(), _chunks(3), kb_store=kb_store)

        kb, _ = kb_store.load_kb(KB)
        assert kb.embedding_model == "fake-4d", "二次建索即使 0 编码也要纠正版本表"

    def test_without_kb_store_is_still_supported(self, tmp_path):
        store = VectorStore(tmp_path / "kb.db")
        report = index_chunks(store, _FakeEmbedder(), _chunks(3))
        assert report.embedded == 3


class TestCrossVersionVectorReuse:
    """新增论文产生新版本时，旧块向量跨版本复用，只编码新增块。

    这是"每加一篇就全库重编码"的治本测试：chunk_id 由内容哈希确定性派生，
    跨版本稳定；旧块在旧版本已有向量，新版本应直接复制而非重新调模型。
    """

    V1 = "kb_version0001"
    V2 = "kb_version0002"

    @staticmethod
    def _kb_store_with_versions(tmp_path) -> KBStore:
        store = KBStore(tmp_path / "kb.db")

        def add(version: str, count: int) -> None:
            store.save_ingest(
                SimpleNamespace(
                    kb_version=KBVersion(
                        kb_version=version,
                        built_at="2026-12-19T00:00:00+00:00",
                        paper_count=1,
                        chunk_count=count,
                        parser_name="pypdf",
                        parser_version="6.21.1",
                        chunk_strategy="fixed-v2",
                        chunk_size=600,
                        chunk_overlap=100,
                    ),
                    papers=[],
                    chunks=[],
                )
            )

        add(TestCrossVersionVectorReuse.V1, 3)
        add(TestCrossVersionVectorReuse.V2, 4)
        return store

    def test_new_version_reuses_old_vectors_only_encodes_new_chunks(self, tmp_path):
        kb_store = self._kb_store_with_versions(tmp_path)
        vector_store = VectorStore(tmp_path / "kb.db")
        v1 = TestCrossVersionVectorReuse.V1
        v2 = TestCrossVersionVectorReuse.V2

        # v1 建索：3 块全编码
        index_chunks(vector_store, _FakeEmbedder(), _chunks(3, kb_version=v1), kb_store=kb_store)

        # v2 含同样的 chunk 0/1/2 + 新增 chunk 3：应只编码 chunk 3
        emb = _FakeEmbedder()
        chunks_v2 = _chunks(4, kb_version=v2)
        report = index_chunks(vector_store, emb, chunks_v2, kb_store=kb_store)

        assert report.embedded == 1, "只应编码新增的 1 块"
        assert report.skipped == 3, "旧版本的 3 块应复用向量"
        assert len(emb.seen) == 1, "模型只被调用一次（新增块）"
        assert vector_store.count(v2, model_name="fake-4d") == 4, "v2 应有全部 4 块向量"

    def test_reused_vector_equals_original(self, tmp_path):
        """复用不能改向量内容——v2 的旧块向量必须与 v1 完全一致。"""
        kb_store = self._kb_store_with_versions(tmp_path)
        vector_store = VectorStore(tmp_path / "kb.db")
        v1 = TestCrossVersionVectorReuse.V1
        v2 = TestCrossVersionVectorReuse.V2

        index_chunks(vector_store, _FakeEmbedder(), _chunks(3, kb_version=v1), kb_store=kb_store)
        index_chunks(vector_store, _FakeEmbedder(), _chunks(4, kb_version=v2), kb_store=kb_store)

        old_ids, old_vectors = vector_store.load_matrix(v1, model_name="fake-4d")
        new_ids, new_vectors = vector_store.load_matrix(v2, model_name="fake-4d")
        # 两版都按 chunk_id 升序，前 3 个 id 相同 → 对应向量应完全一致
        assert old_ids == new_ids[:3], "旧版本的 chunk_id 应出现在新版本前三位"
        assert np.allclose(old_vectors, new_vectors[:3]), "复用的 3 块向量应与 v1 完全一致"

    def test_notify_reports_post_reuse_pending_not_total(self, tmp_path):
        """进度通知要报复用后真正要编码的块数，不能报整版块数。

        2026-12-19 实测：加 2 篇论文入库后，回答里仍说"全部 1504 块编码 20 分钟"。
        根因之一是提前提示用的是 pending_chunk_ids（复用前=整版），而不是
        index_chunks 内部复用后的真实待编码数。这里把"notify 拿到的数"钉死。
        """
        kb_store = self._kb_store_with_versions(tmp_path)
        vector_store = VectorStore(tmp_path / "kb.db")
        v1 = TestCrossVersionVectorReuse.V1
        v2 = TestCrossVersionVectorReuse.V2

        index_chunks(vector_store, _FakeEmbedder(), _chunks(3, kb_version=v1), kb_store=kb_store)

        seen: list[tuple[int, int]] = []
        index_chunks(
            vector_store,
            _FakeEmbedder(),
            _chunks(4, kb_version=v2),
            kb_store=kb_store,
            notify=lambda pending, total: seen.append((pending, total)),
        )

        assert seen == [(1, 4)], "notify 应报复用后的 1 块待编码 / 全版 4 块，不是 4/4"
