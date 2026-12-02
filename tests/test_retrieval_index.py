"""M6-1 增量建索测试。

"只对缺向量的 chunk 调模型"不是优化，是可用性前提：全量重算一版要 4~6 分钟，
每次跑 demo 都等 5 分钟，实验就做不下去了。这里把增量行为钉死在测试里。
"""

from __future__ import annotations

import numpy as np
import pytest

from factories import make_chunk
from paper_evidence_qa.retrieval.embedder import l2_normalize
from paper_evidence_qa.retrieval.index import IndexReport, index_chunks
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
