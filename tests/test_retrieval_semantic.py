"""M6-2 纯语义召回测试。

召回层只做一件事：把问题变成向量，在**一个版本、一个模型**的向量里按余弦排出 top-k。
这里刻意不测"语义好不好"（那要靠真实语料与 M11 评估），只测边界与契约：
截断、隔离、缺向量、确定性、字段对齐。

为什么坚持确定性：M11 要算 recall@k，同一 query 两次跑出不同的 top-k 会让指标失去意义。
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from factories import make_chunk
from paper_evidence_qa.retrieval.embedder import l2_normalize
from paper_evidence_qa.retrieval.semantic import Hit, SemanticIndex, semantic_search
from paper_evidence_qa.schemas.domain import KBVersion
from paper_evidence_qa.storage.kb_store import KBStore
from paper_evidence_qa.storage.vector_store import VectorStore

KB = "kb_20261202_001"
OTHER_KB = "kb_20261202_002"
MODEL = "fake-4d"


class _FakeEmbedder:
    """按文本精确查表的向量模型，测试里完全可控。"""

    model_name = MODEL
    dimension = 4

    def __init__(self, table: dict[str, list[float]]) -> None:
        self._table = table

    def encode(self, texts, *, batch_size: int = 8):  # noqa: ANN001, ANN202
        items = [texts] if isinstance(texts, str) else list(texts)
        rows = [self._table.get(text, [0.0, 0.0, 0.0, 0.0]) for text in items]
        return l2_normalize(np.array(rows, dtype=np.float32))


def _kb_version(kb_version: str, chunk_count: int) -> KBVersion:
    return KBVersion(
        kb_version=kb_version,
        built_at="2026-12-02T00:00:00+00:00",
        paper_count=1,
        chunk_count=chunk_count,
        parser_name="pypdf",
        parser_version="6.21.1",
        chunk_strategy="fixed-v2",
        chunk_size=1200,
        chunk_overlap=150,
    )


def _chunk(index: int, *, kb_version: str = KB, text: str | None = None):
    return make_chunk(
        chunk_id=f"chk_{index:016x}",
        chunk_index=index,
        kb_version=kb_version,
        text=text or f"第 {index} 块正文",
        char_start=index * 100,
        char_end=index * 100 + 99,
        locator={"page_from": index + 1, "page_to": index + 1},
    )


TEXTS = {
    "chk_0000000000000000": "随机森林与梯度提升树的集成方法",
    "chk_0000000000000001": "长上下文检索增强生成的性能退化",
    "chk_0000000000000002": "金融因子模型与行业轮动策略",
}
VECTORS = {
    "chk_0000000000000000": [1.0, 0.0, 0.0, 0.0],
    "chk_0000000000000001": [0.0, 1.0, 0.0, 0.0],
    "chk_0000000000000002": [0.0, 0.0, 1.0, 0.0],
}
QUERY = "长上下文为什么会退化"
QUERY_VEC = [0.2, 0.95, 0.1, 0.0]


def _build(tmp_path, *, vectors: dict[str, list[float]] | None = None):
    db = tmp_path / "kb.db"
    kb_store, vec_store = KBStore(db), VectorStore(db)
    chunks = [
        _chunk(int(cid.split("_")[1], 16), text=text) for cid, text in TEXTS.items()
    ]
    kb_store.save_ingest(
        SimpleNamespace(
            kb_version=_kb_version(KB, len(chunks)), papers=[], chunks=chunks
        )
    )
    table = vectors if vectors is not None else VECTORS
    ids = list(table)
    vec_store.save_vectors(
        KB,
        ids,
        np.array([table[cid] for cid in ids], dtype=np.float32),
        model_name=MODEL,
    )
    index = SemanticIndex.load(vec_store, kb_store, KB, model_name=MODEL)
    return index, kb_store, vec_store


def _embedder() -> _FakeEmbedder:
    return _FakeEmbedder({QUERY: QUERY_VEC, **TEXTS})


class TestRanking:
    def test_nearest_chunk_ranks_first(self, tmp_path) -> None:
        index, _, _ = _build(tmp_path)

        hits = semantic_search(index, _embedder(), QUERY, k=3)

        assert [hit.chunk_id for hit in hits][0] == "chk_0000000000000001"
        assert hits[0].score > hits[1].score

    def test_hit_fields_match_source_chunk(self, tmp_path) -> None:
        index, _, _ = _build(tmp_path)

        hit = semantic_search(index, _embedder(), QUERY, k=1)[0]

        assert isinstance(hit, Hit)
        assert hit.paper_id == "ppr_0000000000000001"
        assert hit.chunk_index == 1
        assert hit.page_from == 2 and hit.page_to == 2
        assert hit.text == TEXTS["chk_0000000000000001"]
        assert hit.rank == 1

    def test_rank_is_one_based_and_dense(self, tmp_path) -> None:
        index, _, _ = _build(tmp_path)

        hits = semantic_search(index, _embedder(), QUERY, k=3)

        assert [hit.rank for hit in hits] == [1, 2, 3]

    def test_scores_are_cosine_within_unit_range(self, tmp_path) -> None:
        index, _, _ = _build(tmp_path)

        for hit in semantic_search(index, _embedder(), QUERY, k=3):
            assert -1.0 <= hit.score <= 1.0

    def test_repeated_queries_are_identical(self, tmp_path) -> None:
        index, _, _ = _build(tmp_path)
        emb = _embedder()

        first = semantic_search(index, emb, QUERY, k=3)
        second = semantic_search(index, emb, QUERY, k=3)

        assert [(h.chunk_id, round(h.score, 6)) for h in first] == [
            (h.chunk_id, round(h.score, 6)) for h in second
        ]


class TestTruncation:
    def test_k_truncates(self, tmp_path) -> None:
        index, _, _ = _build(tmp_path)
        assert len(semantic_search(index, _embedder(), QUERY, k=2)) == 2

    def test_k_larger_than_index_returns_all(self, tmp_path) -> None:
        index, _, _ = _build(tmp_path)
        assert len(semantic_search(index, _embedder(), QUERY, k=99)) == 3

    @pytest.mark.parametrize("k", [0, -1])
    def test_non_positive_k_rejected(self, tmp_path, k) -> None:
        index, _, _ = _build(tmp_path)
        with pytest.raises(ValueError):
            semantic_search(index, _embedder(), QUERY, k=k)

    def test_blank_query_rejected(self, tmp_path) -> None:
        index, _, _ = _build(tmp_path)
        with pytest.raises(ValueError):
            semantic_search(index, _embedder(), "   ")


class TestIsolation:
    def test_other_version_invisible(self, tmp_path) -> None:
        index, _, _ = _build(tmp_path)
        assert index.kb_version == KB
        assert all(
            hit.chunk_id in TEXTS for hit in semantic_search(index, _embedder(), QUERY, k=9)
        )

    def test_other_model_invisible(self, tmp_path) -> None:
        index, kb_store, vec_store = _build(tmp_path)
        vec_store.save_vectors(
            KB,
            ["chk_0000000000000002"],
            np.array([[1.0, 0, 0, 0]], dtype=np.float32),
            model_name="other-model",
        )

        ids, _ = vec_store.load_matrix(KB, model_name=MODEL)
        assert len(ids) == 3, "另一模型的向量不得混入本模型的矩阵"

    def test_embedder_model_mismatch_rejected(self, tmp_path) -> None:
        index, _, _ = _build(tmp_path)

        class _WrongModel(_FakeEmbedder):
            model_name = "other-model"

        with pytest.raises(ValueError):
            semantic_search(index, _WrongModel({QUERY: QUERY_VEC}), QUERY)


class TestMissingData:
    def test_empty_index_returns_empty(self, tmp_path) -> None:
        index, _, _ = _build(tmp_path, vectors={})
        assert semantic_search(index, _embedder(), QUERY) == []
        assert len(index) == 0

    def test_chunk_without_vector_absent(self, tmp_path) -> None:
        partial = {k: v for k, v in VECTORS.items() if k != "chk_0000000000000002"}
        index, _, _ = _build(tmp_path, vectors=partial)

        hits = semantic_search(index, _embedder(), QUERY, k=9)

        assert "chk_0000000000000002" not in {hit.chunk_id for hit in hits}
        assert len(hits) == 2

    def test_orphan_vector_skipped(self, tmp_path) -> None:
        index, _, vec_store = _build(tmp_path)
        vec_store.save_vectors(
            KB,
            ["chk_ffffffffffffffff"],
            np.array([[0.0, 1.0, 0.0, 0.0]], dtype=np.float32),
            model_name=MODEL,
        )
        index = SemanticIndex.load(
            vec_store, KBStore(tmp_path / "kb.db"), KB, model_name=MODEL
        )

        hits = semantic_search(index, _embedder(), QUERY, k=9)

        assert "chk_ffffffffffffffff" not in {hit.chunk_id for hit in hits}
        assert len(hits) == 3


class TestMinScore:
    def test_min_score_filters_low_hits(self, tmp_path) -> None:
        index, _, _ = _build(tmp_path)

        hits = semantic_search(index, _embedder(), QUERY, k=9, min_score=0.5)

        assert hits and all(hit.score >= 0.5 for hit in hits)

    def test_default_keeps_everything(self, tmp_path) -> None:
        index, _, _ = _build(tmp_path)
        assert len(semantic_search(index, _embedder(), QUERY, k=9)) == 3
