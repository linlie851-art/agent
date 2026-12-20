"""M6-5 统一召回入口测试。

``Retriever`` 对外只有一个方法 ``retrieve(query, mode=...)``，
而 ``mode`` 这一行参数就是课题的核心对照实验：

- ``mode="semantic"``：只有 BGE-M3 向量召回；
- ``mode="hybrid"``：向量 + BM25，RRF 融合。

被测的是"入口的契约"，不是"检索质量"：模式切换、懒加载只做一次、
参数透传、库为空/版本不存在时的行为。质量由 M11 的评估闭环量。
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from factories import make_chunk
from paper_evidence_qa.retrieval.embedder import l2_normalize
from paper_evidence_qa.retrieval.service import (
    MODE_HYBRID,
    MODE_SEMANTIC,
    Retriever,
)
from paper_evidence_qa.schemas.domain import KBVersion
from paper_evidence_qa.storage.kb_store import KBStore
from paper_evidence_qa.storage.identity_store import PaperMetadata
from paper_evidence_qa.storage.vector_store import VectorStore

KB = "kb_20261202_001"
MODEL = "fake-4d"

TEXTS = {
    "chk_0000000000000000": "检索增强生成在长上下文下会退化",
    "chk_0000000000000001": "本文使用 BGE-M3 作为向量模型",
    "chk_0000000000000002": "金融因子模型与行业轮动",
    "chk_0000000000000003": "检索质量评估与 chunk 大小实验",
}
VECTORS = {
    "chk_0000000000000000": [1.0, 0.0, 0.0, 0.0],
    "chk_0000000000000001": [0.0, 1.0, 0.0, 0.0],
    "chk_0000000000000002": [0.0, 0.0, 1.0, 0.0],
    "chk_0000000000000003": [0.0, 0.0, 0.0, 1.0],
}
QUERY = "检索增强在长上下文的退化"
# 语义排序：c0 0.90 > c3 0.30 > c2 0.10 > c1 0.05
QUERY_VEC = [0.90, 0.05, 0.10, 0.30]


class _FakeEmbedder:
    model_name = MODEL
    dimension = 4

    def __init__(self, table: dict[str, list[float]]) -> None:
        self._table = table
        self.calls = 0

    def encode(self, texts, *, batch_size: int = 8):  # noqa: ANN001, ANN202
        self.calls += 1
        items = [texts] if isinstance(texts, str) else list(texts)
        rows = [self._table.get(text, [0.0, 0.0, 0.0, 0.0]) for text in items]
        return l2_normalize(np.array(rows, dtype=np.float32))


class _CountingVectorStore:
    """包一层只数 load_matrix 调用次数——懒加载是否真的只做一次。"""

    def __init__(self, inner: VectorStore) -> None:
        self._inner = inner
        self.loads = 0

    def load_matrix(self, kb_version: str, *, model_name: str):
        self.loads += 1
        return self._inner.load_matrix(kb_version, model_name=model_name)

    def __getattr__(self, name: str):
        return getattr(self._inner, name)


class _CountingKBStore(KBStore):
    def __init__(self, path) -> None:  # noqa: ANN001
        super().__init__(path)
        self.load_kb_calls = 0

    def load_kb(self, kb_version: str):
        self.load_kb_calls += 1
        return super().load_kb(kb_version)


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


def _chunk(index: int, text: str):
    return make_chunk(
        chunk_id=f"chk_{index:016x}",
        chunk_index=index,
        kb_version=KB,
        text=text,
        char_start=index * 100,
        char_end=index * 100 + len(text),
        locator={"page_from": index + 1, "page_to": index + 1},
    )


def _build(tmp_path, *, with_vectors: bool = True, with_chunks: bool = True):
    db = tmp_path / "kb.db"
    kb_store, vec_store = _CountingKBStore(db), VectorStore(db)
    chunks = (
        [_chunk(int(cid.split("_")[1], 16), text) for cid, text in TEXTS.items()]
        if with_chunks
        else []
    )
    kb_store.save_ingest(
        SimpleNamespace(
            kb_version=_kb_version(KB, len(chunks)), papers=[], chunks=chunks
        )
    )
    if with_vectors:
        ids = list(VECTORS)
        vec_store.save_vectors(
            KB,
            ids,
            np.array([VECTORS[cid] for cid in ids], dtype=np.float32),
            model_name=MODEL,
        )
    return kb_store, _CountingVectorStore(vec_store)


def _retriever(tmp_path, **kwargs) -> Retriever:
    kb_store, vec_store = _build(tmp_path)
    return Retriever(
        kb_store, vec_store, KB, embedder=_embedder(), model_name=MODEL, **kwargs
    )


def _embedder() -> _FakeEmbedder:
    return _FakeEmbedder({QUERY: QUERY_VEC, **TEXTS})


class TestSemanticMode:
    def test_returns_semantic_ranking(self, tmp_path) -> None:
        hits = _retriever(tmp_path).retrieve(QUERY, k=3)

        assert [h.chunk_id for h in hits] == [
            "chk_0000000000000000",
            "chk_0000000000000003",
            "chk_0000000000000002",
        ]
        assert all(h.routes == ("semantic",) for h in hits)

    def test_is_the_default_mode(self, tmp_path) -> None:
        assert MODE_SEMANTIC == "semantic"
        hits = _retriever(tmp_path).retrieve(QUERY, k=1)
        assert hits[0].routes == ("semantic",)

    def test_index_loaded_once_across_queries(self, tmp_path) -> None:
        kb_store, vec_store = _build(tmp_path)
        retriever = Retriever(
            kb_store, vec_store, KB, embedder=_embedder(), model_name=MODEL
        )

        for _ in range(3):
            retriever.retrieve(QUERY, k=2)

        assert vec_store.loads == 1

    def test_k_truncates(self, tmp_path) -> None:
        assert len(_retriever(tmp_path).retrieve(QUERY, k=2)) == 2

    def test_k_larger_than_library_returns_all(self, tmp_path) -> None:
        assert len(_retriever(tmp_path).retrieve(QUERY, k=99)) == 4


class TestHybridMode:
    def test_mode_constant(self) -> None:
        assert MODE_HYBRID == "hybrid"

    def test_fuses_both_routes(self, tmp_path) -> None:
        hits = _retriever(tmp_path).retrieve(QUERY, mode=MODE_HYBRID, k=4)

        by_id = {h.chunk_id: h for h in hits}
        # c0 被两路同时命中，必然第一
        assert hits[0].chunk_id == "chk_0000000000000000"
        assert by_id["chk_0000000000000000"].routes == ("bm25", "semantic")
        assert by_id["chk_0000000000000003"].routes == ("bm25", "semantic")

    def test_bm25_contributes_docs_semantic_missed(self, tmp_path) -> None:
        # candidate_k=1 时语义路只带回 c0，"BGE-M3" 只在 c1 出现——
        # c1 能进最终结果，唯一的来源就是 BM25。
        query = "BGE-M3"
        retriever = _retriever(tmp_path)
        retriever._embedder = _FakeEmbedder({query: [0.99, 0.0, 0.0, 0.0], **TEXTS})

        hits = retriever.retrieve(query, mode=MODE_HYBRID, k=5, candidate_k=1)

        assert {h.chunk_id for h in hits} == {
            "chk_0000000000000000",
            "chk_0000000000000001",
        }
        by_id = {h.chunk_id: h for h in hits}
        assert dict(by_id["chk_0000000000000001"].route_ranks) == {"bm25": 1}

    def test_bm25_index_built_once(self, tmp_path) -> None:
        kb_store, vec_store = _build(tmp_path)
        retriever = Retriever(
            kb_store, vec_store, KB, embedder=_embedder(), model_name=MODEL
        )

        for _ in range(3):
            retriever.retrieve(QUERY, mode=MODE_HYBRID, k=2)

        assert kb_store.load_kb_calls == 1

    def test_candidate_k_limits_each_route(self, tmp_path) -> None:
        hits = _retriever(tmp_path).retrieve(
            QUERY, mode=MODE_HYBRID, k=4, candidate_k=1
        )

        assert [h.chunk_id for h in hits] == ["chk_0000000000000000"]

    def test_weights_can_silence_a_route(self, tmp_path) -> None:
        hits = _retriever(tmp_path, weights={"semantic": 0.0}).retrieve(
            QUERY, mode=MODE_HYBRID, k=4
        )

        assert hits, "语义权重为 0 时，BM25 单独也要能出结果"
        assert all(h.routes == ("bm25",) for h in hits)


class TestModes:
    def test_invalid_mode_rejected(self, tmp_path) -> None:
        with pytest.raises(ValueError, match="semantic"):
            _retriever(tmp_path).retrieve(QUERY, mode="chroma")

    def test_mode_is_case_insensitive(self, tmp_path) -> None:
        hits = _retriever(tmp_path).retrieve(QUERY, mode="HYBRID", k=1)
        assert hits[0].routes == ("bm25", "semantic")

    @pytest.mark.parametrize("k", [0, -1])
    def test_non_positive_k_rejected(self, tmp_path, k) -> None:
        with pytest.raises(ValueError):
            _retriever(tmp_path).retrieve(QUERY, k=k)

    def test_blank_query_rejected(self, tmp_path) -> None:
        with pytest.raises(ValueError):
            _retriever(tmp_path).retrieve("   ")


class TestEmptyAndMissing:
    def test_empty_library_returns_empty_in_both_modes(self, tmp_path) -> None:
        kb_store, vec_store = _build(tmp_path, with_vectors=False, with_chunks=False)
        retriever = Retriever(
            kb_store, vec_store, KB, embedder=_embedder(), model_name=MODEL
        )

        assert retriever.retrieve(QUERY) == []
        assert retriever.retrieve(QUERY, mode=MODE_HYBRID) == []

    def test_indexed_without_vectors_degrades_to_lexical(self, tmp_path) -> None:
        # 没建过向量的库：语义路空转，混合模式只出 BM25 的结果。
        # 这不是故障，是"建了库还没建索"的中间态，必须能查。
        kb_store, vec_store = _build(tmp_path, with_vectors=False)
        retriever = Retriever(
            kb_store, vec_store, KB, embedder=_embedder(), model_name=MODEL
        )

        assert retriever.retrieve(QUERY) == []
        hits = retriever.retrieve(QUERY, mode=MODE_HYBRID)
        assert hits and all(h.routes == ("bm25",) for h in hits)

    def test_unknown_version_raises_key_error(self, tmp_path) -> None:
        kb_store, vec_store = _build(tmp_path)
        retriever = Retriever(
            kb_store, vec_store, "kb_nope", embedder=_embedder(), model_name=MODEL
        )

        with pytest.raises(KeyError):
            retriever.retrieve(QUERY)


class TestIdentity:
    def test_exposes_binding(self, tmp_path) -> None:
        retriever = _retriever(tmp_path)

        assert retriever.kb_version == KB
        assert retriever.model_name == MODEL

    def test_refuses_embedder_model_mismatch_at_construction(self, tmp_path) -> None:
        # 模型不一致是配置错误，构造时就该报错——等到第一次查询才发现，
        # 中间可能已经跑完整个建库流程。
        kb_store, vec_store = _build(tmp_path)

        with pytest.raises(ValueError, match="bge-m3"):
            Retriever(kb_store, vec_store, KB, embedder=_embedder())


# ---------------------------------------------------------------- 命中带元数据

PAPER = "ppr_0000000000000001"


class _FakeMetadataStore:
    """只实现 ``load_metadata``，验证召回层对元数据源只做结构化约定。"""

    def __init__(self, table: dict[str, PaperMetadata]) -> None:
        self._table = table
        self.calls = 0
        self.requested: list[list[str]] = []

    def load_metadata(self, paper_ids):  # noqa: ANN001, ANN202
        self.calls += 1
        self.requested.append(list(paper_ids))
        return {pid: self._table[pid] for pid in paper_ids if pid in self._table}


class TestHitMetadata:
    def test_title_is_none_without_metadata_store(self, tmp_path) -> None:
        """不传元数据源时行为与 M6 完全一致——老调用方一行都不用改。"""
        kb_store, vec_store = _build(tmp_path)
        retriever = Retriever(
            kb_store, vec_store, KB, embedder=_FakeEmbedder({QUERY: QUERY_VEC}), model_name=MODEL
        )

        hits = retriever.retrieve(QUERY, mode=MODE_SEMANTIC, k=4)

        assert hits
        assert all(hit.title is None for hit in hits)
        assert all(hit.authors == () for hit in hits)

    def test_hits_carry_title_when_store_provided(self, tmp_path) -> None:
        kb_store, vec_store = _build(tmp_path)
        meta = _FakeMetadataStore(
            {
                PAPER: PaperMetadata(
                    paper_id=PAPER,
                    title="Active Retrieval Augmented Generation",
                    authors=("Zhengbao Jiang", "Frank F. Xu"),
                    year=2023,
                )
            }
        )
        retriever = Retriever(
            kb_store,
            vec_store,
            KB,
            embedder=_FakeEmbedder({QUERY: QUERY_VEC}),
            model_name=MODEL,
            metadata_store=meta,
        )

        hits = retriever.retrieve(QUERY, mode=MODE_SEMANTIC, k=4)

        assert hits[0].title == "Active Retrieval Augmented Generation"
        assert hits[0].authors == ("Zhengbao Jiang", "Frank F. Xu")
        assert hits[0].year == 2023

    def test_metadata_is_fetched_once_per_query(self, tmp_path) -> None:
        """一条结果查一次库会变成 N 次查询；跑批时这是主要开销。

        这 4 个块同属一篇论文，去重后只该传 1 个 ``paper_id``——
        既省了 SQL 参数，也避免同一篇被读四遍。
        """
        kb_store, vec_store = _build(tmp_path)
        meta = _FakeMetadataStore({PAPER: PaperMetadata(paper_id=PAPER, title="标题")})
        retriever = Retriever(
            kb_store,
            vec_store,
            KB,
            embedder=_FakeEmbedder({QUERY: QUERY_VEC}),
            model_name=MODEL,
            metadata_store=meta,
        )

        retriever.retrieve(QUERY, mode=MODE_SEMANTIC, k=4)

        assert meta.calls == 1
        assert meta.requested[0] == [PAPER]

    def test_unknown_paper_keeps_empty_metadata(self, tmp_path) -> None:
        """库里没有身份记录不该让召回失败——降级成无标题即可。"""
        kb_store, vec_store = _build(tmp_path)
        meta = _FakeMetadataStore({})
        retriever = Retriever(
            kb_store,
            vec_store,
            KB,
            embedder=_FakeEmbedder({QUERY: QUERY_VEC}),
            model_name=MODEL,
            metadata_store=meta,
        )

        hits = retriever.retrieve(QUERY, mode=MODE_SEMANTIC, k=4)

        assert len(hits) == 4
        assert all(hit.title is None for hit in hits)

    def test_hybrid_mode_also_carries_metadata(self, tmp_path) -> None:
        kb_store, vec_store = _build(tmp_path)
        meta = _FakeMetadataStore({PAPER: PaperMetadata(paper_id=PAPER, title="标题")})
        retriever = Retriever(
            kb_store,
            vec_store,
            KB,
            embedder=_FakeEmbedder({QUERY: QUERY_VEC}),
            model_name=MODEL,
            metadata_store=meta,
        )

        hits = retriever.retrieve(QUERY, mode=MODE_HYBRID, k=3)

        assert hits
        assert all(hit.title == "标题" for hit in hits)


# ---------------------------------------------------------------- 类别范围过滤

SCOPED_QUERY = "scoped query"


def _build_scoped(tmp_path):
    db = tmp_path / "scoped.db"
    kb_store, vec_store = _CountingKBStore(db), VectorStore(db)
    chunks = [
        make_chunk(
            chunk_id="chk_a01", paper_id="ppr_aaa", kb_version=KB, chunk_index=0,
            text="检索增强生成 chunk 大小实验", char_start=0, char_end=14,
            source_file_sha256="a" * 64, locator={"page_from": 1, "page_to": 1},
        ),
        make_chunk(
            chunk_id="chk_a02", paper_id="ppr_aaa", kb_version=KB, chunk_index=1,
            text="金融因子模型与行业轮动", char_start=0, char_end=10,
            source_file_sha256="a" * 64, locator={"page_from": 2, "page_to": 2},
        ),
        make_chunk(
            chunk_id="chk_b01", paper_id="ppr_bbb", kb_version=KB, chunk_index=0,
            text="检索增强生成 检索增强生成 长上下文", char_start=0, char_end=18,
            source_file_sha256="b" * 64, locator={"page_from": 1, "page_to": 1},
        ),
    ]
    kb_store.save_ingest(
        SimpleNamespace(kb_version=_kb_version(KB, len(chunks)), papers=[], chunks=chunks)
    )
    ids = [chunk.chunk_id for chunk in chunks]
    vectors = np.array(
        [[0.9, 0.1, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [1.0, 0.0, 0.0, 0.0]],
        dtype=np.float32,
    )
    vec_store.save_vectors(KB, ids, vectors, model_name=MODEL)
    embedder = _FakeEmbedder({SCOPED_QUERY: [1, 0, 0, 0], "检索增强生成": [1, 0, 0, 0]})
    wrapped = _CountingVectorStore(vec_store)
    retriever = Retriever(kb_store, wrapped, KB, embedder=embedder, model_name=MODEL)
    return retriever, kb_store, embedder, wrapped, db


class TestPaperScope:
    def test_semantic_scope_ranks_only_subset(self, tmp_path) -> None:
        """ppr_bbb 的全库相似度最高（1.0），但类别过滤后不应出现。"""
        retriever, *_ = _build_scoped(tmp_path)

        hits = retriever.retrieve(SCOPED_QUERY, k=3, paper_scope={"ppr_aaa"})

        assert [hit.chunk_id for hit in hits] == ["chk_a01", "chk_a02"]

    def test_hybrid_scope_filters_both_routes(self, tmp_path) -> None:
        retriever, *_ = _build_scoped(tmp_path)

        hits = retriever.retrieve(
            "检索增强生成", mode=MODE_HYBRID, k=5, paper_scope={"ppr_aaa"}
        )

        assert hits
        assert all(hit.paper_id == "ppr_aaa" for hit in hits)
        assert "chk_b01" not in {hit.chunk_id for hit in hits}

    def test_scoped_bm25_is_built_on_subset_corpus(self, tmp_path) -> None:
        retriever, *_ = _build_scoped(tmp_path)
        retriever.retrieve("检索增强生成", mode=MODE_HYBRID, k=3, paper_scope={"ppr_aaa"})

        scoped = retriever._scoped_bm25[frozenset({"ppr_aaa"})]
        assert len(scoped) == 2

    def test_scope_cache_reuses_chunks_and_index(self, tmp_path) -> None:
        retriever, kb_store, embedder, *_ = _build_scoped(tmp_path)

        retriever.retrieve(SCOPED_QUERY, k=2, paper_scope={"ppr_aaa"})
        retriever.retrieve(SCOPED_QUERY, k=2, paper_scope={"ppr_aaa"})

        assert kb_store.load_kb_calls == 1
        assert embedder.calls == 2

    def test_empty_scope_returns_empty_without_building_index(self, tmp_path) -> None:
        retriever, kb_store, embedder, wrapped, _ = _build_scoped(tmp_path)

        assert retriever.retrieve(SCOPED_QUERY, paper_scope=set()) == []
        assert embedder.calls == 0
        assert kb_store.load_kb_calls == 0
        assert wrapped.loads == 0

    def test_unknown_version_still_raises_even_with_empty_scope(self, tmp_path) -> None:
        _, kb_store, embedder, _, db = _build_scoped(tmp_path)
        retriever = Retriever(
            kb_store, VectorStore(db), "kb_missing", embedder=embedder, model_name=MODEL
        )
        with pytest.raises(KeyError):
            retriever.retrieve(SCOPED_QUERY, paper_scope=set())
