"""统一召回入口（M6-5）：一个方法、一个参数切换两种召回模式。

对外只有::

    retriever = Retriever(kb_store, vector_store, "kb_xxx")
    hits = retriever.retrieve("长上下文为什么会退化", mode="hybrid", k=10)

``mode`` 这一行参数就是课题的核心对照实验：``semantic`` 只有 BGE-M3 向量召回，
``hybrid`` 是向量 + BM25 经 RRF 融合。两个模式共用同一套库、同一批 chunk、
同一个 ``kb_version``，差异只来自"有没有词法那一路"。

三个设计点：

1. **两份索引都懒加载、且只建一次**。向量矩阵读进内存、BM25 统计量算一遍，
   200 个问题的跑批才不会每问一次重读全库；
2. **模式决定取多少候选**：``candidate_k`` 默认比 ``k`` 大三倍（下限 20）。
   先宽召回再融合，才有"两路都认可"的块上浮的空间；只取 k 条再融合，
   RRF 能起的作用接近于零；
3. **不写库**。这里所有操作都是读，跑完之后 ``chunk_embeddings`` 一个字节都不变。
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Mapping
from dataclasses import replace

from paper_evidence_qa.retrieval.bm25 import BM25Index, bm25_search
from paper_evidence_qa.retrieval.embedder import MODEL_NAME, Embedder
from paper_evidence_qa.retrieval.fusion import DEFAULT_RRF_K, rrf_fuse
from paper_evidence_qa.retrieval.semantic import DEFAULT_K, Hit, SemanticIndex, semantic_search

MODE_SEMANTIC = "semantic"
MODE_HYBRID = "hybrid"
MODES = (MODE_SEMANTIC, MODE_HYBRID)

CANDIDATE_FACTOR = 3
"""混合模式下每路取回的候选数 = k × 这个系数。"""

CANDIDATE_FLOOR = 20
"""候选数下限。k 很小（比如 3）时，只取 9 条候选会让融合几乎没有腾挪空间。"""


class Retriever:
    """绑定一个知识库版本的召回器。

    为什么绑定版本而不是每次传参：一次实验必须在**同一版分块、同一批向量**上跑完，
    版本散落在调用处就迟早会串。换版本就换一个 ``Retriever``，一个对象一次实验。
    """

    def __init__(
        self,
        kb_store,  # noqa: ANN001 — 避免 storage 与 retrieval 的循环导入，只做结构化约定
        vector_store,  # noqa: ANN001
        kb_version: str,
        *,
        embedder: Embedder | None = None,
        model_name: str = MODEL_NAME,
        rrf_k: int = DEFAULT_RRF_K,
        weights: Mapping[str, float] | None = None,
        metadata_store=None,  # noqa: ANN001 — 只需有 load_metadata(paper_ids)
        hyde=None,  # noqa: ANN001 — HyDEExpander；不注入则 use_hyde=True 会报错
    ) -> None:
        if embedder is not None and embedder.model_name != model_name:
            raise ValueError(
                f"嵌入模型 {embedder.model_name} 与索引模型 {model_name} 不一致——"
                "不同模型的向量空间不可比较，查出来的分数没有意义"
            )
        self.kb_version = kb_version
        self.model_name = model_name
        self.rrf_k = rrf_k
        self.weights = dict(weights) if weights else None
        self._kb_store = kb_store
        self._vector_store = vector_store
        self._embedder = embedder
        self._metadata_store = metadata_store
        self._hyde = hyde
        self._semantic_index: SemanticIndex | None = None
        self._bm25_index: BM25Index | None = None
        self._all_chunks = None
        self._scoped_semantic: dict[frozenset[str], SemanticIndex] = {}
        self._scoped_bm25: dict[frozenset[str], BM25Index] = {}
        self._version_checked = False

    # ---------- 懒加载 ----------

    @property
    def embedder(self) -> Embedder:
        """默认用 BGE-M3；构造本身不碰磁盘，真正加载发生在第一次编码。"""
        if self._embedder is None:
            from paper_evidence_qa.retrieval.embedder import BGEM3Embedder

            self._embedder = BGEM3Embedder()
        return self._embedder

    @property
    def semantic_index(self) -> SemanticIndex:
        if self._semantic_index is None:
            self._semantic_index = SemanticIndex.load(
                self._vector_store,
                self._kb_store,
                self.kb_version,
                model_name=self.model_name,
            )
        return self._semantic_index

    @property
    def bm25_index(self) -> BM25Index:
        """首次构建时读全版 chunk 文本（2.6k 块 ≈ 3 MB），之后常驻内存。"""
        if self._bm25_index is None:
            chunks = self._load_all_chunks()
            self._bm25_index = BM25Index.build(chunks, kb_version=self.kb_version)
        return self._bm25_index

    def _load_all_chunks(self) -> list:  # noqa: ANN401 — Chunk 列表，避免与 schemas 耦合
        if self._all_chunks is None:
            _, chunks = self._kb_store.load_kb(self.kb_version)
            self._all_chunks = list(chunks)
        return self._all_chunks

    def _scoped_bm25_index(self, scope: frozenset[str]) -> BM25Index:
        """类别/临时范围专用的 BM25 索引：只在子集语料上统计 idf 与平均长度。

        BM25 的 idf、文档长度归一化都是语料级统计。拿全库索引排序再按论文过滤，
        子集外的常用词会压低子集内词项的 idf，名次已经不是"这个类别里的名次"。
        """
        cached = self._scoped_bm25.get(scope)
        if cached is None:
            subset = [chunk for chunk in self._load_all_chunks() if chunk.paper_id in scope]
            cached = BM25Index.build(subset, kb_version=self.kb_version)
            self._scoped_bm25[scope] = cached
        return cached

    def _scoped_semantic_index(self, scope: frozenset[str]) -> SemanticIndex:
        cached = self._scoped_semantic.get(scope)
        if cached is None:
            subset_ids = {
                chunk.chunk_id
                for chunk in self._load_all_chunks()
                if chunk.paper_id in scope
            }
            cached = self.semantic_index.subset(subset_ids)
            self._scoped_semantic[scope] = cached
        return cached

    def _ensure_version(self) -> None:
        # 版本不存在必须报 KeyError：静默返回 [] 会让"库是空的"和"版本写错了"
        # 看起来一模一样，而后者在跑批里是灾难（整张表全是 0 分）。
        if not self._version_checked:
            self._kb_store.get_kb_version(self.kb_version)
            self._version_checked = True

    # ---------- 召回 ----------

    def retrieve(
        self,
        query: str,
        *,
        mode: str = MODE_SEMANTIC,
        k: int = DEFAULT_K,
        candidate_k: int | None = None,
        use_hyde: bool = False,
        on_hypothesis: Callable[[str], None] | None = None,
        paper_scope: Collection[str] | None = None,
    ) -> list[Hit]:
        """返回按相关度排序的 ``Hit``；``mode`` 决定走哪几路。

        ``use_hyde=True`` 时先用注入的改写器把问题写成假设论文段落：
        语义路用该段落编码（更接近论文正文的用词与落点），BM25 路仍用原问题
        （假设段落里的猜测术语会污染词法匹配）。假设段落通过 ``on_hypothesis``
        回调交给调用方留痕，不改 ``Hit`` 的结构。

        ``paper_scope`` 是论文 ID 集合（类别过滤或自定义临时范围）：语义路取
        这些论文的向量子集再打分，BM25 在这些论文的子集语料上重建索引再打分；
        两路都**不会**先全库排序再过滤。传空集合返回空列表，不静默回退全库。
        """
        text = (query or "").strip()
        if not text:
            raise ValueError("查询不能为空")
        if k < 1:
            raise ValueError("k 必须 ≥ 1")
        normalized = (mode or "").strip().lower()
        if normalized not in MODES:
            raise ValueError(f"未知召回模式 {mode!r}，可选：{'、'.join(MODES)}")
        if candidate_k is not None and candidate_k < 1:
            raise ValueError("candidate_k 必须 ≥ 1")

        self._ensure_version()

        scope: frozenset[str] | None = (
            frozenset(paper_scope) if paper_scope is not None else None
        )
        if scope is not None and not scope:
            return []

        semantic_query = text
        if use_hyde:
            # 没注入改写器就报错，不静默退回原问题——否则"开了 HyDE"与"没开"看起来一样
            if self._hyde is None:
                raise ValueError(
                    "启用了 HyDE（use_hyde=True），但 Retriever 没有注入改写器；"
                    "构造时传入 hyde=HyDEExpander(chat)"
                )
            hypothesis = self._hyde.expand(text)
            if on_hypothesis is not None:
                on_hypothesis(hypothesis)
            semantic_query = hypothesis

        if normalized == MODE_SEMANTIC:
            index = (
                self.semantic_index
                if scope is None
                else self._scoped_semantic_index(scope)
            )
            hits = semantic_search(index, self.embedder, semantic_query, k=k)
            return self._with_metadata(hits)

        if candidate_k is None:
            candidate_k = max(k * CANDIDATE_FACTOR, CANDIDATE_FLOOR)
        semantic_index = (
            self.semantic_index if scope is None else self._scoped_semantic_index(scope)
        )
        bm25_index = self.bm25_index if scope is None else self._scoped_bm25_index(scope)
        rankings = {
            "semantic": semantic_search(
                semantic_index, self.embedder, semantic_query, k=candidate_k
            ),
            "bm25": bm25_search(bm25_index, text, k=candidate_k),
        }
        fused = rrf_fuse(
            rankings,
            k=self.rrf_k,
            weights=self.weights,
            top_n=k,
        )
        return self._with_metadata(fused)

    def _with_metadata(self, hits: list[Hit]) -> list[Hit]:
        """给命中补上论文标题/作者/年份。

        **一次查完所有 paper_id**，不是逐条查：一条结果一次查询在单次问答里
        看不出来，但 M11 的评估要跑几百个 query × top-k，会退化成几千次 SQL。
        top-k 里的块通常只来自少数几篇论文，批量查一次就够。

        没配元数据源、或库里查不到对应记录时，原样返回——降级成"无标题"，
        绝不让元数据缺失挡住召回本身。
        """
        if self._metadata_store is None or not hits:
            return hits

        metadata = self._metadata_store.load_metadata(
            list(dict.fromkeys(hit.paper_id for hit in hits))
        )
        if not metadata:
            return hits

        enriched: list[Hit] = []
        for hit in hits:
            meta = metadata.get(hit.paper_id)
            if meta is None:
                enriched.append(hit)
                continue
            enriched.append(
                replace(
                    hit,
                    title=meta.title,
                    authors=tuple(meta.authors),
                    year=meta.year,
                )
            )
        return enriched


__all__ = [
    "CANDIDATE_FACTOR",
    "CANDIDATE_FLOOR",
    "MODE_HYBRID",
    "MODE_SEMANTIC",
    "MODES",
    "Retriever",
]
