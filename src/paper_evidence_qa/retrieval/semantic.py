"""纯语义召回（M6-2）。

把问题编码成向量，在**一个版本、一个模型**的向量里按余弦排出 top-k，
再把命中的块从 ``chunks`` 表取回原文与页码。这是"用一句话从库里捞出真实段落"的第一步。

三个刻意的边界：

1. **分数就是余弦**（向量出口已 L2 归一化，点积即余弦），范围 [0,1]；
   ``min_score`` 默认不过滤——排序和阈值是两件事，在召回层偷偷截断会让 M11
   算 recall@k 时说不清"是阈值砍的还是本来就没有"；
2. **只认一个版本 + 一个模型**：跨版本混查会让"这次召回用的是哪版分块"说不清，
   实验口径随之失效；
3. **确定性**：等分时按 ``chunk_id`` 升序（``argsort`` 稳定排序 + 矩阵按 ID 升序加载），
   同一 query 跑两次结果逐位相同，否则指标没有意义。
"""

from __future__ import annotations

from collections.abc import Collection
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from paper_evidence_qa.retrieval.embedder import MODEL_NAME, l2_normalize

if TYPE_CHECKING:  # pragma: no cover - 仅类型检查用
    from paper_evidence_qa.retrieval.embedder import Embedder
    from paper_evidence_qa.storage.kb_store import KBStore
    from paper_evidence_qa.storage.vector_store import VectorStore

DEFAULT_K = 10
"""召回条数的默认值：10 × 1200 字 ≈ 12k 字，是 M8 prompt 的预算基准。"""


@dataclass(frozen=True)
class Hit:
    """一条召回结果。

    刻意不复用 ``Chunk``：``Chunk`` 是入库契约（带 ``source_file_sha256``、``char_end``
    等 M5 关心的字段），``Hit`` 是检索契约（带分数与名次）。混用会让 M8 拿到一堆
    无关字段，也会让以后加 ``bm25_score`` / ``rrf_score`` 时污染领域模型。
    """

    chunk_id: str
    paper_id: str
    score: float
    rank: int
    chunk_index: int
    page_from: int | None
    page_to: int | None
    text: str
    routes: tuple[str, ...] = ()
    """这条命中来自哪几路召回（``semantic`` / ``bm25``）。融合后可能有两路。

    留成默认空元组，是为了让 M6-2 的既有调用方（只关心排序与原文）不必改一行。
    """
    route_ranks: tuple[tuple[str, int], ...] = ()
    """每一路给出的原始名次。诊断用：某条结果一路第 1、另一路第 40，
    与两路都第 3，RRF 分数可能相近，但成因完全不同。"""

    title: str | None = None
    """论文标题，供 M8 拼引用（``[1] Active Retrieval Augmented Generation, p.3``）。

    默认 ``None`` 而不是空串：库里查不到身份记录与"论文确实没有标题"是两回事，
    下游据此决定是显示"未知标题"还是干脆省略。
    """
    authors: tuple[str, ...] = ()
    year: int | None = None

    @property
    def citation_label(self) -> str:
        """一行可读的出处，缺什么就少写什么。

        ``张三 (2024) p.3 块12`` → ``(2024) p.3 块12`` → ``p.3 块12`` → ``ppr_xxx``。
        每一步退化都是真实存在的：4 篇历史论文里只有 1 篇能刮到作者。

        块序号（``chunk_index + 1``，人类可读从 1 起）不可省：同一页常切出多个块，
        ``Pipitone 等 (2024) p.6`` 这样的标签会让同页两块完全相同，读者分不清
        ``[1]`` 和 ``[4]`` 指的不是同一段——页码对但定位不了。M11 的"引用可定位率"
        也依赖它。
        """
        parts: list[str] = []
        if self.authors:
            first = self.authors[0]
            parts.append(f"{first} 等" if len(self.authors) > 1 else first)
        else:
            parts.append(self.title or self.paper_id)
        if self.year is not None:
            parts.append(f"({self.year})")
        if self.page_from is not None:
            pages = (
                f"p.{self.page_from}"
                if self.page_to in (None, self.page_from)
                else f"pp.{self.page_from}-{self.page_to}"
            )
            parts.append(pages)
        # 块序号区分同页多块；chunk_index 从 0 起，展示从 1 起
        parts.append(f"块{self.chunk_index + 1}")
        return " ".join(parts)


class SemanticIndex:
    """一个版本的向量快照：加载一次，反复查询。

    每次查询都重读库，200 个问题的评估跑批会被 IO 拖垮；矩阵进内存后一次点积是
    微秒级。删掉内存或重启进程都不影响库——这里不产生任何新数据。
    """

    def __init__(
        self,
        *,
        kb_version: str,
        model_name: str,
        ids: list[str],
        matrix: np.ndarray,
        kb_store: "KBStore",
    ) -> None:
        self.kb_version = kb_version
        self.model_name = model_name
        self._ids = list(ids)
        # 入口再归一化一次：写入侧虽有校验，但未归一化的向量会让"余弦"悄悄变成
        # "点积"，分数越界且不报错。宁可在这里付一次 10MB 的拷贝。
        self._matrix = l2_normalize(matrix) if len(ids) else matrix
        self._kb_store = kb_store

    @classmethod
    def load(
        cls,
        vector_store: "VectorStore",
        kb_store: "KBStore",
        kb_version: str,
        *,
        model_name: str = MODEL_NAME,
    ) -> "SemanticIndex":
        ids, matrix = vector_store.load_matrix(kb_version, model_name=model_name)
        return cls(
            kb_version=kb_version,
            model_name=model_name,
            ids=ids,
            matrix=matrix,
            kb_store=kb_store,
        )

    def __len__(self) -> int:
        return len(self._ids)

    def __bool__(self) -> bool:
        return bool(self._ids)

    @property
    def ids(self) -> list[str]:
        return list(self._ids)

    def subset(self, chunk_ids: Collection[str]) -> "SemanticIndex":
        """只保留给定 ``chunk_id`` 的行，返回新的索引视图。

        类别过滤必须在打分前取子集，而不是全库取 top-k 再筛论文：子集外的块
        可能占满 top-k，筛完一条不剩。矩阵只有几十 MB，按行索引复制代价可忽略。
        """
        keep = set(chunk_ids)
        positions = [i for i, chunk_id in enumerate(self._ids) if chunk_id in keep]
        if len(positions) == len(self._ids):
            return self
        if not positions:
            width = self._matrix.shape[1] if self._matrix.ndim == 2 else 0
            matrix = np.zeros((0, width), dtype=np.float32)
        else:
            matrix = self._matrix[positions]
        return SemanticIndex(
            kb_version=self.kb_version,
            model_name=self.model_name,
            ids=[self._ids[i] for i in positions],
            matrix=matrix,
            kb_store=self._kb_store,
        )

    def score(self, query_vector: np.ndarray) -> np.ndarray:
        """返回每一行与查询的余弦分数。"""
        query = np.asarray(query_vector, dtype=np.float32).reshape(-1)
        if self._matrix.size and query.shape[0] != self._matrix.shape[1]:
            raise ValueError(
                f"查询向量维度 {query.shape[0]} 与索引维度 "
                f"{self._matrix.shape[1]} 不一致——换了模型没换 model_name？"
            )
        return self._matrix @ l2_normalize(query)[0]


def semantic_search(
    index: SemanticIndex,
    embedder: "Embedder",
    query: str,
    *,
    k: int = DEFAULT_K,
    min_score: float | None = None,
) -> list[Hit]:
    """纯语义召回：返回按余弦降序的 ``Hit`` 列表。"""
    text = (query or "").strip()
    if not text:
        raise ValueError("查询不能为空")
    if k < 1:
        raise ValueError("k 必须 ≥ 1")
    if embedder.model_name != index.model_name:
        raise ValueError(
            f"查询用的模型是 {embedder.model_name}，索引是 {index.model_name}——"
            "不同模型的向量空间不可比较"
        )
    if not index:
        return []

    scores = index.score(embedder.encode([text])[0])
    order = np.argsort(-scores, kind="stable")[:k]
    selected = [(index.ids[i], float(scores[i])) for i in order]
    if min_score is not None:
        selected = [(chunk_id, score) for chunk_id, score in selected if score >= min_score]
    if not selected:
        return []

    chunks = {
        chunk.chunk_id: chunk
        for chunk in index._kb_store.get_chunks(  # noqa: SLF001 — 同包内的检索视图
            index.kb_version, [chunk_id for chunk_id, _ in selected]
        )
    }
    hits: list[Hit] = []
    for chunk_id, score in selected:
        chunk = chunks.get(chunk_id)
        if chunk is None:  # 有向量没原文：跳过而不是崩，库坏了也得能查
            continue
        locator = chunk.locator
        page_from = getattr(locator, "page_from", None)
        page_to = getattr(locator, "page_to", None)
        hits.append(
            Hit(
                chunk_id=chunk.chunk_id,
                paper_id=chunk.paper_id,
                score=score,
                rank=len(hits) + 1,
                chunk_index=chunk.chunk_index,
                page_from=page_from,
                page_to=page_to,
                text=chunk.text,
                routes=("semantic",),
                route_ranks=(("semantic", len(hits) + 1),),
            )
        )
    return hits


__all__ = ["DEFAULT_K", "Hit", "SemanticIndex", "semantic_search"]
