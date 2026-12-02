"""增量建索（M6-1）。

"只对缺向量的 chunk 调模型"不是锦上添花的优化，而是可用性底线：
全量重算一个版本要 4~6 分钟（CPU 100~150ms/块 × 2.6k 块），
每次跑 demo 都等 5 分钟，chunk size 对照实验就做不下去了。

约束：一次只允许一个 ``kb_version``。跨版本混在一起建索，向量表能存下，
但"这次召回用的是哪版分块"就说不清了，实验口径随之失效。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Sequence

if TYPE_CHECKING:  # pragma: no cover - 仅类型检查用
    from paper_evidence_qa.retrieval.embedder import Embedder
    from paper_evidence_qa.schemas import Chunk
    from paper_evidence_qa.storage.kb_store import KBStore
    from paper_evidence_qa.storage.vector_store import VectorStore


@dataclass(frozen=True)
class IndexReport:
    """一次建索的结果。数字要能直接回答"这次花了多少模型调用"。"""

    kb_version: str
    model_name: str
    total: int
    embedded: int
    skipped: int

    @property
    def is_noop(self) -> bool:
        return self.embedded == 0


def index_chunks(
    store: "VectorStore",
    embedder: "Embedder",
    chunks: Sequence["Chunk"],
    *,
    batch_size: int = 8,
    kb_store: "KBStore | None" = None,
) -> IndexReport:
    """把 ``chunks`` 里缺向量的部分补齐。已有向量的块不重复编码。

    传入 ``kb_store`` 时顺带回填 ``KBVersion.embedding_model``——向量与"哪个模型产的"
    必须同时落库。两者分开写，迟早出现"库里有向量、版本表说没模型"的库。
    """
    items = list(chunks)
    if not items:
        raise ValueError("没有 chunk 可索引")

    versions = {chunk.kb_version for chunk in items}
    if len(versions) != 1:
        raise ValueError(
            f"一次只能索引一个知识库版本，收到 {len(versions)} 个：{sorted(versions)}"
        )
    kb_version = versions.pop()

    pending = store.pending_chunk_ids(
        kb_version, [chunk.chunk_id for chunk in items], model_name=embedder.model_name
    )
    if pending:
        by_id = {chunk.chunk_id: chunk for chunk in items}
        vectors = embedder.encode(
            [by_id[chunk_id].text for chunk_id in pending], batch_size=batch_size
        )
        store.save_vectors(kb_version, pending, vectors, model_name=embedder.model_name)

    if kb_store is not None:
        kb_store.set_embedding_model(kb_version, embedder.model_name)

    return IndexReport(
        kb_version=kb_version,
        model_name=embedder.model_name,
        total=len(items),
        embedded=len(pending),
        skipped=len(items) - len(pending),
    )


__all__ = ["IndexReport", "index_chunks"]
