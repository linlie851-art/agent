"""增量建索（M6-1）。

"只对缺向量的 chunk 调模型"不是锦上添花的优化，而是可用性底线：
全量重算一个版本要 4~6 分钟（CPU 100~150ms/块 × 2.6k 块），
每次跑 demo 都等 5 分钟，chunk size 对照实验就做不下去了。

约束：一次只允许一个 ``kb_version``。跨版本混在一起建索，向量表能存下，
但"这次召回用的是哪版分块"就说不清了，实验口径随之失效。
"""

from __future__ import annotations

from collections.abc import Callable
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
    notify: "Callable[[int, int], None] | None" = None,
) -> IndexReport:
    """把 ``chunks`` 里缺向量的部分补齐。已有向量的块不重复编码。

    传入 ``kb_store`` 时顺带回填 ``KBVersion.embedding_model``——向量与"哪个模型产的"
    必须同时落库。两者分开写，迟早出现"库里有向量、版本表说没模型"的库。

    ``notify(pending, total)`` 在**跨版本复用之后、真正编码之前**回调，报的是复用后
    真正要编码的块数。调用方据此给用户进度提示——若在复用前用 ``pending_chunk_ids``
    估算，新版本整版都会被误报为待编码（2026-12-19 实测把 4 块说成 1504 块）。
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

    all_ids = [chunk.chunk_id for chunk in items]
    pending = store.pending_chunk_ids(
        kb_version, all_ids, model_name=embedder.model_name
    )

    # 跨版本复用：加一篇论文会生成新 kb_version，旧块 chunk_id 不变却被判为 pending。
    # 若传了 kb_store，先从其他版本把同 chunk_id 的向量复制过来，剩下的才真正编码。
    # 这样编码量只跟新增块成正比，不再随库增长（chunk_id 相同 ⇒ 原文与策略相同）。
    if pending and kb_store is not None:
        sources = store.find_vector_sources(
            pending, model_name=embedder.model_name, exclude_version=kb_version
        )
        by_source: dict[str, list[str]] = {}
        for chunk_id in pending:
            source = sources.get(chunk_id)
            if source is not None:
                by_source.setdefault(source, []).append(chunk_id)
        for source, chunk_ids in by_source.items():
            store.copy_vectors_from(
                source, kb_version, chunk_ids, model_name=embedder.model_name
            )
        pending = [cid for cid in pending if cid not in sources]

    # 复用已结束，此刻的 pending 才是真正要编码的块数。提前通知，别等编码完才说。
    # 全部命中复用（pending=0）时不打扰用户——没有编码任务，无需"正在编码"提示。
    if pending and notify is not None:
        notify(len(pending), len(items))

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
