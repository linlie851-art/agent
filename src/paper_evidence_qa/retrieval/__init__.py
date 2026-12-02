"""检索层（M6）。

- ``embedder``：BGE-M3 编码器与 ``Embedder`` 协议；
- ``index``：增量建索（只编码缺向量的 chunk）；
- ``semantic``：纯语义召回（余弦 top-k）；
- 后续：``bm25``（词法召回）、``fusion``（RRF）、``service``（统一入口，两种模式可切换）。
"""

from paper_evidence_qa.retrieval.embedder import (
    BGEM3Embedder,
    Embedder,
    EmbeddingError,
    l2_normalize,
    resolve_model_dir,
)
from paper_evidence_qa.retrieval.index import IndexReport, index_chunks
from paper_evidence_qa.retrieval.semantic import Hit, SemanticIndex, semantic_search

__all__ = [
    "BGEM3Embedder",
    "Embedder",
    "EmbeddingError",
    "Hit",
    "IndexReport",
    "SemanticIndex",
    "index_chunks",
    "l2_normalize",
    "resolve_model_dir",
    "semantic_search",
]
