"""检索层（M6）。

离线（建库期，每个 kb_version 一次）：

- ``embedder``：BGE-M3 编码器与 ``Embedder`` 协议；
- ``index``：增量建索（只编码缺向量的 chunk）。

在线（每次提问）：

- ``semantic``：纯语义召回（余弦 top-k）；
- ``bm25``：词法召回（BM25，中文字符 bigram）；
- ``fusion``：RRF 融合两路名次；
- ``service``：统一入口 ``Retriever.retrieve(query, mode="semantic" | "hybrid")``。
"""

from paper_evidence_qa.retrieval.bm25 import BM25Index, bm25_search, tokenize
from paper_evidence_qa.retrieval.embedder import (
    BGEM3Embedder,
    Embedder,
    EmbeddingError,
    l2_normalize,
    resolve_model_dir,
)
from paper_evidence_qa.retrieval.fusion import rrf_fuse
from paper_evidence_qa.retrieval.hyde import HyDEExpander, HyDEError
from paper_evidence_qa.retrieval.index import IndexReport, index_chunks
from paper_evidence_qa.retrieval.semantic import Hit, SemanticIndex, semantic_search
from paper_evidence_qa.retrieval.service import (
    MODE_HYBRID,
    MODE_SEMANTIC,
    MODES,
    Retriever,
)

__all__ = [
    "BGEM3Embedder",
    "BM25Index",
    "Embedder",
    "EmbeddingError",
    "Hit",
    "HyDEExpander",
    "HyDEError",
    "IndexReport",
    "MODE_HYBRID",
    "MODE_SEMANTIC",
    "MODES",
    "Retriever",
    "SemanticIndex",
    "bm25_search",
    "index_chunks",
    "l2_normalize",
    "resolve_model_dir",
    "rrf_fuse",
    "semantic_search",
    "tokenize",
]
