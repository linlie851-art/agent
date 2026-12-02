"""存储层（M5 起，M4/M6 扩展）。

- ``KBStore``：M5 本地知识库三表（kb_versions / papers / chunks）。
- ``IdentityStore``：M4 身份索引两表（paper_identities / version_groups），
  让 ``paper_id`` 与版本族标识能跨轮次复用。
- ``VectorStore``：M6 chunk 向量表（chunk_embeddings），按版本+模型隔离。

三者可共用同一个 SQLite 文件。
"""

from paper_evidence_qa.storage.identity_store import IdentityStore
from paper_evidence_qa.storage.kb_store import KBStore
from paper_evidence_qa.storage.vector_store import VectorStore

__all__ = ["IdentityStore", "KBStore", "VectorStore"]
