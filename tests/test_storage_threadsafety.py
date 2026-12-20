"""存储连接的跨线程可用性（BUG：SQLite objects created in a thread...）。

FastAPI 的 sync 端点跑在线程池里：同一 session 的 ToolContext（内含各 Store 的
SQLite 连接）会被不同请求复用，而请求可能落在不同线程上。默认 sqlite3.connect
开了 check_same_thread=True，跨线程一用就抛 ProgrammingError——表现为对话里
"下载失败……工具内部报错"。这里锁定：各 Store 的连接必须允许在别的线程使用。
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from paper_evidence_qa.storage.answer_store import AnswerStore
from paper_evidence_qa.storage.category_store import CategoryStore
from paper_evidence_qa.storage.download_store import DownloadStore
from paper_evidence_qa.storage.identity_store import IdentityStore
from paper_evidence_qa.storage.kb_store import KBStore
from paper_evidence_qa.storage.retrieval_store import RetrievalStore
from paper_evidence_qa.storage.run_store import RunStore
from paper_evidence_qa.storage.vector_store import VectorStore

STORES = [
    KBStore,
    VectorStore,
    DownloadStore,
    RetrievalStore,
    AnswerStore,
    IdentityStore,
    RunStore,
    CategoryStore,
]


@pytest.mark.parametrize("store_cls", STORES, ids=lambda cls: cls.__name__)
def test_store_connection_usable_from_other_thread(tmp_path: Path, store_cls) -> None:
    db = tmp_path / "kb.sqlite3"
    store = store_cls(db)  # 在主线程创建连接
    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            row = pool.submit(lambda: store._conn.execute("SELECT 1").fetchone()[0]).result()
        assert row == 1
    finally:
        store.close()


def test_kb_store_public_read_from_other_thread(tmp_path: Path) -> None:
    store = KBStore(tmp_path / "kb.sqlite3")
    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            versions = pool.submit(store.list_kb_versions).result()
        assert versions == []
    finally:
        store.close()
