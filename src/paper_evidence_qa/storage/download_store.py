"""下载记录 SQLite 存储（M3-4）。

职责：把 ``DownloadRecord`` 持久化到 ``download_records`` 表，与 M5 的
知识库三表共用同一个 SQLite 文件（``kb.sqlite3``），让下载记录可审计、
可追溯。

设计要点：
- 契约字段不重复：``DownloadRecord`` 已有的字段原样落列；契约里没有的
  ``license`` / ``local_path`` 作为存储层扩展列持有（不往模型里塞同义字段）；
- 幂等：``download_id`` 为主键，``INSERT OR REPLACE``——同一 ID 重复写入
  更新本次结果（如首次失败、重试成功），审计上更合理；
- 零依赖：只用标准库 ``sqlite3``；建表由代码完成，不依赖迁移工具。
"""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

from paper_evidence_qa.schemas import DownloadRecord

# 只建下载表——kb_versions / papers / chunks 由 KBStore 在同一库里建。
# CREATE IF NOT EXISTS 保证与本库已有表共存。
_SCHEMA = """
CREATE TABLE IF NOT EXISTS download_records (
    download_id     TEXT PRIMARY KEY,
    paper_id        TEXT NOT NULL,
    url             TEXT NOT NULL,
    status          TEXT NOT NULL,
    checked_at      TEXT NOT NULL,
    file_type       TEXT,
    file_size_bytes INTEGER,
    sha256          TEXT,
    failure_reason  TEXT,
    license         TEXT,
    local_path      TEXT
);
"""


class DownloadStore:
    """下载记录存储入口。``db_path`` 指向 SQLite 文件（与 KBStore 同一个）。"""

    def __init__(self, db_path: Path | str) -> None:
        # 跨线程复用：FastAPI 线程池会让同一会话的上下文落在不同线程上，
        # 默认 check_same_thread=True 会抛 ProgrammingError（sqlite3.threadsafety==3 可安全共享）。
        self._conn = sqlite3.connect(str(db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.executescript(_SCHEMA)
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()

    # ---------- 写入 ----------

    def save(
        self,
        record: DownloadRecord,
        *,
        paper_id: str,
        license: str | None = None,
        local_path: str | None = None,
    ) -> None:
        """写入一条下载记录。

        ``paper_id`` / ``license`` / ``local_path`` 单独传：前两个虽在
        candidate 上，但不属于 DownloadRecord 契约；local_path 是本地落点。
        """
        with self._conn:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO download_records
                    (download_id, paper_id, url, status, checked_at,
                     file_type, file_size_bytes, sha256, failure_reason,
                     license, local_path)
                VALUES (?,?,?,?,?,?,?,?,?,?,?)
                """,
                (
                    record.download_id, paper_id, record.url,
                    record.status.value, record.checked_at.isoformat(),
                    record.file_type, record.file_size_bytes, record.sha256,
                    record.failure_reason, license, local_path,
                ),
            )

    # ---------- 读取 ----------

    def get(self, download_id: str) -> dict[str, Any] | None:
        row = self._conn.execute(
            "SELECT * FROM download_records WHERE download_id = ?", (download_id,)
        ).fetchone()
        return dict(row) if row is not None else None

    def list_by_paper(self, paper_id: str) -> list[dict[str, Any]]:
        return [
            dict(r)
            for r in self._conn.execute(
                "SELECT * FROM download_records WHERE paper_id = ? ORDER BY checked_at",
                (paper_id,),
            )
        ]

    def list_all(self) -> list[dict[str, Any]]:
        return [
            dict(r)
            for r in self._conn.execute(
                "SELECT * FROM download_records ORDER BY checked_at"
            )
        ]
