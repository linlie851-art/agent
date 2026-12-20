"""在线检索留痕（M10）。

``SearchOutcome.retrieval_records`` 每源一条，记的是"上游给了多少、我们敢用多少、
哪个源挂了"。这些数字最终答案里看不到，但它们是 M11 中间指标（4.1.1）的原始
数据来源：留痕不做，评估就只能靠猜。

为什么独立成表而不是塞进 runs：``runs`` 记的是 M9 编排的一段轨迹（一次问答），
检索记录记的是 M2 的每一次跨源检索——一次运行可能触发多轮检索，一轮检索又
跨四个源。粒度不同，硬合并会让"这次运行检索了几次"变成需要反解 JSON 的派生量。

与其余 store 一样：``CREATE TABLE IF NOT EXISTS``，存量库打开就能用，零迁移。
"""

from __future__ import annotations

import json
import sqlite3
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from paper_evidence_qa.ids import random_id

if TYPE_CHECKING:  # pragma: no cover - 仅类型检查用
    from paper_evidence_qa.schemas import RetrievalRecord

_SCHEMA = """
CREATE TABLE IF NOT EXISTS retrieval_records (
    record_id        TEXT PRIMARY KEY,
    query            TEXT NOT NULL,
    normalized_query TEXT,
    target           TEXT NOT NULL,
    source_name      TEXT NOT NULL,
    filters_json     TEXT NOT NULL,
    executed_at      TEXT NOT NULL,
    round_index      INTEGER NOT NULL,
    result_count     INTEGER NOT NULL,
    kept_count       INTEGER,
    duration_ms      INTEGER,
    error_json       TEXT,
    created_at       TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_retrieval_query    ON retrieval_records(query);
CREATE INDEX IF NOT EXISTS idx_retrieval_source   ON retrieval_records(source_name);
CREATE INDEX IF NOT EXISTS idx_retrieval_created  ON retrieval_records(created_at);
"""

RECORD_ID_PREFIX = "rcd"
"""``rcd_`` 前缀，与 M1 的 RecordId 约束一致。"""


class RetrievalStore:
    """在线检索记录的持久化。与 KBStore / RunStore 共用一个库文件。"""

    def __init__(self, db_path: Path | str) -> None:
        # 跨线程复用：FastAPI 线程池会让同一会话的上下文落在不同线程上，
        # 默认 check_same_thread=True 会抛 ProgrammingError（sqlite3.threadsafety==3 可安全共享）。
        self._conn = sqlite3.connect(str(db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.executescript(_SCHEMA)
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> "RetrievalStore":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    # ---------- 写入 ----------

    def save(
        self,
        record: "RetrievalRecord",
        *,
        created_at: datetime | None = None,
    ) -> str:
        """保存一条检索记录，返回它自己的 ``record_id``（保留上游给的标识）。"""
        stamp = (created_at or datetime.now(UTC)).astimezone(UTC)
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO retrieval_records
                    (record_id, query, normalized_query, target, source_name,
                     filters_json, executed_at, round_index, result_count,
                     kept_count, duration_ms, error_json, created_at)
                VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)
                """,
                (
                    record.record_id,
                    record.query,
                    record.normalized_query,
                    record.target.value,
                    record.source_name.value,
                    json.dumps(record.filters, ensure_ascii=False),
                    record.executed_at.astimezone(UTC).isoformat(),
                    record.round_index,
                    record.result_count,
                    record.kept_count,
                    record.duration_ms,
                    record.error.model_dump_json() if record.error is not None else None,
                    stamp.isoformat(),
                ),
            )
        return record.record_id

    def save_many(
        self, records: "list[RetrievalRecord]", *, created_at: datetime | None = None
    ) -> int:
        """批量保存，返回写入条数。供发现管线一轮落四个源的记录。"""
        for record in records:
            self.save(record, created_at=created_at)
        return len(records)

    # ---------- 读取 ----------

    def load(self, record_id: str) -> dict[str, Any]:
        row = self._conn.execute(
            "SELECT * FROM retrieval_records WHERE record_id = ?", (record_id,)
        ).fetchone()
        if row is None:
            raise KeyError(f"没有这条检索记录：{record_id}")
        return _decode(dict(row))

    def list_recent(self, limit: int = 20) -> list[dict[str, Any]]:
        rows = self._conn.execute(
            "SELECT * FROM retrieval_records "
            "ORDER BY created_at DESC, rowid DESC LIMIT ?",
            (limit,),
        ).fetchall()
        return [_decode(dict(row)) for row in rows]

    def count(self) -> int:
        return int(self._conn.execute("SELECT COUNT(*) FROM retrieval_records").fetchone()[0])

    def failed_sources(self) -> list[str]:
        """有 error 的来源名（区别于"零结果"的正常来源）。"""
        rows = self._conn.execute(
            "SELECT DISTINCT source_name FROM retrieval_records "
            "WHERE error_json IS NOT NULL ORDER BY source_name"
        ).fetchall()
        return [row["source_name"] for row in rows]

    # ---------- 中间指标（评估设计 §4.1.1） ----------

    def retention_rate(self) -> float:
        """上游字段利用率：sum(kept) / sum(result)。无数据时为 0.0。"""
        row = self._conn.execute(
            "SELECT COALESCE(SUM(result_count), 0) AS total, "
            "COALESCE(SUM(kept_count), 0) AS kept FROM retrieval_records"
        ).fetchone()
        total = int(row["total"])
        return (int(row["kept"]) / total) if total else 0.0


def _decode(row: dict[str, Any]) -> dict[str, Any]:
    """把 JSON 列还原成对象，读侧拿到的是可直接用的 dict，不是裸字符串。"""
    for key in ("filters_json", "error_json"):
        raw = row.get(key)
        if raw:
            row[key.removesuffix("_json")] = json.loads(raw)
        row.pop(key, None)
    return row


__all__ = ["RECORD_ID_PREFIX", "RetrievalStore"]
