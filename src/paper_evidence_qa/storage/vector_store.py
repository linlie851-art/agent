"""chunk 向量表（M6-1）。

为什么不改 M5 的 ``chunks`` 表：那张表记"原文怎么切"，向量记"用哪个模型编码成了什么"，
生命周期不同——换模型要重编码但不能动原文，删向量也不该毁 chunk。所以单开一张表，
``CREATE TABLE IF NOT EXISTS``，存量库打开就能用，零迁移。

为什么不用向量数据库：2.6k 块 × 1024 维的暴力点积是毫秒级，而 external DB 会引入
不可控状态，让"检索结果绑定 kb_version 可复现"这条承诺没法验证。

主键 ``(kb_version, chunk_id, model_name)`` 三列：允许同一 chunk 存多个模型的向量，
横向对比（bge-m3 vs 其他）时互不覆盖；同时换分块参数（换 kb_version）天然隔离。
"""

from __future__ import annotations

import sqlite3
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

_SCHEMA = """
CREATE TABLE IF NOT EXISTS chunk_embeddings (
    kb_version  TEXT NOT NULL,
    chunk_id    TEXT NOT NULL,
    model_name  TEXT NOT NULL,
    dimension   INTEGER NOT NULL,
    vector      BLOB NOT NULL,
    embedded_at TEXT NOT NULL,
    PRIMARY KEY (kb_version, chunk_id, model_name)
);

CREATE INDEX IF NOT EXISTS idx_chunk_embeddings_kb_model
    ON chunk_embeddings(kb_version, model_name);
"""


def _utc_now() -> str:
    return datetime.now(UTC).isoformat()


def _dedupe(items: Sequence[str]) -> list[str]:
    """保序去重。重复 ID 会让待办列表里同一块出现两次，白调一遍模型。"""
    seen: set[str] = set()
    result: list[str] = []
    for item in items:
        if item not in seen:
            seen.add(item)
            result.append(item)
    return result


class VectorStore:
    """向量存储入口。与 ``KBStore`` / ``IdentityStore`` 可共用同一个 SQLite 文件。"""

    def __init__(self, db_path: Path | str) -> None:
        self._conn = sqlite3.connect(str(db_path))
        self._conn.row_factory = sqlite3.Row
        self._conn.executescript(_SCHEMA)
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()

    # ---------- 写入 ----------

    def save_vectors(
        self,
        kb_version: str,
        chunk_ids: Sequence[str],
        vectors: np.ndarray | Sequence[Sequence[float]],
        *,
        model_name: str,
    ) -> int:
        """写入/更新向量，返回写入行数。同一 ``(版本, chunk, 模型)`` 重复写是更新。"""
        ids = list(chunk_ids)
        matrix = np.asarray(vectors, dtype=np.float32)

        if not ids:
            return 0
        if matrix.ndim != 2:
            raise ValueError("vectors 必须是二维矩阵（行 = chunk，列 = 维度）")
        if matrix.shape[0] != len(ids):
            raise ValueError(
                f"chunk_ids 与 vectors 行数不一致：{len(ids)} vs {matrix.shape[0]}"
            )
        if matrix.shape[1] == 0:
            raise ValueError("向量维度不能为 0")
        if not np.isfinite(matrix).all():
            raise ValueError("向量中含 NaN/Inf，写入后相似度排序会静默错乱")

        dimension = int(matrix.shape[1])
        known = self._dimension_of(kb_version, model_name)
        if known is not None and known != dimension:
            raise ValueError(
                f"模型 {model_name} 在版本 {kb_version} 上已存 {known} 维向量，"
                f"不能混入 {dimension} 维——换模型请换 model_name"
            )

        now = _utc_now()
        rows = [
            (
                kb_version,
                chunk_id,
                model_name,
                dimension,
                np.ascontiguousarray(matrix[index], dtype=np.float32).tobytes(),
                now,
            )
            for index, chunk_id in enumerate(ids)
        ]
        with self._conn:
            self._conn.executemany(
                """
                INSERT INTO chunk_embeddings
                    (kb_version, chunk_id, model_name, dimension, vector, embedded_at)
                VALUES (?,?,?,?,?,?)
                ON CONFLICT(kb_version, chunk_id, model_name) DO UPDATE SET
                    dimension   = excluded.dimension,
                    vector      = excluded.vector,
                    embedded_at = excluded.embedded_at
                """,
                rows,
            )
        return len(rows)

    # ---------- 读取 ----------

    def existing_chunk_ids(
        self, kb_version: str, *, model_name: str | None = None
    ) -> set[str]:
        sql = "SELECT chunk_id FROM chunk_embeddings WHERE kb_version = ?"
        params: list[object] = [kb_version]
        if model_name is not None:
            sql += " AND model_name = ?"
            params.append(model_name)
        return {row["chunk_id"] for row in self._conn.execute(sql, params)}

    def pending_chunk_ids(
        self,
        kb_version: str,
        chunk_ids: Sequence[str],
        *,
        model_name: str | None = None,
    ) -> list[str]:
        """返回还没向量的 chunk，**保持传入顺序**（顺序决定分批与日志可读性）。"""
        existing = self.existing_chunk_ids(kb_version, model_name=model_name)
        return [cid for cid in _dedupe(chunk_ids) if cid not in existing]

    def load_matrix(
        self,
        kb_version: str,
        *,
        model_name: str | None = None,
        chunk_ids: Sequence[str] | None = None,
    ) -> tuple[list[str], np.ndarray]:
        """读出向量矩阵。

        - 给了 ``chunk_ids``：按给定顺序返回，缺向量的跳过（由调用方决定怎么提示）；
        - 没给：按 ``chunk_id`` 升序，保证同一版本两次读出的行序一致。
        """
        where = "kb_version = ?"
        params: list[object] = [kb_version]
        if model_name is not None:
            where += " AND model_name = ?"
            params.append(model_name)

        if chunk_ids is None:
            rows = self._conn.execute(
                f"SELECT chunk_id, dimension, vector FROM chunk_embeddings "
                f"WHERE {where} ORDER BY chunk_id",
                params,
            ).fetchall()
        else:
            requested = _dedupe(chunk_ids)
            if not requested:
                return [], np.zeros((0, 0), dtype=np.float32)
            placeholders = ",".join("?" * len(requested))
            found = self._conn.execute(
                f"SELECT chunk_id, dimension, vector FROM chunk_embeddings "
                f"WHERE {where} AND chunk_id IN ({placeholders})",
                [*params, *requested],
            ).fetchall()
            by_id = {row["chunk_id"]: row for row in found}
            rows = [by_id[cid] for cid in requested if cid in by_id]

        if not rows:
            return [], np.zeros((0, 0), dtype=np.float32)

        dimension = int(rows[0]["dimension"])
        if any(int(row["dimension"]) != dimension for row in rows):
            raise ValueError(
                f"版本 {kb_version} 内向量维度不一致，数据已损坏"
                + (f"（模型 {model_name}）" if model_name else "")
            )

        ids = [row["chunk_id"] for row in rows]
        matrix = np.vstack(
            [
                np.frombuffer(row["vector"], dtype=np.float32, count=dimension)
                for row in rows
            ]
        ).astype(np.float32)
        return ids, matrix

    def count(self, kb_version: str, *, model_name: str | None = None) -> int:
        sql = "SELECT COUNT(*) AS n FROM chunk_embeddings WHERE kb_version = ?"
        params: list[object] = [kb_version]
        if model_name is not None:
            sql += " AND model_name = ?"
            params.append(model_name)
        return int(self._conn.execute(sql, params).fetchone()["n"])

    def delete_version(self, kb_version: str, *, model_name: str | None = None) -> int:
        sql = "DELETE FROM chunk_embeddings WHERE kb_version = ?"
        params: list[object] = [kb_version]
        if model_name is not None:
            sql += " AND model_name = ?"
            params.append(model_name)
        with self._conn:
            cursor = self._conn.execute(sql, params)
        return int(cursor.rowcount)

    # ---------- 内部 ----------

    def _dimension_of(self, kb_version: str, model_name: str) -> int | None:
        row = self._conn.execute(
            "SELECT dimension FROM chunk_embeddings "
            "WHERE kb_version = ? AND model_name = ? LIMIT 1",
            (kb_version, model_name),
        ).fetchone()
        return int(row["dimension"]) if row is not None else None


__all__ = ["VectorStore"]
