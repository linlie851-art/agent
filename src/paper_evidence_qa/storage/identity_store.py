"""身份索引表（M4-4）。

作用是给跨轮次复用 ``paper_id`` / ``version_group_id`` 提供记忆：纯函数每次只看得见
本轮输入，同一个强键源挂掉就会派生出另一个 ID，同一篇论文在库里变成两条。

**为什么不改 M5 的 ``papers`` 表。** 那张表记的是"入库了什么"（来源文件哈希、页数、
块数、kb_version），身份索引记的是"这篇是谁"（DOI、arXiv ID、族）。两件事的生命周期
也不同：论文可以入库多次、可以换源重下，身份却不变。合并成一张表会让 M5 的 schema
背上 M4 的历史包袱，还要给存量库写迁移。

所以这里单开两张表，``CREATE TABLE IF NOT EXISTS`` 即可，存量库打开就能用：

- ``paper_identities``：``paper_id`` → 强键（归一化后存储）、族标识；
- ``version_groups``：族级信息（权威版本、成员数、首次建族时间）。

写的语义是"累积"而不是"覆盖"：用 ``COALESCE`` 保留旧的非空值。这一轮没有 DOI
不代表上一轮拿到的 DOI 失效——把它清掉，下一轮就再也匹配不上了。
"""

from __future__ import annotations

import sqlite3
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from paper_evidence_qa.dedup.identity import KnownIdentity
from paper_evidence_qa.dedup.versions import VersionGroup
from paper_evidence_qa.schemas import PaperRecord
from paper_evidence_qa.sources.normalize import normalize_arxiv_id, normalize_doi

_SCHEMA = """
CREATE TABLE IF NOT EXISTS paper_identities (
    paper_id         TEXT PRIMARY KEY,
    doi              TEXT,
    arxiv_id         TEXT,
    version_group_id TEXT,
    title            TEXT,
    year             INTEGER,
    updated_at       TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_paper_identities_doi
    ON paper_identities(doi) WHERE doi IS NOT NULL;

CREATE INDEX IF NOT EXISTS idx_paper_identities_arxiv
    ON paper_identities(arxiv_id) WHERE arxiv_id IS NOT NULL;

CREATE INDEX IF NOT EXISTS idx_paper_identities_group
    ON paper_identities(version_group_id) WHERE version_group_id IS NOT NULL;

CREATE TABLE IF NOT EXISTS version_groups (
    group_id           TEXT PRIMARY KEY,
    canonical_paper_id TEXT,
    member_count       INTEGER NOT NULL,
    created_at         TEXT NOT NULL,
    updated_at         TEXT NOT NULL
);
"""


def _utc_now() -> str:
    return datetime.now(UTC).isoformat()


class IdentityStore:
    """身份索引存储入口。与 ``KBStore`` 可共用同一个 SQLite 文件。"""

    def __init__(self, db_path: Path | str) -> None:
        self._conn = sqlite3.connect(str(db_path))
        self._conn.row_factory = sqlite3.Row
        self._conn.executescript(_SCHEMA)
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()

    # ---------- 写入 ----------

    def save_identities(
        self,
        papers: Sequence[PaperRecord],
        *,
        paper_id_map: Mapping[str, str] | None = None,
        group_ids: Mapping[str, str] | None = None,
    ) -> None:
        """写入身份记录。

        ``paper_id_map``：本轮派生 ID → 最终 ID（``resolve_identities`` 的产物）。
        ``group_ids``：最终 ID → 族标识。
        """
        id_map = paper_id_map or {}
        group_map = group_ids or {}
        now = _utc_now()

        with self._conn:
            for paper in papers:
                final_id = id_map.get(paper.paper_id, paper.paper_id)
                group_id = group_map.get(final_id) or group_map.get(paper.paper_id)
                self._conn.execute(
                    """
                    INSERT INTO paper_identities
                        (paper_id, doi, arxiv_id, version_group_id, title, year, updated_at)
                    VALUES (?,?,?,?,?,?,?)
                    ON CONFLICT(paper_id) DO UPDATE SET
                        doi              = COALESCE(excluded.doi, doi),
                        arxiv_id         = COALESCE(excluded.arxiv_id, arxiv_id),
                        version_group_id = COALESCE(excluded.version_group_id, version_group_id),
                        title            = COALESCE(excluded.title, title),
                        year             = COALESCE(excluded.year, year),
                        updated_at       = excluded.updated_at
                    """,
                    (
                        final_id,
                        normalize_doi(paper.doi),
                        normalize_arxiv_id(paper.arxiv_id),
                        group_id,
                        paper.title,
                        paper.year,
                        now,
                    ),
                )

    def save_version_groups(
        self,
        groups: Sequence[VersionGroup],
        *,
        resolved_ids: Mapping[str, str] | None = None,
    ) -> None:
        """写入版本族。``resolved_ids``：本轮族 ID → 复用后的最终族 ID。"""
        id_map = resolved_ids or {}
        now = _utc_now()

        with self._conn:
            for group in groups:
                group_id = id_map.get(group.group_id, group.group_id)
                canonical = group.canonical
                self._conn.execute(
                    """
                    INSERT INTO version_groups
                        (group_id, canonical_paper_id, member_count, created_at, updated_at)
                    VALUES (?,?,?,?,?)
                    ON CONFLICT(group_id) DO UPDATE SET
                        canonical_paper_id = excluded.canonical_paper_id,
                        member_count       = excluded.member_count,
                        updated_at         = excluded.updated_at
                    """,
                    (
                        group_id,
                        canonical.paper_id if canonical else None,
                        len(group.members),
                        now,
                        now,
                    ),
                )

    # ---------- 读取 ----------

    def load_known(self) -> list[KnownIdentity]:
        """读出全部已知身份，供 ``resolve_identities`` 使用。按 ``paper_id`` 排序保证确定性。"""
        rows = self._conn.execute(
            "SELECT paper_id, doi, arxiv_id, version_group_id "
            "FROM paper_identities ORDER BY paper_id"
        ).fetchall()
        return [
            KnownIdentity(
                paper_id=row["paper_id"],
                doi=row["doi"],
                arxiv_id=row["arxiv_id"],
                version_group_id=row["version_group_id"],
            )
            for row in rows
        ]

    def find_paper_id(
        self, *, doi: str | None = None, arxiv_id: str | None = None
    ) -> str | None:
        """按强键反查已有 ``paper_id``。两个键都给时 DOI 优先。

        优先级与 ``resolve_identities`` 保持一致：DOI 由出版方唯一分配，比 arXiv ID 权威。
        """
        normalized_doi = normalize_doi(doi)
        if normalized_doi:
            row = self._conn.execute(
                "SELECT paper_id FROM paper_identities WHERE doi = ?", (normalized_doi,)
            ).fetchone()
            if row is not None:
                return str(row["paper_id"])

        normalized_arxiv = normalize_arxiv_id(arxiv_id)
        if normalized_arxiv:
            row = self._conn.execute(
                "SELECT paper_id FROM paper_identities WHERE arxiv_id = ?",
                (normalized_arxiv,),
            ).fetchone()
            if row is not None:
                return str(row["paper_id"])
        return None

    def list_version_groups(self) -> list[dict[str, Any]]:
        """列出全部版本族，按 ``group_id`` 排序。"""
        rows = self._conn.execute(
            "SELECT group_id, canonical_paper_id, member_count, created_at, updated_at "
            "FROM version_groups ORDER BY group_id"
        ).fetchall()
        return [dict(row) for row in rows]


__all__ = ["IdentityStore"]
