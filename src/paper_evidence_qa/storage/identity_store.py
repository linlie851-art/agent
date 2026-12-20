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

import json
import sqlite3
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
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
    authors          TEXT,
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

CREATE TABLE IF NOT EXISTS paper_files (
    paper_id   TEXT PRIMARY KEY,
    sha256     TEXT NOT NULL,
    local_path TEXT NOT NULL,
    saved_at   TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_paper_files_sha
    ON paper_files(sha256);
"""


def _utc_now() -> str:
    return datetime.now(UTC).isoformat()


_MAX_IN_PARAMS = 500
"""``IN (?,?,…)`` 单批参数上限。SQLite 默认编译上限是 999，留一半余量。"""


@dataclass(frozen=True)
class PaperMetadata:
    """一篇论文的可读元数据，给检索层与 M8 引用用。

    刻意不复用 ``PaperRecord``：那是 M2 的在线检索契约，带 ``sources``、
    ``oa_status``、``external_ids`` 等一堆入库后毫无意义的字段，而且 ``title``
    是必填。库里的实际情况相反——标题可能压根抽不到，所以这里所有字段都可空。
    """

    paper_id: str
    title: str | None = None
    authors: tuple[str, ...] = ()
    year: int | None = None
    doi: str | None = None
    arxiv_id: str | None = None

    def cite_short(self) -> str:
        """引用用的简短标识：``Pipitone 等 (2024)`` / ``(2024)`` / ``paper_id``。

        退化顺序是刻意的：没有作者就只留年份，连年份都没有就退回 ``paper_id``——
        宁可露出一串哈希，也不能让引用看起来像完整的却缺了关键项。
        """
        parts: list[str] = []
        if self.authors:
            first = self.authors[0]
            parts.append(f"{first} 等" if len(self.authors) > 1 else first)
        if self.year is not None:
            parts.append(f"({self.year})")
        return " ".join(parts) if parts else self.paper_id


def _decode_authors(raw: Any) -> tuple[str, ...]:
    """``authors`` 列存 JSON 数组；空值、坏数据一律退化成空元组。

    不抛异常的判断：这一列是展示用的元数据，一条脏数据不该让整个检索流程崩掉。
    """
    if not raw:
        return ()
    try:
        parsed = json.loads(raw)
    except (TypeError, ValueError):
        return ()
    if not isinstance(parsed, list):
        return ()
    return tuple(str(item) for item in parsed if item)



class IdentityStore:
    """身份索引存储入口。与 ``KBStore`` 可共用同一个 SQLite 文件。"""

    def __init__(self, db_path: Path | str) -> None:
        # 跨线程复用：FastAPI 线程池会让同一会话的上下文落在不同线程上，
        # 默认 check_same_thread=True 会抛 ProgrammingError（sqlite3.threadsafety==3 可安全共享）。
        self._conn = sqlite3.connect(str(db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.executescript(_SCHEMA)
        self._ensure_schema()
        self._conn.commit()

    def _ensure_schema(self) -> None:
        """把存量库补齐到当前 schema。

        ``CREATE TABLE IF NOT EXISTS`` 对已存在的表是空操作，加列只能显式做。
        所以每个新增列都要在这里登记一次，否则用户的旧库打开就报 "no such column"。
        """
        columns = {
            row[1] for row in self._conn.execute("PRAGMA table_info(paper_identities)")
        }
        if "authors" not in columns:
            self._conn.execute("ALTER TABLE paper_identities ADD COLUMN authors TEXT")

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
                self._upsert(
                    final_id,
                    doi=paper.doi,
                    arxiv_id=paper.arxiv_id,
                    version_group_id=group_id,
                    title=paper.title,
                    year=paper.year,
                    authors=paper.authors,
                    now=now,
                )

    def save_metadata(
        self,
        paper_id: str,
        *,
        title: str | None = None,
        authors: Sequence[str] = (),
        year: int | None = None,
        doi: str | None = None,
        arxiv_id: str | None = None,
        version_group_id: str | None = None,
    ) -> None:
        """按字段写一条身份记录，不需要构造完整 ``PaperRecord``。

        入库场景拿不到 ``PaperRecord``：M5 只知道文件路径和分块结果，
        元数据要么从上游 API 带（B-3），要么从 PDF 里刮（降级路径）。
        两种情况都是零散字段，硬凑 ``PaperRecord`` 还得填 ``sources``、
        ``first_seen_at`` 这些与身份无关的必填项。

        语义与 ``save_identities`` 一致：只覆盖非空值，缺的保持原样。
        """
        with self._conn:
            self._upsert(
                paper_id,
                doi=doi,
                arxiv_id=arxiv_id,
                version_group_id=version_group_id,
                title=title,
                year=year,
                authors=authors,
                now=_utc_now(),
            )

    def _upsert(
        self,
        paper_id: str,
        *,
        doi: str | None,
        arxiv_id: str | None,
        version_group_id: str | None,
        title: str | None,
        year: int | None,
        authors: Sequence[str],
        now: str,
    ) -> None:
        """两条写入路径共用的 SQL。

        共用的理由：``COALESCE`` 的语义很容易写歪（比如把空作者存成 ``"[]"``，
        它就不再是 NULL，会把上一轮的作者覆盖成空）。只留一处实现，
        改一次就同时生效，不会出现某条路径悄悄丢作者。
        """
        authors_payload = (
            json.dumps(list(authors), ensure_ascii=False) if authors else None
        )
        self._conn.execute(
            """
            INSERT INTO paper_identities
                (paper_id, doi, arxiv_id, version_group_id, title, year,
                 authors, updated_at)
            VALUES (?,?,?,?,?,?,?,?)
            ON CONFLICT(paper_id) DO UPDATE SET
                doi              = COALESCE(excluded.doi, doi),
                arxiv_id         = COALESCE(excluded.arxiv_id, arxiv_id),
                version_group_id = COALESCE(excluded.version_group_id, version_group_id),
                title            = COALESCE(excluded.title, title),
                year             = COALESCE(excluded.year, year),
                authors          = COALESCE(excluded.authors, authors),
                updated_at       = excluded.updated_at
            """,
            (
                paper_id,
                normalize_doi(doi),
                normalize_arxiv_id(arxiv_id),
                version_group_id,
                title,
                year,
                authors_payload,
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

    def save_file(self, paper_id: str, *, sha256: str, local_path: str | Path) -> None:
        """登记"这份 PDF 属于哪篇论文"。

        没有这层记录时，入库只能按文件哈希另算 ``paper_id``，而 ``paper_id`` 由
        DOI/arXiv/标题派生——同一篇论文于是有两个 ID：身份表里一个、``papers``
        表里另一个。"这篇在不在库里"随即答错，去重也跟着失效。

        内容寻址下同一篇重下会得到同一个文件名，所以按 ``paper_id`` 覆盖即可，
        不必攒历史（要看历史去 ``download_records``）。
        """
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO paper_files (paper_id, sha256, local_path, saved_at)
                VALUES (?,?,?,?)
                ON CONFLICT(paper_id) DO UPDATE SET
                    sha256     = excluded.sha256,
                    local_path = excluded.local_path,
                    saved_at   = excluded.saved_at
                """,
                (paper_id, sha256, str(local_path), _utc_now()),
            )

    def load_files(self) -> dict[str, str]:
        """返回 ``sha256 -> paper_id``。

        以哈希为键而不是路径：路径会随 ``--save-dir`` 变，哈希只随内容变，
        而"这份内容是哪篇论文"正是要问的问题。
        """
        return {
            row["sha256"]: row["paper_id"]
            for row in self._conn.execute("SELECT sha256, paper_id FROM paper_files")
        }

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

    def load_metadata(self, paper_ids: Sequence[str]) -> dict[str, PaperMetadata]:
        """按 ``paper_id`` 批量取可读元数据，返回 ``paper_id → PaperMetadata``。

        存在的 ID 才出现在结果里——调用方据此区分「库里没这条身份记录」与
        「有记录但标题为空」，后者在补录时还需要重试。

        分批查询是因为 SQLite 的变量上限（默认 999）；一次召回几十个块不触发，
        但评估批跑（几百个 query × top-k）会累到同一个调用上。
        """
        ids = [pid for pid in dict.fromkeys(paper_ids) if pid]
        if not ids:
            return {}

        result: dict[str, PaperMetadata] = {}
        for start in range(0, len(ids), _MAX_IN_PARAMS):
            batch = ids[start : start + _MAX_IN_PARAMS]
            placeholders = ",".join("?" * len(batch))
            rows = self._conn.execute(
                "SELECT paper_id, title, authors, year, doi, arxiv_id "
                f"FROM paper_identities WHERE paper_id IN ({placeholders})",
                batch,
            )
            for row in rows:
                result[row["paper_id"]] = PaperMetadata(
                    paper_id=row["paper_id"],
                    title=row["title"],
                    authors=_decode_authors(row["authors"]),
                    year=row["year"],
                    doi=row["doi"],
                    arxiv_id=row["arxiv_id"],
                )
        return result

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


__all__ = ["IdentityStore", "PaperMetadata"]
