"""论文类别与自定义检索范围（2026-12-19）。

两张表，均按需在打开库时创建，存量库不需要手动迁移：

- ``categories``：类别定义。``label`` 是界面显示名（主键），``aliases`` 存同义词
  的 JSON 数组，``source`` 区分预置（``seed``）与用户新建（``user``），
  ``position`` 决定界面排序；
- ``paper_categories``：论文归属，``paper_id`` 为主键——**一篇论文只归一个类别**。
  用户新建类别时把选中的论文写进来（同一篇从旧类别移出）。

解析顺序是确定性的、由代码执行，不交给 LLM 判断：

1. 归一化后与既有类别的显示名或别名相同 → ``category``（直接用已有类别）；
2. 否则用词在最新版本论文的**标题或正文块**里匹配 → ``keyword``（临时检索范围）；
3. 都没有 → ``none``（不建空类别、不静默回退全库）。
"""

from __future__ import annotations

import json
import re
import sqlite3
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

_SCHEMA = """
CREATE TABLE IF NOT EXISTS categories (
    label      TEXT PRIMARY KEY,
    aliases    TEXT NOT NULL DEFAULT '[]',
    source     TEXT NOT NULL DEFAULT 'user',
    position   INTEGER NOT NULL DEFAULT 100,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS paper_categories (
    paper_id    TEXT PRIMARY KEY,
    category    TEXT NOT NULL,
    assigned_by TEXT NOT NULL DEFAULT 'user',
    assigned_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_paper_categories_category
    ON paper_categories(category);
"""

MAX_LABEL_CHARS = 20
"""类别显示名长度上限。够放「RAG 与长上下文」「自动驾驶」这类名字，又不至于变成一句话。"""

_SPACE_RE = re.compile(r"\s+")
_MATCH_STRIP_RE = re.compile(r"[\s\-_·/()（）]")
"""匹配时忽略的符号：空格、连字符、下划线、间隔号、斜杠、括号。

「AI 安全」与「AI安全」、``rag_longctx`` 与「rag longctx」必须视为同一个词，
否则别名命中会因排版差异失效。
"""


def _utc_now() -> str:
    return datetime.now(UTC).isoformat()


def _clean_text(text: str) -> str:
    """NFKC 归一（全角转半角）+ 压缩空白。空值返回空串。"""
    value = unicodedata.normalize("NFKC", str(text or ""))
    return _SPACE_RE.sub(" ", value).strip()


def _match_key(text: str) -> str:
    return _MATCH_STRIP_RE.sub("", _clean_text(text).casefold())


def _escape_like(text: str) -> str:
    """LIKE 模式里的 ``\\`` ``%`` ``_`` 转义，避免用户输入被当成通配符。"""
    return text.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


@dataclass(frozen=True)
class Category:
    label: str
    aliases: tuple[str, ...] = ()
    source: str = "seed"
    position: int = 100
    paper_count: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "aliases": list(self.aliases),
            "source": self.source,
            "paper_count": self.paper_count,
        }


@dataclass(frozen=True)
class MatchedPaper:
    paper_id: str
    title: str | None
    year: int | None
    matched_chunks: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "paper_id": self.paper_id,
            "title": self.title,
            "year": self.year,
            "matched_chunks": self.matched_chunks,
        }


@dataclass(frozen=True)
class Resolution:
    """一次自定义输入（或类别名）的解析结果。

    ``kind`` 只有三种：``category``（命中已有类别）、``keyword``（命中若干论文，
    可做临时范围或新建类别）、``none``（什么都没有命中）。
    """

    kind: str
    text: str
    category: str | None = None
    category_paper_count: int = 0
    matched: tuple[MatchedPaper, ...] = ()
    matched_count: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "text": self.text,
            "category": (
                {"label": self.category, "paper_count": self.category_paper_count}
                if self.category is not None
                else None
            ),
            "matched_papers": [item.to_dict() for item in self.matched],
            "matched_count": self.matched_count,
        }


class CategoryStore:
    """类别表与归属表的读写入口。与 KBStore 等共用同一个 SQLite 文件。"""

    def __init__(self, db_path: Path | str) -> None:
        # 与其它 Store 一致：FastAPI 的 sync 端点会跨线程复用连接
        self._conn = sqlite3.connect(str(db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.executescript(_SCHEMA)
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()

    # ---------- 内部小工具 ----------

    def _table_exists(self, name: str) -> bool:
        row = self._conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (name,)
        ).fetchone()
        return row is not None

    def _latest_version(self) -> str | None:
        if not self._table_exists("kb_versions"):
            return None
        row = self._conn.execute(
            "SELECT kb_version FROM kb_versions ORDER BY built_at DESC LIMIT 1"
        ).fetchone()
        return str(row["kb_version"]) if row else None

    # ---------- 类别读取 ----------

    def list_categories(self, *, include_empty: bool = False) -> list[Category]:
        """按 ``position``、创建时间排序。默认只返回至少有一篇论文的类别。"""
        rows = self._conn.execute(
            """
            SELECT c.label, c.aliases, c.source, c.position,
                   (SELECT COUNT(*) FROM paper_categories pc WHERE pc.category = c.label)
                       AS paper_count
            FROM categories c
            ORDER BY c.position, c.created_at, c.label
            """
        ).fetchall()
        items = [self._row_to_category(row) for row in rows]
        return items if include_empty else [c for c in items if c.paper_count > 0]

    def resolve_category(self, text: str) -> Category | None:
        """按显示名或别名找已有类别（归一化后忽略大小写、空格与常见分隔符）。"""
        key = _match_key(text)
        if not key:
            return None
        for category in self.list_categories(include_empty=True):
            keys = {_match_key(category.label), *(_match_key(a) for a in category.aliases)}
            if key in keys:
                return category
        return None

    def get_category(self, label: str) -> Category | None:
        """精确 label 优先，查不到再按别名解析。"""
        row = self._conn.execute(
            """
            SELECT c.label, c.aliases, c.source, c.position,
                   (SELECT COUNT(*) FROM paper_categories pc WHERE pc.category = c.label)
                       AS paper_count
            FROM categories c WHERE c.label = ?
            """,
            (label,),
        ).fetchone()
        if row is not None:
            return self._row_to_category(row)
        return self.resolve_category(label)

    def paper_ids_in(self, category_label: str) -> list[str]:
        rows = self._conn.execute(
            "SELECT paper_id FROM paper_categories WHERE category = ? ORDER BY paper_id",
            (category_label,),
        ).fetchall()
        return [str(row["paper_id"]) for row in rows]

    # ---------- 自定义词解析 ----------

    def resolve(
        self, text: str, *, kb_version: str | None = None, limit: int = 20
    ) -> Resolution:
        """把用户输入的词解析成：已有类别 / 匹配到的论文 / 无命中。"""
        clean = _clean_text(text)
        if not clean:
            raise ValueError("自定义类别不能为空")

        category = self.resolve_category(clean)
        if category is not None:
            return Resolution(
                kind="category",
                text=clean,
                category=category.label,
                category_paper_count=category.paper_count,
            )

        matched = self.find_papers(clean, kb_version=kb_version)
        if matched:
            return Resolution(
                kind="keyword",
                text=clean,
                matched=tuple(matched[:limit]),
                matched_count=len(matched),
            )
        return Resolution(kind="none", text=clean)

    def find_papers(
        self, keyword: str, *, kb_version: str | None = None
    ) -> list[MatchedPaper]:
        """在最新版本的**标题或正文块**里做子串匹配，返回命中的论文。

        只用于临时检索范围和新建类别的候选提示，不是检索打分：排序按命中块数
        降序、同数按 ``paper_id`` 升序，结果确定。
        """
        clean = _clean_text(keyword)
        if not clean or not self._table_exists("chunks"):
            return []
        version = kb_version or self._latest_version()
        if version is None:
            return []

        present = {
            str(row["paper_id"])
            for row in self._conn.execute(
                "SELECT DISTINCT paper_id FROM chunks WHERE kb_version = ?", (version,)
            )
        }
        if not present:
            return []

        pattern = f"%{_escape_like(clean)}%"
        counts: dict[str, int] = {}
        for row in self._conn.execute(
            r"SELECT paper_id, COUNT(*) AS n FROM chunks "
            r"WHERE kb_version = ? AND text LIKE ? ESCAPE '\' GROUP BY paper_id",
            (version, pattern),
        ):
            paper_id = str(row["paper_id"])
            if paper_id in present:
                counts[paper_id] = int(row["n"])

        if self._table_exists("paper_identities"):
            for row in self._conn.execute(
                r"SELECT paper_id FROM paper_identities "
                r"WHERE title LIKE ? ESCAPE '\'",
                (pattern,),
            ):
                paper_id = str(row["paper_id"])
                if paper_id in present:
                    counts.setdefault(paper_id, 0)

        if not counts:
            return []

        meta = self._load_titles(list(counts))
        ordered = sorted(counts.items(), key=lambda item: (-item[1], item[0]))
        return [
            MatchedPaper(
                paper_id=paper_id,
                title=meta.get(paper_id, (None, None))[0],
                year=meta.get(paper_id, (None, None))[1],
                matched_chunks=count,
            )
            for paper_id, count in ordered
        ]

    # ---------- 写入 ----------

    def register_seed(
        self, label: str, aliases: Sequence[str] = (), *, position: int = 100
    ) -> None:
        """登记预置类别（幂等；不改动已有归属）。仅供数据初始化脚本调用。"""
        clean = self._clean_label(label)
        cleaned_aliases = self._clean_aliases(aliases)
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO categories (label, aliases, source, position, created_at)
                VALUES (?, ?, 'seed', ?, ?)
                ON CONFLICT(label) DO UPDATE SET
                    aliases = excluded.aliases,
                    source = 'seed',
                    position = excluded.position
                """,
                (clean, json.dumps(cleaned_aliases, ensure_ascii=False), position, _utc_now()),
            )

    def assign_papers(
        self, paper_ids: Sequence[str], category: str, *, assigned_by: str = "seed"
    ) -> int:
        """把论文归入指定类别。一篇论文只归一类：已有归属的会被移到新类别。"""
        label = self._require_category_label(category)
        ids = self._validate_paper_ids(paper_ids)
        now = _utc_now()
        with self._conn:
            for paper_id in ids:
                self._conn.execute(
                    """
                    INSERT INTO paper_categories (paper_id, category, assigned_by, assigned_at)
                    VALUES (?, ?, ?, ?)
                    ON CONFLICT(paper_id) DO UPDATE SET
                        category = excluded.category,
                        assigned_by = excluded.assigned_by,
                        assigned_at = excluded.assigned_at
                    """,
                    (paper_id, label, assigned_by, now),
                )
        return len(ids)

    def create_category(
        self,
        label: str,
        paper_ids: Sequence[str],
        *,
        aliases: Sequence[str] = (),
        assigned_by: str = "user",
    ) -> Category:
        """用户新建类别：必须绑定至少 1 篇论文，并按归一化规则查重。"""
        clean = self._clean_label(label)
        key = _match_key(clean)
        for existing in self.list_categories(include_empty=True):
            existing_keys = {
                _match_key(existing.label),
                *(_match_key(alias) for alias in existing.aliases),
            }
            if key in existing_keys:
                raise ValueError(
                    f"已有同名或同义类别「{existing.label}」，请直接选择它；"
                    "不要再建一个意思相同的类别"
                )

        cleaned_aliases = self._clean_aliases(aliases, exclude_label=clean)
        for alias in cleaned_aliases:
            for existing in self.list_categories(include_empty=True):
                existing_keys = {
                    _match_key(existing.label),
                    *(_match_key(item) for item in existing.aliases),
                }
                if _match_key(alias) in existing_keys:
                    raise ValueError(
                        f"别名「{alias}」已被类别「{existing.label}」占用，换一个别名"
                    )

        ids = self._validate_paper_ids(paper_ids)
        if not ids:
            raise ValueError("新类别至少要归入 1 篇论文；空类别不创建")

        row = self._conn.execute(
            "SELECT COALESCE(MAX(position), 0) AS top FROM categories"
        ).fetchone()
        position = int(row["top"]) + 1
        now = _utc_now()
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO categories (label, aliases, source, position, created_at)
                VALUES (?, ?, 'user', ?, ?)
                """,
                (clean, json.dumps(cleaned_aliases, ensure_ascii=False), position, now),
            )
            for paper_id in ids:
                self._conn.execute(
                    """
                    INSERT INTO paper_categories (paper_id, category, assigned_by, assigned_at)
                    VALUES (?, ?, ?, ?)
                    ON CONFLICT(paper_id) DO UPDATE SET
                        category = excluded.category,
                        assigned_by = excluded.assigned_by,
                        assigned_at = excluded.assigned_at
                    """,
                    (paper_id, clean, assigned_by, now),
                )
        created = self.get_category(clean)
        assert created is not None
        return created

    # ---------- 内部 ----------

    @staticmethod
    def _clean_label(label: str) -> str:
        clean = _clean_text(label)
        if not clean:
            raise ValueError("类别名不能为空")
        if len(clean) > MAX_LABEL_CHARS:
            raise ValueError(f"类别名最多 {MAX_LABEL_CHARS} 个字，收到 {len(clean)} 个")
        return clean

    @staticmethod
    def _clean_aliases(aliases: Sequence[str], *, exclude_label: str | None = None) -> list[str]:
        seen: set[str] = set()
        if exclude_label is not None:
            seen.add(_match_key(exclude_label))
        cleaned: list[str] = []
        for raw in aliases:
            item = _clean_text(raw)
            key = _match_key(item)
            if not item or key in seen:
                continue
            seen.add(key)
            cleaned.append(item)
        return cleaned

    def _require_category_label(self, category: str) -> str:
        category_item = self.get_category(category)
        if category_item is None:
            known = "、".join(c.label for c in self.list_categories(include_empty=True))
            raise ValueError(f"没有名为「{category}」的类别。现有类别：{known or '（无）'}")
        return category_item.label

    def _validate_paper_ids(self, paper_ids: Sequence[str]) -> list[str]:
        ids = list(dict.fromkeys(str(pid).strip() for pid in paper_ids if str(pid).strip()))
        if not ids:
            return []
        if not self._table_exists("papers"):
            raise ValueError("知识库里还没有任何论文，不能建立论文归属")
        placeholders = ",".join("?" * len(ids))
        known = {
            str(row["paper_id"])
            for row in self._conn.execute(
                f"SELECT paper_id FROM papers WHERE paper_id IN ({placeholders})", ids
            )
        }
        missing = [paper_id for paper_id in ids if paper_id not in known]
        if missing:
            raise ValueError(f"这些论文不在知识库里：{'、'.join(missing[:5])}")
        return ids

    def _load_titles(self, paper_ids: Sequence[str]) -> dict[str, tuple[str | None, int | None]]:
        if not paper_ids or not self._table_exists("paper_identities"):
            return {}
        placeholders = ",".join("?" * len(paper_ids))
        rows = self._conn.execute(
            f"SELECT paper_id, title, year FROM paper_identities "
            f"WHERE paper_id IN ({placeholders})",
            list(paper_ids),
        ).fetchall()
        return {
            str(row["paper_id"]): (row["title"], row["year"]) for row in rows
        }

    @staticmethod
    def _row_to_category(row: sqlite3.Row) -> Category:
        try:
            aliases = tuple(json.loads(row["aliases"] or "[]"))
        except (TypeError, json.JSONDecodeError):
            aliases = ()
        return Category(
            label=str(row["label"]),
            aliases=aliases,
            source=str(row["source"]),
            position=int(row["position"]),
            paper_count=int(row["paper_count"]),
        )


__all__ = [
    "MAX_LABEL_CHARS",
    "Category",
    "CategoryStore",
    "MatchedPaper",
    "Resolution",
]
