"""从 PDF 提取论文元数据（降级路径）。

**这不是主路径。** 主路径是 B-3：从 arXiv / OpenAlex 拿候选时，标题、作者、年份
本来就是结构化字段，直接带进库即可，准确率接近 100%。

但已经躺在 ``data/files/`` 里的 PDF 没有来源记录——文件名是 sha256，原始标题无处可查。
这些历史文件只能从 PDF 自身反推，而实测（本机 4 篇 EMNLP/arXiv 论文）说明这条路很脆：

| 来源 | 命中率 | 问题 |
| --- | --- | --- |
| ``/Title`` | 1/4 | pdfTeX 生成的多为空串 |
| ``/Author`` | 1/4 | 同上 |
| ``/CreationDate`` | 4/4 | 可靠，但只给年份 |
| 首页首行 | 2/4 | 另 2 篇首行是 EMNLP 会议页眉 |

所以这里的每一条规则都遵循同一个原则：**宁可留空，不可填错**。
引用里写错标题比空着更糟——读者会顺着错误标题去找一篇不存在的论文。
拿不准就返回 ``None``，让调用方走「未知标题」的降级展示。
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

MIN_TITLE_LENGTH = 8
"""短于此长度的字符串不可能是论文标题，多半是 "abc"、"v1" 这类碎片。"""

MAX_TITLE_LENGTH = 300
"""长于此长度多半是把整段摘要当成了标题。"""

_MAX_HEADING_LINES = 12
"""只看首页前 12 行。真标题一定在摘要之前，往后找只会捞到正文。"""

_PLACEHOLDER_TITLES = frozenset(
    {
        "untitled",
        "unknown",
        "no title",
        "microsoft word",
        "document",
        "powerpoint presentation",
        "title",
    }
)

_HEADER_PATTERNS = (
    re.compile(r"^proceedings of\b", re.IGNORECASE),
    re.compile(r"^arxiv:\s*\d", re.IGNORECASE),
    re.compile(r"\bconference on\b", re.IGNORECASE),
    re.compile(r"\bworkshop on\b", re.IGNORECASE),
    re.compile(r"^(preprint|under review|accepted at|published as)\b", re.IGNORECASE),
    re.compile(r"^(page|pp\.?)\s*\d", re.IGNORECASE),
    re.compile(r"^[\d\s.\-–—]+$"),
    # 版权行：实测 EMNLP 论文第 2 行是
    # "December 6-10, 2023 ©2023 Association for Computational Linguistics"，
    # 长度和形态都像标题，靠这几个特征才能拦下来。
    re.compile(r"©|\(c\)\s*\d{4}", re.IGNORECASE),
    re.compile(r"association for computational linguistics", re.IGNORECASE),
    re.compile(r"\ball rights reserved\b", re.IGNORECASE),
    re.compile(
        r"^(january|february|march|april|may|june|july|august|september|"
        r"october|november|december)\s+\d",
        re.IGNORECASE,
    ),
)
"""页眉/页脚特征。命中即跳过该行，继续看下一行。

注意 ``conference on`` 不加行首锚定：实测页眉是
"Proceedings of the 2023 Conference on EMNLP, pages 1-15"，
而真标题偶尔也会含 "Conference on"（如 "A Study of Conference on X"），
但那种标题极罕见，误杀代价低于把页眉当标题。
"""

_DOI_PATTERN = re.compile(r"\b(10\.\d{4,9}/[-._;()/:A-Za-z0-9]+)")
_ARXIV_PATTERN = re.compile(r"arXiv:\s*(\d{4}\.\d{4,5})(?:v\d+)?", re.IGNORECASE)
_DATE_YEAR_PATTERN = re.compile(r"^D:(\d{4})")
_YEAR_PATTERN = re.compile(r"\b(19|20)\d{2}\b")

_AUTHOR_SPLIT_PATTERN = re.compile(r"\s*(?:,|;|\band\b|&)\s*", re.IGNORECASE)


@dataclass(frozen=True)
class ExtractedMetadata:
    """从 PDF 里能刮到的全部信息。全部可空——刮不到就是 ``None``，不是空串。"""

    title: str | None = None
    authors: tuple[str, ...] = ()
    year: int | None = None
    doi: str | None = None
    arxiv_id: str | None = None

    def is_empty(self) -> bool:
        """一个字段都没刮到。调用方据此决定是否还要写库。"""
        return not (self.title or self.authors or self.year or self.doi or self.arxiv_id)


def _clean(text: str) -> str:
    """折叠空白：PDF 抽出来的标题常带换行与多余空格。"""
    return " ".join(text.split())


def _looks_like_title(candidate: str) -> bool:
    if not (MIN_TITLE_LENGTH <= len(candidate) <= MAX_TITLE_LENGTH):
        return False
    lowered = candidate.lower()
    if lowered in _PLACEHOLDER_TITLES:
        return False
    if any(lowered.startswith(bad) for bad in _PLACEHOLDER_TITLES if " " in bad):
        return False
    return not any(pattern.search(candidate) for pattern in _HEADER_PATTERNS)


def _title_from_heading(first_page: str) -> str | None:
    """在首页前若干行里找第一条不像页眉、不像页码的行。"""
    for raw_line in first_page.splitlines()[:_MAX_HEADING_LINES]:
        line = _clean(raw_line)
        if _looks_like_title(line):
            return line
    return None


def _doc_value(doc_info: Mapping[str, Any], key: str) -> str:
    """``/Title`` 与 ``Title`` 两种写法都要认——pypdf 前后版本行为不一致。"""
    for candidate in (key, f"/{key}", key.lstrip("/")):
        value = doc_info.get(candidate)
        if value is not None:
            text = _clean(str(value))
            if text:
                return text
    return ""


def split_authors(raw: str) -> tuple[str, ...]:
    """按逗号、分号、``and``、``&`` 拆作者名。

    只在 ``/Author`` 有可靠值时调用；不从正文猜作者——首页作者行的版式
    千差万别（上标数字、邮箱、机构名混排），猜错的概率远高于猜对。
    """
    if not raw.strip():
        return ()
    parts = (_clean(part) for part in _AUTHOR_SPLIT_PATTERN.split(raw))
    return tuple(part for part in parts if part)


def _year_from_date(raw: str) -> int | None:
    match = _DATE_YEAR_PATTERN.match(raw.strip())
    if not match:
        # 有些 PDF 只写 "2024" 或 "2024-08-21"
        fallback = _YEAR_PATTERN.search(raw)
        if not fallback:
            return None
        year = int(fallback.group(0))
    else:
        year = int(match.group(1))
    return year if 1800 <= year <= 2200 else None


def parse_metadata(first_page: str, doc_info: Mapping[str, Any]) -> ExtractedMetadata:
    """把首页文本与 PDF 内嵌元数据合成一份 ``ExtractedMetadata``。

    纯函数：不碰文件系统，测试直接用字符串构造输入。
    """
    raw_title = _doc_value(doc_info, "Title")
    title = raw_title if _looks_like_title(raw_title) else None
    if title is None:
        title = _title_from_heading(first_page or "")

    authors = split_authors(_doc_value(doc_info, "Author"))

    year = None
    for key in ("CreationDate", "ModDate"):
        raw_date = _doc_value(doc_info, key)
        if raw_date:
            year = _year_from_date(raw_date)
            if year is not None:
                break

    text = first_page or ""
    doi_match = _DOI_PATTERN.search(text)
    arxiv_match = _ARXIV_PATTERN.search(text)

    return ExtractedMetadata(
        title=title,
        authors=authors,
        year=year,
        doi=doi_match.group(1).rstrip(".,;)") if doi_match else None,
        arxiv_id=arxiv_match.group(1) if arxiv_match else None,
    )


def extract_metadata(path: str | Path, *, max_pages: int = 1) -> ExtractedMetadata:
    """读 PDF 并提取元数据。读取失败返回空结果，不抛异常。

    不抛异常是刻意的：调用方是入库流程，元数据缺失不该阻断入库——
    M5 的正文解析才是主流程，元数据只是锦上添花。
    """
    try:
        from pypdf import PdfReader
    except ImportError:  # pragma: no cover - 环境问题
        return ExtractedMetadata()

    try:
        reader = PdfReader(str(path))
        info = reader.metadata or {}
        first_page = ""
        if reader.pages:
            first_page = reader.pages[0].extract_text() or ""
    except Exception:  # noqa: BLE001 — 损坏的 PDF 不能让整批入库失败
        return ExtractedMetadata()

    return parse_metadata(first_page, dict(info))


__all__ = [
    "ExtractedMetadata",
    "extract_metadata",
    "parse_metadata",
    "split_authors",
]
