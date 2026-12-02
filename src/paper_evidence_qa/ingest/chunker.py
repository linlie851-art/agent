"""固定长度分块器（M5，策略名 ``fixed-v2``）。

纯函数、无 I/O、无模型参与——只负责"把带页码的文本切成 ChunkDraft"。
这是全模块最该被穷举测试的一层：它错了，页码引用会一路错到最终回答。

切分规则（确定性，可复现）：
1. 基准文本是 ``ParsedDocument.full_text``（各页以 ``\\n\\n`` 连接）。
2. 优先在段落边界（``\\n\\n``）切，其次换行符、空格；都找不到则硬切。
   自然边界必须落在 ``chunk_size // 2`` 之后，否则视为噪声（页边界常常只比
   起点晚几十个字符），退回硬切——这样除末块外每块长度恒 ≥ ``chunk_size // 2``。
3. 相邻 chunk 重叠 ``chunk_overlap`` 个字符；``overlap=0`` 时首尾相接。
4. 空白 chunk 直接丢弃；推进不了就强制前进 1 字符，保证终止。
"""

from __future__ import annotations

from dataclasses import dataclass

from paper_evidence_qa.ingest.errors import IngestError
from paper_evidence_qa.ingest.models import IngestOptions, ParsedDocument
from paper_evidence_qa.schemas.common import ErrorCode


@dataclass(frozen=True)
class ChunkDraft:
    """分块中间产物：文本 + 全文偏移 + 页码区间。由服务层组装成 ``Chunk``。"""

    text: str
    char_start: int
    char_end: int
    page_from: int
    page_to: int


def chunk_document(doc: ParsedDocument, options: IngestOptions) -> list[ChunkDraft]:
    """按 ``fixed-v2`` 策略切分解析结果。空文档抛 ``PARSE_FAILED``。"""
    full = doc.full_text
    if not full.strip():
        raise IngestError(
            ErrorCode.PARSE_FAILED,
            "解析结果无可提取文本（可能为扫描件或空文档）",
            {"page_count": len(doc.pages)},
        )

    page_spans = _page_spans(doc)
    size = options.chunk_size
    overlap = options.chunk_overlap
    total = len(full)

    drafts: list[ChunkDraft] = []
    start = 0
    while start < total:
        # 尾部已完全落在上一块的 overlap 区内时，不再单独成块（避免碎片）
        if drafts and total - start <= overlap:
            break
        end = min(start + size, total)
        if end < total:
            end = _find_cut(full, start, size, overlap)
        text = full[start:end]
        if text.strip():
            page_from = _page_of(page_spans, start)
            page_to = _page_of(page_spans, end - 1)
            drafts.append(
                ChunkDraft(
                    text=text,
                    char_start=start,
                    char_end=end,
                    page_from=page_from,
                    page_to=page_to,
                )
            )
        if end >= total:
            break
        nxt = end - overlap
        start = nxt if nxt > start else start + 1
    return drafts


def _page_spans(doc: ParsedDocument) -> list[tuple[int, int, int, str]]:
    """返回 ``[(page_no, start, end, section_path)]``。页间分隔符 ``\\n\\n`` 不属于任何页。"""
    spans: list[tuple[int, int, int, str]] = []
    cursor = 0
    for page in doc.pages:
        spans.append((page.page_no, cursor, cursor + len(page.text), "\n".join(page.section_path)))
        cursor += len(page.text) + 2
    return spans


def _page_of(spans: list[tuple[int, int, int, str]], offset: int) -> int:
    for page_no, span_start, span_end, _ in spans:
        if span_start <= offset < span_end:
            return page_no
    return spans[-1][0]


def _find_cut(full: str, start: int, size: int, overlap: int) -> int:
    """在 ``[start, start+size)`` 内找切点：段落边界 > 换行 > 空格 > 硬切。

    切点必须同时满足 ``cut >= size // 2``（最小块长）和 ``cut > overlap``：

    - 只要求 ``cut > overlap`` 是不够的。页边界恰好落在 ``overlap + 1`` 处时，
      ``\\n\\n`` 被拒、回退到 ``\\n`` 命中第二个换行，切出 ``overlap + 1`` 字的碎块；
      下一块又从 ``end - overlap`` 起算，起点只比碎块晚 1 个字符，**整块重复**。
      实库曾因此出现 11/42 块互为副本（2026-12-02 修复）。
    - ``size // 2`` 同时保证"找不到自然边界就硬切"这条兜底真的会被走到，
      而不是拿一个几乎没前进的切点交差。
    """
    end = min(start + size, len(full))
    if end >= len(full):
        return end
    segment = full[start:end]
    min_len = max(overlap + 1, size // 2)
    for needle in ("\n\n", "\n", " "):
        cut = segment.rfind(needle, min_len)
        if cut >= min_len:
            return start + cut
    return end
