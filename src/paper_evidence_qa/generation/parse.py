"""模型输出解析与引用校验（M8-3）。

模型返回的是一段 JSON，里面用整数编号指向证据。本模块把它翻成结构化断言，
并逐个核对编号是否真指向本次召回的结果。

**这是整条链路唯一能拦住"编造引用"的地方**，所以它的行为必须足够"不听话"：

- 越界编号（引用了不存在的第 9 段）→ 剔除，并记进 ``out_of_range``。
  这个字段是"模型在编引用"的直接证据，比任何日志都有用。
- 无引用的断言 → 整条丢弃。**绝不自动挂上"最相关的那条"**——那是伪造引用，
  比不给引用恶劣得多，因为读者会以为它真有出处。
- 结构损坏的条目 → 跳过并计数，不让一条坏数据毁掉整次回答。
- 整个 JSON 不合法 → 抛 ``GenerationParseError``。降级成空答案会让 M11
  把"解析崩了"误判成"模型拒答"，指标从此不可信。

一处刻意的宽容：Markdown 代码围栏会被剥掉。模型多包一层 ``` 是格式噪音而非
语义错误，剥掉后 JSON 仍要过完整校验，放过它不会降低可信度。
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

DEFAULT_EVIDENCE_COUNT = 10


class GenerationParseError(RuntimeError):
    """模型输出无法解析成结构化答案。"""


@dataclass(frozen=True)
class ParsedClaim:
    """一条断言及其引用编号（1 基，已去重升序）。"""

    text: str
    citations: tuple[int, ...]


@dataclass(frozen=True)
class ParsedConflict:
    """一对互相矛盾的证据。"""

    citations: tuple[int, ...]
    description: str


@dataclass(frozen=True)
class CitationDiagnostics:
    """解析过程中被丢弃或被修正的东西。刻意不做成 bool。

    "这次回答有 2 条断言因为引用了不存在的编号被丢弃"与"一切正常"
    在最终答案里长得一样（都是几句带 [n] 的话），差别只能靠这里留下。
    """

    out_of_range: tuple[int, ...] = ()
    """出现过的越界编号，去重升序。模型编造引用的直接证据。"""

    dropped_claims: int = 0
    """因为没有任何有效引用而被丢弃的断言条数。"""

    skipped_items: int = 0
    """结构损坏（不是对象、文本为空、类型不对）而被跳过的条目数。"""

    had_markdown_fence: bool = False
    """模型用了代码围栏，违反了输出格式要求。"""

    inferred_answerable: bool = False
    """模型没给 ``answerable``，由是否有有效断言反推。"""

    unreferenced_answer: bool = False
    """声称可回答，但一条有效断言都没有。评估时应单独统计这类'硬答'。"""

    used_hits: int = 0
    """实际送进 prompt 的证据条数（预算裁剪之后）。由组装层填写。"""

    unused_hits: int = 0
    """召回了但一条断言都没引用的块数。反映"检索到的有多少真被用上"。"""


@dataclass(frozen=True)
class ParsedAnswer:
    """解析结果。仍是模型原话，未经契约校验（在 service 层做）。"""

    answerable: bool
    summary: str | None = None
    claims: tuple[ParsedClaim, ...] = ()
    conflicts: tuple[ParsedConflict, ...] = ()
    missing: tuple[str, ...] = ()
    next_queries: tuple[str, ...] = ()
    """模型自拟的下一轮检索式。

    与 ``missing`` 分开是有实测依据的：``missing`` 是给人读的缺口说明
    （"关于 transformer 注意力复杂度的直接陈述"），拿去检索时中文长句
    在英文语料上同时让词法匹配落空、语义被摊平。``next_queries`` 是给
    机器查的关键词短语，两者用途不同，不能互相顶替。
    """

    diagnostics: CitationDiagnostics = field(default_factory=CitationDiagnostics)


def parse_answer(raw: str, *, evidence_count: int) -> ParsedAnswer:
    """把模型返回的文本解析成结构化答案。

    ``evidence_count`` 是本次送给模型的证据条数，用于判定编号是否越界。
    """
    if evidence_count < 0:
        raise ValueError(f"evidence_count 不得为负，收到 {evidence_count}")

    text = (raw or "").strip()
    if not text:
        raise GenerationParseError("模型返回为空，没有任何内容可解析")

    text, had_fence = _strip_markdown_fence(text)

    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise GenerationParseError(
            f"模型返回的不是合法 JSON（{exc.msg}，位置 {exc.pos}）：{text[:200]!r}"
        ) from exc

    if not isinstance(data, dict):
        raise GenerationParseError(
            f"模型返回的 JSON 顶层应为对象，实际是 {type(data).__name__}"
        )

    out_of_range: set[int] = set()
    skipped = 0

    claims, dropped, skipped_claims = _parse_claims(
        data.get("claims"), evidence_count, out_of_range
    )
    conflicts, skipped_conflicts = _parse_conflicts(
        data.get("conflicts"), evidence_count, out_of_range
    )
    missing, skipped_missing = _parse_missing(data.get("missing"))
    skipped += skipped_claims + skipped_conflicts + skipped_missing

    answerable, inferred = _resolve_answerable(data.get("answerable"), claims)

    return ParsedAnswer(
        answerable=answerable,
        summary=_clean_text(data.get("summary")),
        claims=claims,
        conflicts=conflicts,
        missing=missing,
        next_queries=_parse_next_queries(data.get("next_queries")),
        diagnostics=CitationDiagnostics(
            out_of_range=tuple(sorted(out_of_range)),
            dropped_claims=dropped,
            skipped_items=skipped,
            had_markdown_fence=had_fence,
            inferred_answerable=inferred,
            unreferenced_answer=answerable and not claims,
        ),
    )


# ---------------------------------------------------------------------- 内部


def _strip_markdown_fence(text: str) -> tuple[str, bool]:
    """剥掉外层代码围栏。只动首行与末行，不碰中间的 JSON 内容。"""
    if not text.startswith("```"):
        return text, False
    lines = text.splitlines()
    body = lines[1:]
    if body and body[-1].strip() == "```":
        body = body[:-1]
    return "\n".join(body).strip(), True


def _clean_text(value: Any) -> str | None:
    if isinstance(value, str) and value.strip():
        return value.strip()
    return None


def _as_citation_number(value: Any) -> int | None:
    """把模型给的值尽量读成整数编号；读不出来返回 ``None``。

    ``bool`` 必须最先排除：Python 里 ``True == 1``，不判就会把 ``true``
    当成"第 1 段证据"，凭空造出一条引用。
    """
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(value) if value.is_integer() else None
    if isinstance(value, str):
        cleaned = value.strip().strip("[]").strip()
        if cleaned.lstrip("-").isdigit():
            return int(cleaned)
    return None


def _coerce_citations(
    raw: Any, evidence_count: int, out_of_range: set[int]
) -> tuple[int, ...]:
    """规整成去重升序的合法编号元组；越界的记进 ``out_of_range``。"""
    if not isinstance(raw, list):
        return ()
    numbers: list[int] = []
    for item in raw:
        number = _as_citation_number(item)
        if number is None:
            continue
        if number < 1 or number > evidence_count:
            out_of_range.add(number)
            continue
        numbers.append(number)
    return tuple(sorted(set(numbers)))


def _parse_claims(
    raw: Any, evidence_count: int, out_of_range: set[int]
) -> tuple[tuple[ParsedClaim, ...], int, int]:
    """返回 ``(有效断言, 因引用无效而丢弃数, 因结构损坏而跳过数)``。

    两个计数刻意分开：前者是"模型编了引用"，后者是"模型输出格式崩了"。
    合并成一个数字，排查时就得逐条翻原文才知道是哪一类。
    """
    if raw is None:
        return (), 0, 0
    if not isinstance(raw, list):
        return (), 0, 1

    claims: list[ParsedClaim] = []
    dropped = 0
    skipped = 0
    for item in raw:
        if not isinstance(item, dict):
            skipped += 1
            continue
        text = _clean_text(item.get("text"))
        if text is None:
            skipped += 1
            continue
        citations = _coerce_citations(item.get("citations"), evidence_count, out_of_range)
        if not citations:
            # 没有有效引用：整条丢弃。给它硬塞一条"最相关证据"会变成伪造引用。
            dropped += 1
            continue
        claims.append(ParsedClaim(text=text, citations=citations))
    return tuple(claims), dropped, skipped


def _parse_conflicts(
    raw: Any, evidence_count: int, out_of_range: set[int]
) -> tuple[tuple[ParsedConflict, ...], int]:
    if raw is None:
        return (), 0
    if not isinstance(raw, list):
        return (), 1

    conflicts: list[ParsedConflict] = []
    skipped = 0
    for item in raw:
        if not isinstance(item, dict):
            skipped += 1
            continue
        description = _clean_text(item.get("description"))
        citations = _coerce_citations(item.get("citations"), evidence_count, out_of_range)
        if description is None or len(citations) < 2:
            # 一条证据构不成冲突，没有描述的"冲突"无法判断真假。
            skipped += 1
            continue
        conflicts.append(ParsedConflict(citations=citations, description=description))
    return tuple(conflicts), skipped


def _parse_missing(raw: Any) -> tuple[tuple[str, ...], int]:
    if raw is None:
        return (), 0
    if not isinstance(raw, list):
        return (), 1
    items = tuple(m.strip() for m in raw if isinstance(m, str) and m.strip())
    return items, 0


def _parse_next_queries(raw: Any, limit: int = 3) -> tuple[str, ...]:
    """模型自拟的检索式。容错到底，不计数。

    与 ``missing`` 不同，这个字段是**锦上添花**：模型没给或给了怪格式，
    编排层退回用 ``missing`` 生成查询即可，主流程不该因此受损。所以它
    不计入 ``skipped_items``——那个指标衡量的是"模型输出崩了多少"，
    混进一个可选字段会稀释信号。
    """
    if not isinstance(raw, list):
        return ()
    seen: list[str] = []
    for item in raw:
        if not isinstance(item, str):
            continue
        text = item.strip()
        if text and text not in seen:
            seen.append(text)
        if len(seen) >= limit:
            break
    return tuple(seen)


def _resolve_answerable(raw: Any, claims: tuple[ParsedClaim, ...]) -> tuple[bool, bool]:
    """确定是否可回答。返回值第二项表示是否是推断出来的。

    模型漏写 ``answerable`` 时按"有没有给出带引用的断言"反推：给了断言说明它
    认为自己答得了，这比整条失败更有用；没给断言则按拒答处理。
    """
    if isinstance(raw, bool):
        return raw, False
    return bool(claims), True


__all__ = [
    "CitationDiagnostics",
    "DEFAULT_EVIDENCE_COUNT",
    "GenerationParseError",
    "ParsedAnswer",
    "ParsedClaim",
    "ParsedConflict",
    "parse_answer",
]
