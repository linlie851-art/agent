"""互动结束时的追问建议（follow-up suggestions）。

## 它解决什么

回答给完了，用户常常盯着输入框想不出下一句问什么——尤其是第一次用的人，
不知道这个 Agent 还能"横向对比几篇""切换类别再查""追着某一篇问"。
一轮结束时给 3 条可点击的追问，等于把"下一步能做什么"摊开给用户看。

## 为什么不并进主回答

1. 主回答是**证据**：每句话都要有 [n] 出处；追问建议是**灵感**，混进正文会让用户
   分不清哪句是结论、哪句是推荐。所以建议是独立字段、独立接口。
2. 主回答在 ``ChatAgent.say()`` 返回后就能显示；建议要多花一次模型调用（1~3 秒）。
   放在 ``POST /chat/followups`` 单独请求，回答先出来、建议后补上，不拖慢主回答。
3. 建议是可选增强：模型调用失败或输出格式不对时只抛 ``FollowUpError``，
   由接口明确返回 ``ok=false`` + 原因，不影响已经给出的回答。

## 为什么用 JSON 模式 + 代码校验

建议会被用户点击后**原样发给 Agent**，所以只能出现本轮真实出现过的论文/类别/字段，
长度也要可控（太长会撑坏气泡）。系统提示要求模型只输出
``{"suggestions": [...]}``，代码用 pydantic 校验结构，再做清洗（去序号/引号、
去重、限长、限条数）——"模型提灵感、代码管格式"，与项目其余部分一致。

## 温度为什么不是 0

主回答用 0 是为了可复现；建议本来就是"多给几个不同方向"，温度 0 只会反复给出
同一句套话。这里用 ``FOLLOWUP_TEMPERATURE=0.4``：有变化但不飘。
"""

from __future__ import annotations

import json
import re
from typing import Any

from pydantic import BaseModel, ValidationError

from paper_evidence_qa.generation.chat import ChatError, ChatMessage, ChatModel

FOLLOWUP_LIMIT = 3
"""一次给几条建议。3 条刚好覆盖"深挖 / 换角度 / 下一步"三个方向，再多就成了噪音。"""

FOLLOWUP_TEMPERATURE = 0.4
"""比主回答（0.0）高一些：建议要的是不同角度，不是逐字复现。"""

FOLLOWUP_MAX_TOKENS = 300
"""3 条短句 + JSON 外壳，300 token 足够；限住是为了不让建议拖慢主回答返回后的补全。"""

REPLY_EXCERPT_CHARS = 1500
"""喂给建议模型的回答节选上限。追问只需要抓住回答里的要点，不需要整篇长答。"""

MIN_SUGGESTION_CHARS = 4
MAX_SUGGESTION_CHARS = 48
"""单条建议的长度区间：太短（"继续"）没有信息量，太长（一整段）点不动也不像用户的话。"""

_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)
_BULLET_RE = re.compile(r"^\s*(?:[-*•·]|\d+\s*[.、)）]|[（(]\d+[)）])\s*")
_WRAP_QUOTES = ("「", "」", "“", "”", '"', "'")


FOLLOWUP_SYSTEM_PROMPT = """你是「科研文献搜集与证据问答」助手的追问建议生成器。
用户刚问完一个问题、助手刚给出回答。请站在"帮用户打开思路"的角度，给出 3 条用户下一句可以直接对助手说的话。

要求：
1. 每条都用用户口吻，是一个完整问句或指令，不超过 24 个字，点一下就能直接发给助手。
2. 三条方向不要重复，尽量覆盖：
   - 深挖：就刚回答里的某个具体点（某篇论文、某个方法、某个数字）再追问一层；
   - 换角度：横向对比、换字段/换指标、追问局限或反例；
   - 往前一步：基于本轮线索的下一步动作（把回答里还没入库的某篇下载入库、换个类别或放宽范围再查、补查某个主题；回答里说已经在库的不要建议再入库）。
3. 只能提到本轮问题、回答和工具结果里出现过的论文、类别、字段；没出现过的一律不要编。
4. 如果本轮是拒答、检索为空或工具失败，建议要帮用户推进（换关键词、切换类别、先把某篇入库），不要重复原问题。
5. 不要复述用户已经问过的问题；不要用"我可以帮你…"这类助手口吻，只写用户要说的话。
6. 不要序号、不要引号、不要解释，一条就是一个纯字符串。

只输出 JSON，格式：{"suggestions": ["…", "…", "…"]}"""

FOLLOWUP_USER_TEMPLATE = """【用户本轮问题】
{question}

【检索范围】
{scope}

【本轮调用过的工具】
{tools}

【助手回答（节选）】
{reply}"""


class FollowUpError(RuntimeError):
    """追问建议生成失败（模型调用失败、输出不是合法 JSON 或没有可用条目）。"""

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message


class FollowUpPayload(BaseModel):
    """模型输出的结构校验：必须是 ``{"suggestions": [str, ...]}``。"""

    suggestions: list[str]


def describe_turn(turn: Any) -> str:  # noqa: ANN401
    """把一轮对话用过的工具压成一行给建议模型看：``ask_library 成功 1 次；…``。

    不传工具输出原文：回答正文已经概括了结果，工具名足够让建议知道"这轮是查库 / 联网 / 对比"。
    """
    counts: dict[str, list[int]] = {}
    for step in getattr(turn, "steps", ()):
        for item in getattr(step, "executions", ()):
            pair = counts.setdefault(item.name, [0, 0])
            pair[0 if item.result.ok else 1] += 1
    if not counts:
        return "（本轮没有调用工具，直接回答）"
    parts: list[str] = []
    for name, (ok, fail) in counts.items():
        text = f"{name} 成功 {ok} 次"
        if fail:
            text += f"、失败 {fail} 次"
        parts.append(text)
    return "；".join(parts)


def _clean_item(text: str) -> str:
    value = " ".join(text.split()).strip()
    value = _BULLET_RE.sub("", value).strip()
    if len(value) >= 2 and value[0] in _WRAP_QUOTES and value[-1] in _WRAP_QUOTES:
        value = value[1:-1].strip()
    return value


def parse_followups(raw: str, *, limit: int = FOLLOWUP_LIMIT) -> list[str]:
    """解析并清洗模型输出。失败抛 ``FollowUpError``，不返回半成品。"""
    text = _FENCE_RE.sub("", (raw or "").strip()).strip()
    if not text:
        raise FollowUpError("模型没有返回追问建议（空输出）")
    try:
        data = json.loads(text)
    except ValueError as exc:
        raise FollowUpError(f"追问建议不是合法 JSON：{exc}") from exc
    try:
        payload = FollowUpPayload.model_validate(data)
    except ValidationError as exc:
        raise FollowUpError(
            "追问建议不符合 schema（应为 {\"suggestions\": [字符串, ...]}）"
        ) from exc

    items: list[str] = []
    seen: set[str] = set()
    for entry in payload.suggestions:
        value = _clean_item(entry)
        if not (MIN_SUGGESTION_CHARS <= len(value) <= MAX_SUGGESTION_CHARS):
            continue
        if value in seen:
            continue
        seen.add(value)
        items.append(value)
        if len(items) >= limit:
            break
    if not items:
        raise FollowUpError("模型给出的追问建议都不符合长度要求或全部重复")
    return items


def suggest_followups(
    chat: ChatModel,
    *,
    question: str,
    reply: str,
    tools: str = "",
    scope: str = "全库",
    limit: int = FOLLOWUP_LIMIT,
) -> list[str]:
    """调一次模型生成追问建议。所有失败统一转成 ``FollowUpError``。"""
    messages = [
        ChatMessage("system", FOLLOWUP_SYSTEM_PROMPT),
        ChatMessage(
            "user",
            FOLLOWUP_USER_TEMPLATE.format(
                question=question.strip(),
                scope=scope or "全库",
                tools=tools or "（本轮没有调用工具，直接回答）",
                reply=(reply or "").strip()[:REPLY_EXCERPT_CHARS],
            ),
        ),
    ]
    try:
        result = chat.complete(
            messages,
            temperature=FOLLOWUP_TEMPERATURE,
            json_mode=True,
            max_tokens=FOLLOWUP_MAX_TOKENS,
        )
    except ChatError as exc:
        raise FollowUpError(f"模型调用失败：{exc.message}") from exc
    return parse_followups(result.content, limit=limit)


__all__ = [
    "FOLLOWUP_LIMIT",
    "FOLLOWUP_MAX_TOKENS",
    "FOLLOWUP_SYSTEM_PROMPT",
    "FOLLOWUP_TEMPERATURE",
    "FOLLOWUP_USER_TEMPLATE",
    "MAX_SUGGESTION_CHARS",
    "MIN_SUGGESTION_CHARS",
    "REPLY_EXCERPT_CHARS",
    "FollowUpError",
    "FollowUpPayload",
    "describe_turn",
    "parse_followups",
    "suggest_followups",
]
