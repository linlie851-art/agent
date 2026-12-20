"""对话循环：模型说 → 我们执行 → 把结果喂回去，直到它不再要工具（M9-对话）。

## 为什么这一层必须存在

``generation/chat.py`` 只会发一次请求。真实对话是**多轮的**：模型先要检索、
看到 20 条候选、再要下载第 3 和第 7 篇、看到下载结果、再要入库、最后才回答。
每一次"再要"都是模型基于**上一条工具输出**做的新决定，所以循环里不能有任何
"提前想好下一步"的逻辑——一旦我们替模型决定，它就没法改主意了。

## 三条硬约束

1. **每个 tool_call 必须有回音**。assistant 消息里的 ``tool_calls`` 声明了 N 个调用，
   下一条请求里就必须有 N 条 ``role=tool`` 且 ``tool_call_id`` 一一对应。
   少一条服务端直接 400，而且报错信息不会告诉你"少的是哪条"。所以预算用完时
   不跳过调用，而是回一条"被取消"的结果。
2. **异常不出循环**。工具层的异常已在 ``ToolRegistry`` 收口；模型层的
   ``ChatError`` 在这里转成一句话的 ``AgentTurn``。REPL 里一次 429 不该让人
   丢掉整段对话。
3. **写操作要人点头**。``download_papers`` / ``ingest_papers`` 会动磁盘、会花钱、
   会花十几分钟编码。模型自己说"我下了"不算数，要用户在 REPL 里确认。

## 为什么不重试

``ChatError.retryable`` 是真的（429 该重试），但重试属于 ``agent/retry.py`` 的
职责。这一层只负责"把一轮对话走完"，混进退避逻辑会让"模型慢"和"模型错"分不清。
"""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

from paper_evidence_qa.agent.followups import (
    FOLLOWUP_LIMIT,
    describe_turn,
    suggest_followups as generate_followups,
)
from paper_evidence_qa.agent.tools import (
    SYSTEM_PROMPT,
    Tool,
    ToolContext,
    ToolRegistry,
    ToolResult,
    build_tools,
)
from paper_evidence_qa.generation.chat import (
    ChatError,
    ChatMessage,
    ChatModel,
    ChatResult,
    ToolCall,
    ToolSpec,
)

MAX_STEPS = 8
"""一轮对话最多几次"模型请求"。8 步足够覆盖 检索→下载→入库→问答→补充检索，
再多通常是模型在同一个失败上反复试——那说明工具返回值没写清楚，改工具比放宽预算有用。"""

MAX_TOOL_CALLS = 24
"""一轮对话最多执行多少次工具。并行调用会让单步里一次来 3~5 个，所以按"次"而不是按"步"数。"""

MAX_TOTAL_TOKENS = 120_000
"""一轮对话的 token 上限（prompt + completion 累计）。

检索结果表格很长，一轮下来 prompt 轻松上万。设上限不是为了省钱，是为了在
"模型反复检索同一个词"时有个止损点。"""

HISTORY_LIMIT = 40
"""历史消息上限。超出后从最近的 user 消息处截断——**不能从中间截**，
否则会切散 assistant(tool_calls) 与后续 tool 消息的配对。"""

GATED_TOOLS = ("download_papers", "ingest_papers")
"""需要用户确认的工具：会写磁盘、会耗时十几分钟。"""

FORCE_FINAL_PROMPT = """（系统提示，不是用户说的话）工具调用预算已经用完（{reason}）。
不要再请求任何工具，直接基于上面已有的工具结果用中文回答用户：
说清楚已经查到/下载/入库了什么，还差什么，以及用户下一步可以怎么做。"""

REASON_LABELS = {
    "final": "模型给出了最终回答",
    "max_steps": f"达到对话步数上限 {MAX_STEPS} 步",
    "max_tool_calls": f"达到工具调用上限 {MAX_TOOL_CALLS} 次",
    "token_budget": f"达到 token 预算 {MAX_TOTAL_TOKENS}",
    "model_error": "模型调用失败",
}


@dataclass(frozen=True)
class ToolExecution:
    """一次工具执行的记录。``blocked`` 表示被确认门拦下，handler 没跑。"""

    call: ToolCall
    result: ToolResult
    blocked: bool = False

    @property
    def name(self) -> str:
        return self.call.name


@dataclass
class AgentStep:
    """一步 = 一次模型请求 + 它要求的全部工具调用。"""

    number: int
    text: str = ""
    executions: list[ToolExecution] = field(default_factory=list)
    prompt_tokens: int = 0
    completion_tokens: int = 0

    @property
    def tool_names(self) -> list[str]:
        return [item.name for item in self.executions]

    @property
    def failed(self) -> list[ToolExecution]:
        return [item for item in self.executions if not item.result.ok]


@dataclass
class AgentTurn:
    """一轮对话（用户说一句话到模型给出最终回答）的完整记录。"""

    reply: str
    steps: list[AgentStep] = field(default_factory=list)
    stopped: str = "final"
    ok: bool = True
    prompt_tokens: int = 0
    completion_tokens: int = 0

    @property
    def tool_calls(self) -> int:
        return sum(len(step.executions) for step in self.steps)

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    @property
    def stop_note(self) -> str:
        """非正常结束时给用户看的一句话；正常结束返回空串。"""
        if self.stopped == "final":
            return ""
        return REASON_LABELS.get(self.stopped, self.stopped)

    def trace_lines(self) -> list[str]:
        """工具执行轨迹，给 ``/trace`` 和排错用。"""
        lines: list[str] = []
        for step in self.steps:
            if step.text:
                lines.append(f"[{step.number}] 模型：{_one_line(step.text, 80)}")
            for item in step.executions:
                mark = "✓" if item.result.ok else ("⊘" if item.blocked else "✗")
                args = _one_line(json.dumps(item.call.arguments, ensure_ascii=False), 60)
                lines.append(f"[{step.number}] {mark} {item.name} {args}")
                lines.append(f"      {_one_line(item.result.content, 100)}")
        return lines


def _one_line(text: str, limit: int) -> str:
    flat = " ".join(text.split())
    return flat if len(flat) <= limit else flat[: limit - 1] + "…"


class ChatAgent:
    """有记忆的对话式 Agent。

    ``say()`` 可以连续调用：每轮结束把最终回答追加进历史，下一轮模型能看到
    之前的全部交流。这就是"多轮指代"能工作的原因——"那第 7 篇呢"里的"那"，
    靠的是上一轮 ``search_papers`` 的返回还在 messages 里，**不是**靠我们再检索一次。
    """

    def __init__(
        self,
        chat: ChatModel,
        registry: ToolRegistry,
        *,
        system_prompt: str = SYSTEM_PROMPT,
        max_steps: int = MAX_STEPS,
        max_tool_calls: int = MAX_TOOL_CALLS,
        max_total_tokens: int = MAX_TOTAL_TOKENS,
        history_limit: int = HISTORY_LIMIT,
        temperature: float = 0.0,
        confirm: Callable[[ToolCall], bool] | None = None,
        gated_tools: Sequence[str] = GATED_TOOLS,
        trace: Callable[[str], None] | None = None,
        context: Any | None = None,
    ) -> None:
        self._chat = chat
        self._registry = registry
        self._context = context
        self._system_prompt = system_prompt
        self.max_steps = max_steps
        self.max_tool_calls = max_tool_calls
        self.max_total_tokens = max_total_tokens
        self.history_limit = history_limit
        # 0.0 而不是 0.7：用户在做可复现的实验，"同一句话两次跑出不同流程"
        # 会让"检索质量差异"的解释彻底失效。
        self.temperature = temperature
        self._confirm = confirm
        self._gated = frozenset(gated_tools)
        self._trace = trace or (lambda message: None)
        self._messages: list[ChatMessage] = [ChatMessage("system", system_prompt)]
        # 最近一轮：追问建议要用"刚问了什么、刚答了什么、用了哪些工具"，
        # 这些信息只在内存里留一份，不进 messages，也不落库。
        self.last_question: str = ""
        self.last_turn: AgentTurn | None = None

    # ------------------------------------------------------------ 只读视图

    @property
    def messages(self) -> tuple[ChatMessage, ...]:
        return tuple(self._messages)

    @property
    def tool_names(self) -> list[str]:
        return self._registry.names

    @property
    def model_name(self) -> str:
        return getattr(self._chat, "model_name", "unknown")

    def set_confirm(self, confirm: Callable[[ToolCall], bool] | None) -> None:
        """运行时切换确认门（REPL 的 ``/confirm off``）。``None`` 表示不拦。"""
        self._confirm = confirm

    def set_scope(
        self,
        *,
        category: str | None = None,
        custom: str | None = None,
    ) -> None:
        """设置本轮对话的检索范围（类别或自定义词）。每次请求都会调用并覆盖。"""
        setter = getattr(self._context, "set_scope", None)
        if callable(setter):
            setter(category=category, custom=custom)

    def specs(self) -> list[ToolSpec]:
        return self._registry.specs()

    def reset(self) -> None:
        """清空对话，保留系统提示。库和下载文件不受影响——这里只是忘掉聊过什么。"""
        self._messages = [ChatMessage("system", self._system_prompt)]
        self.last_question = ""
        self.last_turn = None

    def scope_text(self) -> str:
        """当前检索范围的人话描述，给追问建议当上下文。"""
        category = getattr(self._context, "scope_category", None)
        custom = getattr(self._context, "scope_custom", None)
        if category:
            return f"仅「{category}」类别"
        if custom:
            return f"自定义关键词「{custom}」（仅本次）"
        return "全库"

    def suggest_followups(self, *, limit: int = FOLLOWUP_LIMIT) -> list[str]:
        """为刚刚结束的一轮生成追问建议（独立的一次模型调用）。

        还没有对话时返回空列表；模型失败/输出不合格抛 ``FollowUpError``，
        由调用方（REST 端点）转成明确的失败说明——这里不静默吞掉。
        这次调用**不写进** ``messages``、不计入上一轮 token：建议不是对话内容。
        """
        if self.last_turn is None:
            return []
        return generate_followups(
            self._chat,
            question=self.last_question,
            reply=self.last_turn.reply,
            tools=describe_turn(self.last_turn),
            scope=self.scope_text(),
            limit=limit,
        )

    # ------------------------------------------------------------ 主循环

    def say(self, text: str) -> AgentTurn:
        question = text.strip()
        if not question:
            raise ValueError("用户输入为空")

        self._messages.append(ChatMessage("user", question))
        self._trim()
        self.last_question = question

        specs = self._registry.specs()
        steps: list[AgentStep] = []
        prompt_tokens = completion_tokens = 0
        used_calls = 0
        stopped = "final"

        while True:
            # 预算检查放在**请求之前**：先检查再请求，超预算时不会白花一次 token。
            if len(steps) >= self.max_steps:
                stopped = "max_steps"
                break
            if used_calls >= self.max_tool_calls:
                stopped = "max_tool_calls"
                break
            if prompt_tokens + completion_tokens >= self.max_total_tokens:
                stopped = "token_budget"
                break

            try:
                result = self._chat.complete(
                    self._messages, temperature=self.temperature, tools=specs
                )
            except ChatError as exc:
                return self._remember(
                    AgentTurn(
                        reply=f"模型调用失败：{exc.message}",
                        steps=steps,
                        stopped="model_error",
                        ok=False,
                        prompt_tokens=prompt_tokens,
                        completion_tokens=completion_tokens,
                    )
                )

            prompt_tokens += result.prompt_tokens
            completion_tokens += result.completion_tokens

            if not result.tool_calls:
                reply = result.content.strip() or "（模型没有给出文字回答）"
                self._messages.append(ChatMessage("assistant", reply))
                self._trim()
                return self._remember(
                    AgentTurn(
                        reply=reply,
                        steps=steps,
                        stopped="final",
                        prompt_tokens=prompt_tokens,
                        completion_tokens=completion_tokens,
                    )
                )

            # assistant 这条必须原样带上 tool_calls 回灌，否则下一轮的 tool 消息
            # 找不到"父亲"，服务端会拒绝整个请求。
            self._messages.append(
                ChatMessage("assistant", result.content, tool_calls=result.tool_calls)
            )

            step = AgentStep(
                number=len(steps) + 1,
                text=result.content.strip(),
                prompt_tokens=result.prompt_tokens,
                completion_tokens=result.completion_tokens,
            )
            for call in result.tool_calls:
                if used_calls >= self.max_tool_calls:
                    # 不能跳过：tool_calls 里声明了的调用必须有对应回音。
                    execution = ToolExecution(
                        call,
                        ToolResult.failure(
                            f"工具调用预算（{self.max_tool_calls} 次）已用完，本次调用未执行。"
                        ),
                        blocked=True,
                    )
                else:
                    used_calls += 1
                    execution = self._run(call)
                step.executions.append(execution)
                self._messages.append(
                    ChatMessage("tool", execution.result.content, tool_call_id=call.id)
                )
            steps.append(step)
            self._trim()

        return self._remember(
            self._finalize(steps, stopped, prompt_tokens, completion_tokens)
        )

    # ------------------------------------------------------------ 内部

    def _remember(self, turn: AgentTurn) -> AgentTurn:
        """记下最近一轮，供 ``suggest_followups`` 使用。"""
        self.last_turn = turn
        return turn

    def _run(self, call: ToolCall) -> ToolExecution:
        if call.name in self._gated and self._confirm is not None:
            if not self._confirm(call):
                self._trace(f"⊘ {call.name} 被用户取消")
                return ToolExecution(
                    call,
                    ToolResult.failure(
                        f"用户没有同意执行 {call.name}，本次调用被取消，没有产生任何实际改动。"
                        f"可以问用户是否要换个做法，或在得到同意后重试。"
                    ),
                    blocked=True,
                )
        self._trace(f"→ {call.name} {_one_line(call.raw_arguments or '{}', 120)}")
        result = self._registry.execute(call)
        self._trace(f"{'←' if result.ok else '✗'} {_one_line(result.content, 160)}")
        return ToolExecution(call, result)

    def _finalize(
        self,
        steps: list[AgentStep],
        stopped: str,
        prompt_tokens: int,
        completion_tokens: int,
    ) -> AgentTurn:
        """预算用完时再要一次"总结"，不带工具。

        直接返回空转记录会让用户看到一堆工具输出却没有结论。多花一次请求，
        换一段人话，值。
        """
        reason = REASON_LABELS.get(stopped, stopped)
        messages = [
            *self._messages,
            ChatMessage("user", FORCE_FINAL_PROMPT.format(reason=reason)),
        ]
        try:
            result = self._chat.complete(messages, temperature=self.temperature)
        except ChatError as exc:
            return AgentTurn(
                reply=f"{reason}，最后的总结请求也失败了：{exc.message}\n"
                f"已完成的动作见 /trace。",
                steps=steps,
                stopped="model_error",
                ok=False,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
            )

        reply = result.content.strip() or f"{reason}。已完成的动作见 /trace。"
        self._messages.append(ChatMessage("assistant", reply))
        self._trim()
        return AgentTurn(
            reply=f"{reply}\n\n（{reason}，回答可能不完整）",
            steps=steps,
            stopped=stopped,
            prompt_tokens=prompt_tokens + result.prompt_tokens,
            completion_tokens=completion_tokens + result.completion_tokens,
        )

    def _trim(self) -> None:
        """历史过长时截断，且只在 user 消息处下刀。

        从中间切会把 ``assistant(tool_calls)`` 和它的 ``tool`` 回音切开，
        下一次请求就会被服务端判成"孤儿 tool 消息"。从 user 处切天然安全：
        对话总是 user 开头。
        """
        if len(self._messages) <= self.history_limit:
            return

        system = [item for item in self._messages if item.role == "system"]
        start = len(self._messages) - (self.history_limit - len(system))
        while start > len(system) and self._messages[start].role != "user":
            start -= 1
        if start <= len(system) or self._messages[start].role != "user":
            return  # 找不到安全切口就不截，宁可多带几轮
        self._messages = system + self._messages[start:]


# ---------------------------------------------------------------- 组装


def build_agent(
    ctx: ToolContext,
    *,
    chat: ChatModel | None = None,
    tools: Sequence[Tool] | None = None,
    **options: Any,
) -> ChatAgent:
    """用默认配置组装一个能对话的 Agent。

    ``chat`` 不传时才去读 ``DEEPSEEK_API_KEY``——这样测试和 ``--help`` 都不会
    因为没配密钥而失败。
    """
    if chat is None:
        from paper_evidence_qa.generation import DeepSeekChat

        chat = DeepSeekChat()
    registry = ToolRegistry(list(tools) if tools is not None else build_tools(ctx))
    return ChatAgent(chat, registry, context=ctx, **options)


__all__ = [
    "FORCE_FINAL_PROMPT",
    "GATED_TOOLS",
    "HISTORY_LIMIT",
    "MAX_STEPS",
    "MAX_TOOL_CALLS",
    "MAX_TOTAL_TOKENS",
    "REASON_LABELS",
    "AgentStep",
    "AgentTurn",
    "ChatAgent",
    "ToolExecution",
    "build_agent",
]
