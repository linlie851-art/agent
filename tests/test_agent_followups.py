"""追问建议（follow-up suggestions）的契约。

守住五件事：
1. **只认本轮出现过的东西**：建议请求把用户问题、检索范围、工具、回答节选一起喂给模型。
2. **模型输出必须过 schema**：不是合法 JSON / 缺字段 / 全是不合格条目 → ``FollowUpError``，
   不返回半成品，更不静默兜底成固定话术。
3. **建议不污染主对话**：建议调用不写进 ``ChatAgent.messages``、不计入上一轮 token。
4. **失败只影响建议**：REST 返回 ``ok=false`` + 原因，已经给出的回答不受影响；
   不存在的会话不会因为查询建议而被新建 agent。
5. **界面**：建议只挂在最后一条回答下，点 chip 走的是和手打一样的 ``send()`` 路径。
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from paper_evidence_qa.agent.chat_loop import AgentTurn, ChatAgent  # noqa: E402
from paper_evidence_qa.agent.followups import (  # noqa: E402
    FOLLOWUP_LIMIT,
    FOLLOWUP_TEMPERATURE,
    MAX_SUGGESTION_CHARS,
    REPLY_EXCERPT_CHARS,
    FollowUpError,
    describe_turn,
    parse_followups,
    suggest_followups,
)
from paper_evidence_qa.agent.tools import Tool, ToolRegistry, ToolResult  # noqa: E402
from paper_evidence_qa.api.app import create_app  # noqa: E402
from paper_evidence_qa.generation.chat import (  # noqa: E402
    ChatRateLimitError,
    ChatResult,
    ToolCall,
)

BASE = "/api/v1/paper-qa-tasks"


def ok_json(items: list[str]) -> ChatResult:
    return ChatResult(
        content=json.dumps({"suggestions": items}, ensure_ascii=False),
        model="fake",
        finish_reason="stop",
    )


def text(content: str) -> ChatResult:
    return ChatResult(content=content, model="fake", finish_reason="stop")


class RecordingChat:
    """记下每次请求的假模型；剧本条目可以是 ChatResult 或异常实例。"""

    model_name = "fake"

    def __init__(self, *script: ChatResult | Exception) -> None:
        self._script = list(script)
        self.requests: list[dict] = []

    def complete(
        self,
        messages,
        *,
        temperature: float = 0.0,
        json_mode: bool = False,
        max_tokens: int | None = None,
        tools=None,
    ) -> ChatResult:
        self.requests.append(
            {
                "messages": list(messages),
                "temperature": temperature,
                "json_mode": json_mode,
                "max_tokens": max_tokens,
                "tools": list(tools) if tools else None,
            }
        )
        if not self._script:
            raise AssertionError("剧本用完了：模型被多调了一次")
        item = self._script.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


class ScopeContext:
    """给 ChatAgent 的最小上下文替身：只要 scope_category / scope_custom。"""

    def __init__(self, category: str | None = None, custom: str | None = None) -> None:
        self.scope_category = category
        self.scope_custom = custom


# ---------------------------------------------------------------- 解析与清洗


class TestParseFollowups:
    def test_plain_json_returns_items(self) -> None:
        raw = json.dumps(
            {"suggestions": ["HyDE 在什么情况下反而有害？", "把这两篇论文对比一下方法", "切到自动驾驶类别再查"]},
            ensure_ascii=False,
        )
        assert parse_followups(raw) == [
            "HyDE 在什么情况下反而有害？",
            "把这两篇论文对比一下方法",
            "切到自动驾驶类别再查",
        ]

    def test_code_fence_is_tolerated(self) -> None:
        raw = '```json\n{"suggestions": ["对比这两篇论文的方法", "换一批论文再查"]}\n```'
        assert parse_followups(raw) == ["对比这两篇论文的方法", "换一批论文再查"]

    def test_bullets_and_wrapping_quotes_are_stripped(self) -> None:
        raw = json.dumps(
            {"suggestions": ["1. 「把第 2 篇论文入库」", "- “它们的数据集有什么不同？”", "• 再查一下长上下文"]},
            ensure_ascii=False,
        )
        assert parse_followups(raw) == [
            "把第 2 篇论文入库",
            "它们的数据集有什么不同？",
            "再查一下长上下文",
        ]

    def test_duplicates_dropped_and_limit_applied(self) -> None:
        raw = json.dumps(
            {
                "suggestions": [
                    "对比这两篇论文的方法",
                    "对比这两篇论文的方法",
                    "换一个字段再对比",
                    "切到自动驾驶类别再查",
                    "把第一篇下载入库",
                ]
            },
            ensure_ascii=False,
        )
        items = parse_followups(raw)
        assert len(items) == FOLLOWUP_LIMIT
        assert items == ["对比这两篇论文的方法", "换一个字段再对比", "切到自动驾驶类别再查"]

    def test_too_short_or_too_long_items_are_dropped(self) -> None:
        raw = json.dumps(
            {"suggestions": ["继续", "好" * (MAX_SUGGESTION_CHARS + 1), "把第 2 篇论文入库"]},
            ensure_ascii=False,
        )
        assert parse_followups(raw) == ["把第 2 篇论文入库"]

    @pytest.mark.parametrize(
        "raw",
        [
            "",
            "   ",
            "不是 JSON",
            json.dumps(["直接给数组"]),
            json.dumps({"items": ["缺 suggestions 键"]}),
            json.dumps({"suggestions": "字符串不是数组"}),
            json.dumps({"suggestions": [1, 2, 3]}),
        ],
    )
    def test_bad_payload_raises(self, raw: str) -> None:
        with pytest.raises(FollowUpError):
            parse_followups(raw)

    def test_all_items_filtered_out_raises(self) -> None:
        with pytest.raises(FollowUpError):
            parse_followups(json.dumps({"suggestions": ["继续", "嗯"]}))


# ---------------------------------------------------------------- 生成


class TestSuggestFollowups:
    def test_prompt_carries_turn_context(self) -> None:
        chat = RecordingChat(ok_json(["对比这两篇论文的方法", "换一个字段再对比"]))
        items = suggest_followups(
            chat,
            question="HyDE 有什么作用？",
            reply="HyDE 让语义路用假设段落去召回……",
            tools="ask_library 成功 1 次",
            scope="仅「RAG 与长上下文」类别",
        )
        assert items == ["对比这两篇论文的方法", "换一个字段再对比"]
        request = chat.requests[0]
        assert request["json_mode"] is True
        assert request["temperature"] == FOLLOWUP_TEMPERATURE
        assert request["max_tokens"] is not None
        assert request["tools"] is None
        prompt = request["messages"][1].content
        assert "HyDE 有什么作用？" in prompt
        assert "ask_library 成功 1 次" in prompt
        assert "仅「RAG 与长上下文」类别" in prompt
        assert "HyDE 让语义路用假设段落去召回" in prompt

    def test_long_reply_is_excerpted(self) -> None:
        chat = RecordingChat(ok_json(["对比这两篇论文的方法"]))
        suggest_followups(chat, question="q", reply="答" * (REPLY_EXCERPT_CHARS + 500))
        prompt = chat.requests[0]["messages"][1].content
        assert "答" * REPLY_EXCERPT_CHARS in prompt
        assert "答" * (REPLY_EXCERPT_CHARS + 1) not in prompt

    def test_model_error_becomes_followup_error(self) -> None:
        chat = RecordingChat(ChatRateLimitError("429 限流", status_code=429))
        with pytest.raises(FollowUpError, match="模型调用失败"):
            suggest_followups(chat, question="q", reply="r")

    def test_bad_model_output_becomes_followup_error(self) -> None:
        chat = RecordingChat(text("我觉得可以问这些：…"))
        with pytest.raises(FollowUpError, match="JSON"):
            suggest_followups(chat, question="q", reply="r")


class TestDescribeTurn:
    def test_no_tools(self) -> None:
        assert "没有调用工具" in describe_turn(AgentTurn(reply="你好"))

    def test_counts_ok_and_failed(self) -> None:
        from paper_evidence_qa.agent.chat_loop import AgentStep, ToolExecution

        class Exec:
            def __init__(self, name: str, ok: bool) -> None:
                self.name = name
                self.result = tool_result(ok)

        turn = AgentTurn(
            reply="done",
            steps=[
                AgentStep(number=1, executions=[Exec("ask_library", True), Exec("ask_library", False)]),
                AgentStep(number=2, executions=[Exec("compare_papers", True)]),
            ],
        )
        line = describe_turn(turn)
        assert "ask_library 成功 1 次、失败 1 次" in line
        assert "compare_papers 成功 1 次" in line


def tool_result(ok: bool) -> ToolResult:
    return ToolResult(ok, "c", {})


# ---------------------------------------------------------------- ChatAgent 集成


def plain_tool() -> Tool:
    return Tool(
        "work", "干活", {"type": "object", "properties": {}}, lambda **kw: ToolResult(True, "ok")
    )


class TestChatAgentFollowUps:
    def test_before_any_turn_returns_empty(self) -> None:
        agent = ChatAgent(RecordingChat(), ToolRegistry([plain_tool()]))
        assert agent.suggest_followups() == []

    def test_uses_last_question_reply_and_scope(self) -> None:
        chat = RecordingChat(
            text("综合回答：HyDE 的作用是……"),
            ok_json(["对比这两篇论文的方法", "换一个字段再对比"]),
        )
        agent = ChatAgent(
            chat, ToolRegistry([plain_tool()]), context=ScopeContext(category="RAG 与长上下文")
        )

        turn = agent.say("HyDE 有什么作用？")
        items = agent.suggest_followups()

        assert items == ["对比这两篇论文的方法", "换一个字段再对比"]
        assert agent.last_question == "HyDE 有什么作用？"
        assert agent.last_turn is turn
        prompt = chat.requests[1]["messages"][1].content
        assert "HyDE 有什么作用？" in prompt
        assert turn.reply in prompt
        assert "仅「RAG 与长上下文」类别" in prompt

    def test_suggestion_call_does_not_pollute_history_or_tokens(self) -> None:
        chat = RecordingChat(text("回答"), ok_json(["把第一篇下载入库"]))
        agent = ChatAgent(chat, ToolRegistry([plain_tool()]))
        before = len(agent.messages)

        turn = agent.say("问一个问题")
        spent = turn.total_tokens
        agent.suggest_followups()

        assert len(agent.messages) == before + 2  # 只多了 user + assistant 两条
        assert turn.total_tokens == spent
        system = chat.requests[1]["messages"][0].content
        assert "追问建议" in system

    def test_reset_clears_last_turn(self) -> None:
        chat = RecordingChat(text("回答"))
        agent = ChatAgent(chat, ToolRegistry([plain_tool()]))
        agent.say("问一个问题")
        agent.reset()
        assert agent.last_turn is None
        assert agent.last_question == ""
        assert agent.suggest_followups() == []

    def test_scope_text_custom_and_all(self) -> None:
        all_agent = ChatAgent(RecordingChat(), ToolRegistry([plain_tool()]))
        assert all_agent.scope_text() == "全库"
        custom = ChatAgent(
            RecordingChat(), ToolRegistry([plain_tool()]), context=ScopeContext(custom="具身智能")
        )
        assert custom.scope_text() == "自定义关键词「具身智能」（仅本次）"


# ---------------------------------------------------------------- REST


class EmptyRegistry:
    def specs(self):  # noqa: ANN201
        return []

    @property
    def names(self) -> list[str]:
        return []


def test_followups_unknown_session_does_not_create_agent() -> None:
    made: list[ChatAgent] = []

    def factory() -> ChatAgent:
        agent = ChatAgent(RecordingChat(), ToolRegistry([]))
        made.append(agent)
        return agent

    c = TestClient(create_app(lambda: EmptyRegistry(), agent_factory=factory))
    body = c.post(f"{BASE}/chat/followups", json={"session_id": "no-such"}).json()
    assert body["ok"] is False
    assert body["suggestions"] == []
    assert "还没有对话记录" in body["message"]
    assert made == [], "查询追问建议不该新建 agent"


def test_followups_agent_without_capability() -> None:
    class PlainAgent:
        def say(self, text: str):  # noqa: ANN201
            return AgentTurn(reply="hi")

        def close(self) -> None:
            pass

    c = TestClient(create_app(lambda: EmptyRegistry(), agent_factory=PlainAgent))
    c.post(f"{BASE}/chat", json={"message": "hi", "session_id": "s"})
    body = c.post(f"{BASE}/chat/followups", json={"session_id": "s"}).json()
    assert body["ok"] is False
    assert "不支持" in body["message"]


def test_followups_end_to_end_after_chat() -> None:
    chat = RecordingChat(text("回答正文"), ok_json(["对比这两篇论文的方法", "换一个字段再对比"]))
    c = TestClient(
        create_app(
            lambda: EmptyRegistry(),
            agent_factory=lambda: ChatAgent(chat, ToolRegistry([])),
        )
    )
    chat_body = c.post(f"{BASE}/chat", json={"message": "问问题", "session_id": "s1"}).json()
    assert chat_body["ok"] is True

    body = c.post(f"{BASE}/chat/followups", json={"session_id": "s1"}).json()
    assert body["ok"] is True
    assert body["suggestions"] == ["对比这两篇论文的方法", "换一个字段再对比"]


def test_followups_model_failure_is_reported_not_raised() -> None:
    chat = RecordingChat(text("回答正文"), ChatRateLimitError("429 限流", status_code=429))
    c = TestClient(
        create_app(
            lambda: EmptyRegistry(),
            agent_factory=lambda: ChatAgent(chat, ToolRegistry([])),
        )
    )
    c.post(f"{BASE}/chat", json={"message": "问问题", "session_id": "s1"})
    resp = c.post(f"{BASE}/chat/followups", json={"session_id": "s1"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["ok"] is False
    assert "模型调用失败" in body["message"]
    assert body["suggestions"] == []


def test_followups_requires_session_id() -> None:
    c = TestClient(create_app(lambda: EmptyRegistry()))
    resp = c.post(f"{BASE}/chat/followups", json={})
    assert resp.status_code == 422


# ---------------------------------------------------------------- 界面


class TestFollowUpUi:
    def test_ui_renders_followup_chips_and_sends_on_click(self) -> None:
        html = (
            Path(__file__).resolve().parents[1]
            / "src/paper_evidence_qa/api/static/index.html"
        ).read_text(encoding="utf-8")
        assert "function makeFollowUps" in html
        assert "function requestFollowUps" in html
        assert "/chat/followups" in html
        assert "reply.suggestions" in html
        # 只给最后一条消息挂建议
        assert "isLast && m.suggestions" in html
        assert "idx===msgs.length-1" in html
        # 点 chip 走同一条 send 路径
        assert "b.onclick=function(){ send(q); }" in html
        assert 'function send(preset)' in html
