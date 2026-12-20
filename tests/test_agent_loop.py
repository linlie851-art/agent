"""对话循环的契约。

守住四件事：
1. **每个 tool_call 都有回音**。少一条，下一次请求会被服务端 400，而且不告诉你少了哪条。
2. **工具失败不崩对话**。模型要能读到错误并换个做法。
3. **预算能止损**。模型反复检索同一个词时不能一直烧。
4. **写操作有人点头**。下载/入库不经过确认就不该落盘。
"""

from __future__ import annotations

import pytest

from paper_evidence_qa.agent.chat_loop import (
    ChatAgent,
    ToolExecution,
    build_agent,
)
from paper_evidence_qa.agent.tools import SYSTEM_PROMPT, Tool, ToolRegistry, ToolResult
from paper_evidence_qa.generation.chat import (
    ChatMessage,
    ChatRateLimitError,
    ChatResult,
    ToolCall,
)


def call(name: str, identifier: str = "c1", **arguments) -> ToolCall:
    import json

    return ToolCall(
        id=identifier, name=name, arguments=arguments, raw_arguments=json.dumps(arguments)
    )


def reply(text: str, *, prompt: int = 0, completion: int = 0) -> ChatResult:
    return ChatResult(
        content=text,
        model="fake",
        finish_reason="stop",
        prompt_tokens=prompt,
        completion_tokens=completion,
    )


def wants(*calls: ToolCall, text: str = "", prompt: int = 0, completion: int = 0) -> ChatResult:
    return ChatResult(
        content=text,
        model="fake",
        finish_reason="tool_calls",
        prompt_tokens=prompt,
        completion_tokens=completion,
        tool_calls=tuple(calls),
    )


class FakeChat:
    """按剧本返回的假模型，并把每次请求原样记下来供断言。"""

    model_name = "fake"

    def __init__(self, *script) -> None:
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
                "tools": list(tools) if tools else None,
                "temperature": temperature,
            }
        )
        if not self._script:
            raise AssertionError("剧本用完了：模型被多调了一次")
        item = self._script.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def recorder(*, fail: bool = False, payload: str = "done"):
    """一个记录调用参数的工具。"""
    calls: list[dict] = []

    def handler(**kwargs):
        calls.append(kwargs)
        if fail:
            raise RuntimeError("磁盘满了")
        return ToolResult(True, payload, {"args": kwargs})

    tool = Tool("work", "干活", {"type": "object", "properties": {"n": {}}}, handler)
    return tool, calls


def agent(script, tools, **options) -> tuple[ChatAgent, FakeChat]:
    chat = FakeChat(*script)
    return ChatAgent(chat, ToolRegistry(tools), **options), chat


def tool_messages(messages) -> list[ChatMessage]:
    return [item for item in messages if item.role == "tool"]


class TestPlainAnswer:
    def test_no_tool_needed_is_one_step(self) -> None:
        tool, _ = recorder()
        instance, chat = agent([reply("你好，我在。")], [tool])

        turn = instance.say("在吗")

        assert turn.reply == "你好，我在。"
        assert turn.stopped == "final"
        assert turn.steps == []
        assert turn.tool_calls == 0
        assert len(chat.requests) == 1

    def test_system_prompt_is_sent_first(self) -> None:
        tool, _ = recorder()
        instance, chat = agent([reply("好")], [tool])

        instance.say("hi")

        assert chat.requests[0]["messages"][0].role == "system"
        assert chat.requests[0]["messages"][0].content == SYSTEM_PROMPT

    def test_empty_input_is_rejected_locally(self) -> None:
        """空白输入不该花一次 API 调用。"""
        tool, _ = recorder()
        instance, chat = agent([reply("好")], [tool])

        with pytest.raises(ValueError):
            instance.say("   ")

        assert chat.requests == []

    def test_tools_are_offered_every_step(self) -> None:
        tool, _ = recorder()
        instance, chat = agent([reply("好")], [tool])

        instance.say("hi")

        assert [spec.name for spec in chat.requests[0]["tools"]] == ["work"]

    def test_temperature_defaults_to_zero(self) -> None:
        """实验要可复现：同一句话不能两次跑出不同流程。"""
        tool, _ = recorder()
        instance, chat = agent([reply("好")], [tool])

        instance.say("hi")

        assert chat.requests[0]["temperature"] == 0.0


class TestToolRoundTrip:
    def test_tool_is_executed_and_result_fed_back(self) -> None:
        tool, calls = recorder(payload="下好了 2 篇")
        instance, chat = agent(
            [wants(call("work", "c1", n=3), text="我去查"), reply("报告：下好了 2 篇")], [tool]
        )

        turn = instance.say("下第 3 篇")

        assert calls == [{"n": 3}]
        assert turn.reply == "报告：下好了 2 篇"
        assert turn.steps[0].text == "我去查"
        assert turn.steps[0].tool_names == ["work"]

        second = chat.requests[1]["messages"]
        assert second[-2].role == "assistant"
        assert second[-2].tool_calls[0].id == "c1"
        assert second[-1].role == "tool"
        assert second[-1].tool_call_id == "c1"
        assert "下好了 2 篇" in second[-1].content

    def test_parallel_calls_all_executed_in_order(self) -> None:
        tool, calls = recorder()
        instance, chat = agent(
            [wants(call("work", "c1", n=1), call("work", "c2", n=2)), reply("ok")], [tool]
        )

        turn = instance.say("都办了")

        assert calls == [{"n": 1}, {"n": 2}]
        assert turn.tool_calls == 2
        ids = [item.tool_call_id for item in tool_messages(chat.requests[1]["messages"])]
        assert ids == ["c1", "c2"]

    def test_every_declared_tool_call_has_a_response(self) -> None:
        """这条守不住，第二轮请求就会被服务端拒绝。"""
        tool, _ = recorder()
        instance, chat = agent(
            [wants(call("work", "a"), call("work", "b"), call("work", "c")), reply("ok")],
            [tool],
        )

        instance.say("三件事")

        for request in chat.requests[1:]:
            declared = [
                item.id
                for message in request["messages"]
                if message.role == "assistant"
                for item in message.tool_calls
            ]
            answered = [item.tool_call_id for item in tool_messages(request["messages"])]
            assert sorted(declared) == sorted(answered)

    def test_assistant_text_alongside_tool_calls_is_kept(self) -> None:
        """模型常常边说边调，这段文字丢了，用户就不知道它在干嘛。"""
        tool, _ = recorder()
        instance, _ = agent(
            [wants(call("work"), text="我先查一下"), reply("好了")], [tool]
        )

        turn = instance.say("查")

        assert turn.steps[0].text == "我先查一下"

    def test_unknown_tool_feeds_error_back_instead_of_crashing(self) -> None:
        tool, _ = recorder()
        instance, chat = agent([wants(call("nope", "c1")), reply("我换个做法")], [tool])

        turn = instance.say("试试")

        assert turn.ok
        assert not turn.steps[0].executions[0].result.ok
        fed = tool_messages(chat.requests[1]["messages"])[-1].content
        assert "nope" in fed and "work" in fed

    def test_tool_exception_feeds_error_back(self) -> None:
        tool, _ = recorder(fail=True)
        instance, chat = agent([wants(call("work", "c1")), reply("失败了，我改")], [tool])

        turn = instance.say("干")

        assert turn.ok
        fed = tool_messages(chat.requests[1]["messages"])[-1].content
        assert "磁盘满了" in fed

    def test_bad_json_arguments_do_not_crash(self) -> None:
        tool, calls = recorder()
        broken = ToolCall("c1", "work", {}, "{oops", parse_error="参数不是合法 JSON")
        instance, chat = agent([wants(broken), reply("重来")], [tool])

        turn = instance.say("干")

        assert calls == []
        assert not turn.steps[0].executions[0].result.ok


class TestBudgets:
    def test_step_limit_forces_a_summary(self) -> None:
        tool, _ = recorder()
        script = [wants(call("work", "c1"))] * 2 + [reply("总结：啥也没干成")]
        instance, chat = agent(script, [tool], max_steps=2)

        turn = instance.say("一直查")

        assert turn.stopped == "max_steps"
        assert turn.ok
        assert "总结" in turn.reply
        assert "不够" not in turn.reply or "不完整" in turn.reply
        # 最后一次请求不带工具，逼它只能说话
        assert chat.requests[-1]["tools"] is None

    def test_summary_request_does_not_pollute_history(self) -> None:
        """强制总结的"系统提示"是临时的，不该留在下一轮对话里。"""
        tool, _ = recorder()
        script = [wants(call("work", "c1")), reply("总结"), reply("第二轮")]
        instance, chat = agent(script, [tool], max_steps=1)

        instance.say("第一轮")
        instance.say("第二轮")

        contents = [item.content for item in chat.requests[-1]["messages"]]
        assert not any("预算已经用完" in text for text in contents)

    def test_tool_call_limit_blocks_the_next_round(self) -> None:
        """预算用完时不再请求模型——省一次 token，也省一次"它还想要"的纠缠。"""
        tool, calls = recorder()
        script = [wants(call("work", "c1")), reply("总结")]
        instance, chat = agent(script, [tool], max_tool_calls=1)

        turn = instance.say("一直干")

        assert turn.stopped == "max_tool_calls"
        assert calls == [{}]
        assert len(chat.requests) == 2  # 第一次请求 + 强制总结
        assert chat.requests[-1]["tools"] is None

    def test_overflow_within_one_round_still_answers_the_call(self) -> None:
        """一步里并行 3 个调用、预算只剩 1 次：没执行的那两个也必须回一条。

        跳过不回音，下一次请求会因为 tool_call_id 对不上被服务端 400。
        """
        tool, calls = recorder()
        script = [
            wants(call("work", "c1"), call("work", "c2"), call("work", "c3")),
            reply("总结"),
        ]
        instance, chat = agent(script, [tool], max_tool_calls=1)

        turn = instance.say("三件事一起办")

        assert calls == [{}]
        assert turn.stopped == "max_tool_calls"
        answered = [item.tool_call_id for item in tool_messages(chat.requests[-1]["messages"])]
        assert answered == ["c1", "c2", "c3"]
        assert "预算" in tool_messages(chat.requests[-1]["messages"])[1].content

    def test_token_budget_stops_before_next_request(self) -> None:
        tool, _ = recorder()
        script = [
            wants(call("work", "c1"), prompt=800, completion=300),
            reply("总结"),
        ]
        instance, chat = agent(script, [tool], max_total_tokens=1000)

        turn = instance.say("烧钱")

        assert turn.stopped == "token_budget"
        assert chat.requests[-1]["tools"] is None

    def test_token_totals_are_reported(self) -> None:
        tool, _ = recorder()
        script = [
            wants(call("work", "c1"), prompt=100, completion=10),
            reply("好", prompt=200, completion=20),
        ]
        instance, _ = agent(script, [tool])

        turn = instance.say("算账")

        assert turn.prompt_tokens == 300
        assert turn.completion_tokens == 30


class TestConfirmationGate:
    def test_unconfirmed_write_is_not_executed(self) -> None:
        tool, calls = recorder()
        asked: list[str] = []

        def deny(item: ToolCall) -> bool:
            asked.append(item.name)
            return False

        instance, chat = agent(
            [wants(call("work", "c1")), reply("那我先不下")],
            [tool],
            confirm=deny,
            gated_tools=("work",),
        )

        turn = instance.say("下 3 篇")

        assert asked == ["work"]
        assert calls == []
        execution = turn.steps[0].executions[0]
        assert execution.blocked
        assert "取消" in tool_messages(chat.requests[1]["messages"])[-1].content

    def test_confirmed_write_runs(self) -> None:
        tool, calls = recorder()
        instance, _ = agent(
            [wants(call("work", "c1", n=1)), reply("好了")],
            [tool],
            confirm=lambda item: True,
            gated_tools=("work",),
        )

        instance.say("下")

        assert calls == [{"n": 1}]

    def test_ungated_tool_never_asks(self) -> None:
        tool, calls = recorder()
        asked: list[str] = []
        instance, _ = agent(
            [wants(call("work", "c1")), reply("好了")],
            [tool],
            confirm=lambda item: asked.append(item.name) or False,
            gated_tools=(),
        )

        instance.say("查")

        assert asked == []
        assert calls == [{}]

    def test_read_tools_are_not_gated_by_default(self) -> None:
        """默认门只拦下载和入库，查库/检索不该每次都弹确认。"""
        tool, calls = recorder()
        instance, _ = agent(
            [wants(call("work", "c1")), reply("好了")],
            [tool],
            confirm=lambda item: False,
        )

        instance.say("查")

        assert calls == [{}]


class TestHistory:
    def test_second_turn_sees_first_turn(self) -> None:
        tool, _ = recorder()
        script = [reply("查到 20 篇"), reply("第 7 篇是 Chunking")]
        instance, chat = agent(script, [tool])

        instance.say("找几篇论文")
        instance.say("那第 7 篇讲什么")

        history = chat.requests[1]["messages"]
        assert [item.role for item in history] == ["system", "user", "assistant", "user"]
        assert history[1].content == "找几篇论文"
        assert history[2].content == "查到 20 篇"

    def test_reset_keeps_system_prompt_only(self) -> None:
        tool, _ = recorder()
        instance, chat = agent([reply("一"), reply("二")], [tool])

        instance.say("第一句")
        instance.reset()
        instance.say("第二句")

        assert [item.role for item in chat.requests[1]["messages"]] == ["system", "user"]

    def test_long_history_is_cut_at_a_user_boundary(self) -> None:
        """从中间切会切散 assistant(tool_calls) 与 tool 配对，下一次请求直接非法。"""
        tool, _ = recorder()
        script = [
            wants(call("work", "c1")), reply("第一轮完"),
            reply("第二轮"),
        ]
        instance, chat = agent(script, [tool], history_limit=4)

        instance.say("第一轮")
        instance.say("第二轮")

        sent = chat.requests[1]["messages"]
        assert len(sent) <= 4
        assert sent[0].role == "system"
        assert sent[1].role == "user"

    def test_history_view_is_read_only_copy(self) -> None:
        tool, _ = recorder()
        instance, _ = agent([reply("好")], [tool])

        instance.say("hi")

        with pytest.raises(TypeError):
            instance.messages[0] = None  # type: ignore[index]


class TestModelFailure:
    def test_rate_limit_does_not_raise(self) -> None:
        tool, _ = recorder()
        instance, _ = agent([ChatRateLimitError("429 太频繁", status_code=429)], [tool])

        turn = instance.say("hi")

        assert not turn.ok
        assert turn.stopped == "model_error"
        assert "429" in turn.reply

    def test_failed_summary_degrades_gracefully(self) -> None:
        tool, _ = recorder()
        script = [wants(call("work", "c1")), ChatRateLimitError("429")]
        instance, _ = agent(script, [tool], max_steps=1)

        turn = instance.say("hi")

        assert turn.stopped == "model_error"
        assert "429" in turn.reply


class TestTrace:
    def test_trace_records_both_directions(self) -> None:
        tool, _ = recorder(payload="成功下 2 篇")
        lines: list[str] = []
        instance, _ = agent(
            [wants(call("work", "c1", n=2)), reply("好了")], [tool], trace=lines.append
        )

        instance.say("下 2 篇")

        assert any(line.startswith("→ work") for line in lines)
        assert any("成功下 2 篇" in line for line in lines)

    def test_turn_trace_lines_include_failures(self) -> None:
        tool, _ = recorder(fail=True)
        instance, _ = agent([wants(call("work", "c1")), reply("失败")], [tool])

        turn = instance.say("干")

        assert any("✗ work" in line for line in turn.trace_lines())

    def test_stop_note_is_empty_on_success(self) -> None:
        tool, _ = recorder()
        instance, _ = agent(
            [wants(call("work", "c1")), reply("好了")],
            [tool],
        )

        turn = instance.say("干")

        assert turn.stop_note == ""


class TestBuildAgent:
    def test_explicit_chat_is_used_without_env(self, tmp_path, monkeypatch) -> None:
        """没配密钥时不该因为 --help 或测试而炸。"""
        monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
        tool, _ = recorder()
        chat = FakeChat(reply("好"))

        built = build_agent(None, chat=chat, tools=[tool])  # type: ignore[arg-type]

        assert built.tool_names == ["work"]

    def test_default_tools_need_a_context(self, tmp_path) -> None:
        from paper_evidence_qa.agent.tools import ToolContext

        ctx = ToolContext(tmp_path / "kb.sqlite3", notify=lambda message: None)
        try:
            built = build_agent(ctx, chat=FakeChat(reply("好")))
        finally:
            ctx.close()

        assert set(built.tool_names) == {
            "library_status",
            "search_papers",
            "download_papers",
            "ingest_papers",
            "ask_library",
            "compare_papers",
        }
