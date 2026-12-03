"""工具调用（function calling）的传输层契约。

实测依据（2026-12-03 对 `deepseek-chat` 探针）：
- 一次可以返回多个 ``tool_calls``（并行调用），``finish_reason="tool_calls"``；
- ``function.arguments`` 是 **JSON 字符串**，不是对象，得自己解析；
- 模型直接调工具时不保证给话术，``content`` 可能是 null。

这三点都与纯文本生成不同，所以单独立一个文件，不要把断言混进 M8 的用例里。
"""

from __future__ import annotations

import json

import httpx
import pytest

from paper_evidence_qa.generation.chat import (
    ChatMessage,
    ChatResponseError,
    DeepSeekChat,
    ToolCall,
    ToolSpec,
)

API_URL = "https://api.deepseek.com/chat/completions"


def _tool_payload(tool_calls: list[dict], content: str | None = None) -> dict:
    """模仿真实返回：有 tool_calls 时 content 常为 null。"""
    return {
        "id": "chatcmpl-test",
        "object": "chat.completion",
        "model": "deepseek-flash",
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": content,
                    "tool_calls": tool_calls,
                },
                "finish_reason": "tool_calls",
            }
        ],
        "usage": {"prompt_tokens": 400, "completion_tokens": 80, "total_tokens": 480},
    }


def _text_payload(content: str = "好的") -> dict:
    """工具调用之后的普通文本返回（模型不再调工具）。"""
    payload = _tool_payload([], content=content)
    payload["choices"][0]["finish_reason"] = "stop"
    payload["choices"][0]["message"].pop("tool_calls")
    return payload


def _call(call_id: str, name: str, arguments: str) -> dict:
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": arguments},
    }


def _chat(handler) -> DeepSeekChat:
    return DeepSeekChat(
        "sk-test", client=httpx.Client(transport=httpx.MockTransport(handler))
    )


WEATHER = ToolSpec(
    name="library_status",
    description="查看本地知识库有多少论文",
    parameters={"type": "object", "properties": {}},
)


class TestParsingToolCalls:
    def test_single_call_is_parsed(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                json=_tool_payload([_call("call_1", "library_status", "{}")]),
            )

        with _chat(handler) as chat:
            result = chat.complete([ChatMessage("user", "库里有多少篇")], tools=[WEATHER])

        assert len(result.tool_calls) == 1
        assert result.tool_calls[0].name == "library_status"
        assert result.tool_calls[0].id == "call_1"
        assert result.tool_calls[0].arguments == {}

    def test_parallel_calls_are_all_kept_in_order(self) -> None:
        """实测模型会一次调两个，丢掉一个就等于少干活一半。"""
        calls = [
            _call("call_a", "library_status", "{}"),
            _call("call_b", "search_papers", '{"query": "chunk size", "limit": 20}'),
        ]

        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, json=_tool_payload(calls))

        with _chat(handler) as chat:
            result = chat.complete([ChatMessage("user", "查库并检索")], tools=[WEATHER])

        assert [c.name for c in result.tool_calls] == ["library_status", "search_papers"]
        assert result.tool_calls[1].arguments == {"query": "chunk size", "limit": 20}

    def test_arguments_string_is_decoded_into_dict(self) -> None:
        """`arguments` 是 JSON 字符串。不解析就会被当成字符串塞给 handler。"""
        call = _call("call_1", "search_papers", '{"query":"rag","limit":5}')

        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, json=_tool_payload([call]))

        with _chat(handler) as chat:
            result = chat.complete([ChatMessage("user", "x")], tools=[WEATHER])

        assert isinstance(result.tool_calls[0].arguments, dict)
        assert result.tool_calls[0].arguments["query"] == "rag"

    def test_invalid_argument_json_does_not_raise(self) -> None:
        """模型偶尔吐出坏 JSON。这里抛错会让整轮报废，交给上层回灌一句"参数不合法"。"""
        call = _call("call_1", "search_papers", '{"query": "rag",')  # 少一个括号

        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, json=_tool_payload([call]))

        with _chat(handler) as chat:
            result = chat.complete([ChatMessage("user", "x")], tools=[WEATHER])

        parsed = result.tool_calls[0]
        assert parsed.arguments == {}
        assert parsed.parse_error is not None
        assert "{" in parsed.raw_arguments  # 原文留着，报错时能说清是什么

    def test_null_content_is_ok_when_tools_called(self) -> None:
        """模型直接调工具不说话时 content 为 null。按 M8 的严格校验会误判成失败。"""

        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200, json=_tool_payload([_call("call_1", "library_status", "{}")])
            )

        with _chat(handler) as chat:
            result = chat.complete([ChatMessage("user", "x")], tools=[WEATHER])

        assert result.content == ""
        assert result.finish_reason == "tool_calls"

    def test_null_content_still_raises_without_tools(self) -> None:
        """没有工具时 content 为空仍是错误——这条是 M8 的既有不变式，别改坏。"""

        def handler(request: httpx.Request) -> httpx.Response:
            payload = _tool_payload([], content=None)
            payload["choices"][0]["finish_reason"] = "stop"
            return httpx.Response(200, json=payload)

        with _chat(handler) as chat:
            with pytest.raises(ChatResponseError):
                chat.complete([ChatMessage("user", "x")])


class TestRequestShape:
    def test_tools_are_sent_in_openai_shape(self) -> None:
        seen: dict = {}

        def handler(request: httpx.Request) -> httpx.Response:
            seen.update(json.loads(request.content))
            return httpx.Response(200, json=_text_payload())

        with _chat(handler) as chat:
            chat.complete([ChatMessage("user", "x")], tools=[WEATHER])

        assert seen["tools"] == [
            {
                "type": "function",
                "function": {
                    "name": "library_status",
                    "description": "查看本地知识库有多少论文",
                    "parameters": {"type": "object", "properties": {}},
                },
            }
        ]

    def test_no_tools_key_when_none(self) -> None:
        """不给工具时不要发空数组：部分兼容层会因此进入工具模式。"""
        seen: dict = {}

        def handler(request: httpx.Request) -> httpx.Response:
            seen.update(json.loads(request.content))
            return httpx.Response(
                200, json={**_tool_payload([]), "choices": [
                    {"index": 0, "message": {"role": "assistant", "content": "好"},
                     "finish_reason": "stop"}
                ]}
            )

        with _chat(handler) as chat:
            chat.complete([ChatMessage("user", "x")])

        assert "tools" not in seen

    def test_assistant_tool_calls_are_echoed_back_verbatim(self) -> None:
        """回灌时必须把 tool_calls 原样带上，否则服务端认不出这是哪次请求的延续。"""
        seen: dict = {}

        def handler(request: httpx.Request) -> httpx.Response:
            seen.update(json.loads(request.content))
            return httpx.Response(200, json=_text_payload())

        history = [
            ChatMessage("user", "查库"),
            ChatMessage(
                "assistant",
                "",
                tool_calls=(ToolCall("call_1", "library_status", {}, "{}"),),
            ),
            ChatMessage("tool", '{"papers": 18}', tool_call_id="call_1"),
        ]

        with _chat(handler) as chat:
            chat.complete(history, tools=[WEATHER])

        sent = seen["messages"]
        assert sent[1]["tool_calls"][0]["id"] == "call_1"
        assert sent[1]["tool_calls"][0]["function"]["arguments"] == "{}"
        assert sent[2]["tool_call_id"] == "call_1"
        assert sent[2]["role"] == "tool"

    def test_arguments_are_reencoded_when_raw_missing(self) -> None:
        """手工构造的 ToolCall 没有 raw 时，序列化要从 dict 现编码。"""
        seen: dict = {}

        def handler(request: httpx.Request) -> httpx.Response:
            seen.update(json.loads(request.content))
            return httpx.Response(200, json=_text_payload())

        history = [
            ChatMessage(
                "assistant",
                "",
                tool_calls=(ToolCall("call_1", "search_papers", {"query": "rag"}, ""),),
            ),
        ]

        with _chat(handler) as chat:
            chat.complete(history, tools=[WEATHER])

        raw = seen["messages"][0]["tool_calls"][0]["function"]["arguments"]
        assert json.loads(raw) == {"query": "rag"}
