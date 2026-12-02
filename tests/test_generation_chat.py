"""LLM 客户端测试（M8-1）。

全程离线：用 ``httpx.MockTransport`` 注入假传输层，请求真的走一遍 httpx 的
编码与解码，但不离开本机。这样"发了什么请求"是可断言的，而不只是"函数被调用了"。
"""

from __future__ import annotations

import json

import httpx
import pytest

from paper_evidence_qa.generation.chat import (
    ChatAuthError,
    ChatMessage,
    ChatRateLimitError,
    ChatResponseError,
    ChatServerError,
    ChatTimeoutError,
    DeepSeekChat,
    resolve_api_key,
)

API_URL = "https://api.deepseek.com/chat/completions"


def _ok_payload(content: str = '{"answerable": true}') -> dict:
    return {
        "id": "chatcmpl-test",
        "object": "chat.completion",
        "model": "deepseek-chat",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 120, "completion_tokens": 30, "total_tokens": 150},
    }


def _client(
    handler,
) -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(handler))


def _chat(client: httpx.Client, **kwargs) -> DeepSeekChat:
    return DeepSeekChat(api_key="sk-test-not-real", client=client, **kwargs)


class TestApiKeyResolution:
    def test_reads_from_env(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-from-env")
        assert resolve_api_key() == "sk-from-env"

    def test_missing_key_raises_before_any_request(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """缺密钥必须当场失败。

        若等到发请求才报 401，报错信息是上游给的英文，用户会以为是网络问题。
        """
        monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
        with pytest.raises(ValueError, match="DEEPSEEK_API_KEY"):
            resolve_api_key()

    def test_blank_key_treated_as_missing(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("DEEPSEEK_API_KEY", "   ")
        with pytest.raises(ValueError, match="DEEPSEEK_API_KEY"):
            resolve_api_key()


class TestRequestShape:
    def test_posts_to_chat_completions(self) -> None:
        seen: list[httpx.Request] = []

        def handler(request: httpx.Request) -> httpx.Response:
            seen.append(request)
            return httpx.Response(200, json=_ok_payload())

        chat = _chat(_client(handler))
        chat.complete([ChatMessage(role="user", content="你好")])

        assert str(seen[0].url) == API_URL
        assert seen[0].method == "POST"

    def test_sends_bearer_token(self) -> None:
        seen: list[httpx.Request] = []

        def handler(request: httpx.Request) -> httpx.Response:
            seen.append(request)
            return httpx.Response(200, json=_ok_payload())

        _chat(_client(handler)).complete([ChatMessage(role="user", content="q")])

        assert seen[0].headers["authorization"] == "Bearer sk-test-not-real"

    def test_payload_carries_model_and_messages(self) -> None:
        seen: list[httpx.Request] = []

        def handler(request: httpx.Request) -> httpx.Response:
            seen.append(request)
            return httpx.Response(200, json=_ok_payload())

        _chat(_client(handler)).complete(
            [
                ChatMessage(role="system", content="只输出 JSON"),
                ChatMessage(role="user", content="问题"),
            ],
            temperature=0.0,
        )

        body = json.loads(seen[0].content)
        assert body["model"] == "deepseek-chat"
        assert body["temperature"] == 0.0
        assert body["messages"] == [
            {"role": "system", "content": "只输出 JSON"},
            {"role": "user", "content": "问题"},
        ]

    def test_json_mode_sets_response_format(self) -> None:
        seen: list[httpx.Request] = []

        def handler(request: httpx.Request) -> httpx.Response:
            seen.append(request)
            return httpx.Response(200, json=_ok_payload())

        _chat(_client(handler)).complete(
            [ChatMessage(role="user", content="q")], json_mode=True
        )

        assert json.loads(seen[0].content)["response_format"] == {
            "type": "json_object"
        }

    def test_json_mode_off_by_default(self) -> None:
        """不开 json_mode 时不能带这个字段：部分兼容服务见到它就报 400。"""
        seen: list[httpx.Request] = []

        def handler(request: httpx.Request) -> httpx.Response:
            seen.append(request)
            return httpx.Response(200, json=_ok_payload())

        _chat(_client(handler)).complete([ChatMessage(role="user", content="q")])

        assert "response_format" not in json.loads(seen[0].content)


class TestResponseParsing:
    def test_returns_content(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, json=_ok_payload('{"a": 1}'))

        result = _chat(_client(handler)).complete(
            [ChatMessage(role="user", content="q")]
        )
        assert result.content == '{"a": 1}'

    def test_returns_usage_for_cost_tracking(self) -> None:
        """M11 要报"每次问答花了多少 token"，这里不记就永远拿不回来。"""

        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, json=_ok_payload())

        result = _chat(_client(handler)).complete(
            [ChatMessage(role="user", content="q")]
        )
        assert result.prompt_tokens == 120
        assert result.completion_tokens == 30

    def test_records_finish_reason(self) -> None:
        """finish_reason=length 说明被截断，答案不完整，上层要能看出来。"""

        def handler(request: httpx.Request) -> httpx.Response:
            payload = _ok_payload()
            payload["choices"][0]["finish_reason"] = "length"
            return httpx.Response(200, json=payload)

        result = _chat(_client(handler)).complete(
            [ChatMessage(role="user", content="q")]
        )
        assert result.finish_reason == "length"

    def test_empty_choices_raises(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, json={"choices": []})

        with pytest.raises(ChatResponseError):
            _chat(_client(handler)).complete([ChatMessage(role="user", content="q")])

    def test_null_content_raises(self) -> None:
        """推理模型的 content 可能是 null（全部内容在 reasoning 里），不能当空串用。"""

        def handler(request: httpx.Request) -> httpx.Response:
            payload = _ok_payload()
            payload["choices"][0]["message"]["content"] = None
            return httpx.Response(200, json=payload)

        with pytest.raises(ChatResponseError):
            _chat(_client(handler)).complete([ChatMessage(role="user", content="q")])

    def test_non_json_body_raises(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, text="<html>upstream proxy</html>")

        with pytest.raises(ChatResponseError):
            _chat(_client(handler)).complete([ChatMessage(role="user", content="q")])


class TestErrorClassification:
    """错误必须分类：M9 的重试策略取决于"该不该重试"，一句"调用失败"没用。"""

    def _raise_for(self, status_code: int, error_cls: type[Exception]) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(status_code, json={"error": {"message": "boom"}})

        with pytest.raises(error_cls):
            _chat(_client(handler)).complete([ChatMessage(role="user", content="q")])

    def test_401_is_auth_error(self) -> None:
        self._raise_for(401, ChatAuthError)

    def test_403_is_auth_error(self) -> None:
        self._raise_for(403, ChatAuthError)

    def test_429_is_rate_limit(self) -> None:
        self._raise_for(429, ChatRateLimitError)

    def test_500_is_server_error(self) -> None:
        self._raise_for(500, ChatServerError)

    def test_timeout_is_timeout_error(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            raise httpx.ReadTimeout("read timed out")

        with pytest.raises(ChatTimeoutError):
            _chat(_client(handler)).complete([ChatMessage(role="user", content="q")])

    def test_network_error_is_server_error(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            raise httpx.ConnectError("connection refused")

        with pytest.raises(ChatServerError):
            _chat(_client(handler)).complete([ChatMessage(role="user", content="q")])


class TestSecretHygiene:
    def test_error_message_never_contains_api_key(self) -> None:
        """异常信息会被打进日志、写进任务状态，密钥一个字符都不能进去。"""

        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(401, json={"error": {"message": "invalid key"}})

        with pytest.raises(ChatAuthError) as excinfo:
            _chat(_client(handler)).complete([ChatMessage(role="user", content="q")])

        assert "sk-test-not-real" not in str(excinfo.value)
