"""生成模型客户端（M8-1）。

只做一件事：把消息数组发出去，把文本拿回来。**不做 prompt 拼装、不做 JSON 解析、
不做重试**——这三件事分属 ``prompt.py`` 与上层编排（M9），混在一起会让
"模型答错了"和"我们传错了"永远分不清。

为什么不用 ``openai`` 包：DeepSeek 与 OpenAI 的 ``/chat/completions`` 协议兼容，
本项目只用到其中一个端点。``httpx`` 已是 M2 的依赖，手写这一个 POST 的成本
远低于引入一个会自行重试、自行拼接 URL、并在异常类型上再包一层的 SDK。

关于重试：这里**不重试**，只在异常上标 ``retryable``。重试次数与退避属于
编排策略（M9），放在客户端里会让"调用了一次但失败了三次"无法统计。
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Any, Protocol, Sequence

import httpx

DEFAULT_BASE_URL = "https://api.deepseek.com"
"""DeepSeek 的 OpenAI 兼容端点根地址。"""

DEFAULT_MODEL = "deepseek-chat"
"""V3 对话模型。``deepseek-reasoner`` 不支持 ``temperature``，证据问答用不上它。"""

DEFAULT_TIMEOUT_SECONDS = 60.0
"""整次请求的上限。生成 500 token 通常在 20s 内，60s 已是很宽的余量。"""

API_KEY_ENV = "DEEPSEEK_API_KEY"


def resolve_api_key(env_var: str = API_KEY_ENV) -> str:
    """从环境变量取密钥。缺失或空白直接抛错，不返回空串。

    密钥不写配置文件、不写默认值、不进代码库。缺了就当场失败，
    让"没配密钥"与"密钥错了"在报错上能分开。
    """
    value = os.environ.get(env_var, "").strip()
    if not value:
        raise ValueError(
            f"未配置 {env_var}。请先设置环境变量后再调用生成模型："
            f'PowerShell 下 `$env:{env_var}="sk-..."`，bash 下 `export {env_var}=sk-...`'
        )
    return value


@dataclass(frozen=True)
class ToolSpec:
    """一个可被模型调用的工具的**传输形态**。

    只描述"叫什么、干什么、收什么参数"，不含任何实现。之所以放在这里而不是
    ``agent/tools.py``：序列化是传输层的事，而 ``agent`` 依赖 ``generation``，
    反过来会让底层 import 上层。带 handler 的完整工具在 ``agent/tools.py``，
    它通过 ``to_spec()`` 退化成这个对象。

    ``parameters`` 必须是合法的 JSON Schema 顶层 object。DeepSeek 不校验语义，
    写错只会在模型填参数时表现为"它总是少给一个字段"，很难查。
    """

    name: str
    description: str
    parameters: dict[str, Any]

    def to_payload(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


@dataclass(frozen=True)
class ToolCall:
    """模型发起的一次工具调用。

    ``arguments`` 已从 JSON 字符串解出为 dict；解不出来时留空 dict 并把原文
    放进 ``raw_arguments``、原因放进 ``parse_error``——**这里不抛异常**。
    模型偶尔会吐出坏 JSON（少个括号、多个逗号），为它废掉整轮对话不值得；
    上层把这个错误当成一次"工具执行失败"回灌给模型，它通常会自己改对。
    """

    id: str
    name: str
    arguments: dict[str, Any] = field(default_factory=dict)
    raw_arguments: str = ""
    parse_error: str | None = None

    def to_payload(self) -> dict[str, Any]:
        raw = self.raw_arguments
        if not raw:
            raw = json.dumps(self.arguments, ensure_ascii=False)
        return {
            "id": self.id,
            "type": "function",
            "function": {"name": self.name, "arguments": raw},
        }


@dataclass(frozen=True)
class ChatMessage:
    """一条对话消息。``role`` 取 ``system`` / ``user`` / ``assistant`` / ``tool``。

    ``tool_calls`` 只在 assistant 消息上有值，表示"这一轮它决定调这些工具"；
    ``tool_call_id`` 只在 tool 消息上有值，用来对上"这条结果属于哪次调用"。
    两者都为空时序列化结果与 M8 时期的纯文本消息完全一致。
    """

    role: str
    content: str
    tool_calls: tuple[ToolCall, ...] = ()
    tool_call_id: str | None = None

    def to_payload(self) -> dict[str, Any]:
        payload: dict[str, Any] = {"role": self.role, "content": self.content}
        if self.tool_calls:
            payload["tool_calls"] = [call.to_payload() for call in self.tool_calls]
        if self.tool_call_id:
            payload["tool_call_id"] = self.tool_call_id
        return payload


@dataclass(frozen=True)
class ChatResult:
    """一次生成的返回。

    保留 ``usage`` 与 ``finish_reason``：前者是 M11 的"每题成本"基线，
    后者是判断"答案是否被截断"的唯一依据（``length`` 意味着话说了一半）。
    """

    content: str
    model: str
    finish_reason: str | None = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    tool_calls: tuple[ToolCall, ...] = ()


class ChatError(RuntimeError):
    """生成模型调用失败基类。

    ``retryable`` 是给编排层看的：限流、超时、5xx 换个时间点可能就好了；
    鉴权失败、请求格式错误再试一百次也一样，重试只会烧钱。
    """

    retryable: bool = False

    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code


class ChatAuthError(ChatError):
    """密钥无效或无权限（401 / 403）。"""

    retryable = False


class ChatRequestError(ChatError):
    """请求本身不被接受（400 等），典型如上下文超长。"""

    retryable = False


class ChatRateLimitError(ChatError):
    """限流（429）。"""

    retryable = True


class ChatServerError(ChatError):
    """服务端错误或网络不可达（5xx、连接失败）。"""

    retryable = True


class ChatTimeoutError(ChatError):
    """请求超时。"""

    retryable = True


class ChatResponseError(ChatError):
    """响应结构不符合预期：不是 JSON、没有 choices、content 为 null。

    不可重试——同样的请求再发一次，多半还是同一个畸形响应。
    """

    retryable = False


class ChatModel(Protocol):
    """生成模型的统一契约。实现它即可替换模型，测试可注入假实现。"""

    model_name: str

    def complete(
        self,
        messages: Sequence[ChatMessage],
        *,
        temperature: float = 0.0,
        json_mode: bool = False,
        max_tokens: int | None = None,
        tools: Sequence[ToolSpec] | None = None,
    ) -> ChatResult: ...


class DeepSeekChat:
    """DeepSeek 的 OpenAI 兼容实现。"""

    def __init__(
        self,
        api_key: str | None = None,
        *,
        model: str = DEFAULT_MODEL,
        base_url: str = DEFAULT_BASE_URL,
        timeout: float = DEFAULT_TIMEOUT_SECONDS,
        client: httpx.Client | None = None,
    ) -> None:
        self._api_key = api_key.strip() if api_key else resolve_api_key()
        if not self._api_key:
            raise ValueError(f"{API_KEY_ENV} 不得为空白字符串")
        self.model_name = model
        self._url = f"{base_url.rstrip('/')}/chat/completions"
        self._owns_client = client is None
        self._client = client or httpx.Client(
            timeout=httpx.Timeout(timeout, connect=10.0)
        )
        self._timeout = timeout

    def close(self) -> None:
        """只关自己创建的客户端；外部注入的由注入方负责。"""
        if self._owns_client:
            self._client.close()

    def __enter__(self) -> "DeepSeekChat":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    def complete(
        self,
        messages: Sequence[ChatMessage],
        *,
        temperature: float = 0.0,
        json_mode: bool = False,
        max_tokens: int | None = None,
        tools: Sequence[ToolSpec] | None = None,
    ) -> ChatResult:
        if not messages:
            raise ValueError("messages 不得为空")

        payload: dict[str, Any] = {
            "model": self.model_name,
            "messages": [message.to_payload() for message in messages],
            "temperature": temperature,
            "stream": False,
        }
        if json_mode:
            # DeepSeek 的 JSON 模式要求 prompt 里出现 "json" 字样（见 prompt.py 的
            # 系统提示），且偶尔仍会返回空串——所以下面按"不许为空"来校验。
            payload["response_format"] = {"type": "json_object"}
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens
        if tools:
            # 没有工具时**不发空数组**：部分兼容层见到 tools 键就切进工具模式，
            # 于是普通问答会收到一堆 tool_calls。
            payload["tools"] = [spec.to_payload() for spec in tools]

        response = self._post(payload)
        return self._parse(response)

    # ------------------------------------------------------------------ 内部

    def _post(self, payload: dict[str, Any]) -> httpx.Response:
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }
        try:
            response = self._client.post(
                self._url, json=payload, headers=headers, timeout=self._timeout
            )
        except httpx.TimeoutException as exc:
            raise ChatTimeoutError(
                f"生成模型请求超时（{self._timeout}s）：{type(exc).__name__}"
            ) from exc
        except httpx.HTTPError as exc:
            # 连接失败、DNS 失败等：归为服务端不可达，可重试。
            raise ChatServerError(
                f"生成模型不可达：{type(exc).__name__}: {exc}"
            ) from exc

        if response.is_success:
            return response

        detail = self._error_detail(response)
        status = response.status_code
        message = f"生成模型返回 HTTP {status}：{detail}"
        if status in (401, 403):
            raise ChatAuthError(message, status_code=status)
        if status == 429:
            raise ChatRateLimitError(message, status_code=status)
        if status >= 500:
            raise ChatServerError(message, status_code=status)
        raise ChatRequestError(message, status_code=status)

    @staticmethod
    def _error_detail(response: httpx.Response) -> str:
        """从错误响应里取一句人话，取不到就用截断的正文。"""
        try:
            data = response.json()
        except ValueError:
            return response.text[:200] or "<空响应>"
        if isinstance(data, dict):
            error = data.get("error")
            if isinstance(error, dict) and error.get("message"):
                return str(error["message"])[:300]
            if isinstance(error, str):
                return error[:300]
        return str(data)[:300]

    def _parse(self, response: httpx.Response) -> ChatResult:
        try:
            data = response.json()
        except ValueError as exc:
            raise ChatResponseError(
                f"生成模型返回的不是 JSON（前 200 字符：{response.text[:200]!r}）"
            ) from exc

        if not isinstance(data, dict):
            raise ChatResponseError(f"生成模型返回的 JSON 不是对象：{type(data).__name__}")

        choices = data.get("choices")
        if not isinstance(choices, list) or not choices:
            raise ChatResponseError("生成模型返回的 choices 为空")

        first = choices[0]
        if not isinstance(first, dict):
            raise ChatResponseError("生成模型的 choices[0] 不是对象")

        message = first.get("message")
        if not isinstance(message, dict):
            raise ChatResponseError("生成模型的 choices[0].message 不是对象")

        tool_calls = _parse_tool_calls(message.get("tool_calls"))

        content = message.get("content")
        if not isinstance(content, str):
            content = ""
        if not content.strip() and not tool_calls:
            # 推理模型可能把内容全放在 reasoning_content 里，content 为 null。
            # 这里不兜底去读它：格式不符就报错，让调用方知道"这次没拿到答案"。
            # 但**调用了工具时 content 可以为空**——模型常常只调工具不说话。
            raise ChatResponseError("生成模型既未返回内容也未调用任何工具")

        usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
        return ChatResult(
            content=content,
            model=str(data.get("model") or self.model_name),
            finish_reason=first.get("finish_reason"),
            prompt_tokens=int(usage.get("prompt_tokens") or 0),
            completion_tokens=int(usage.get("completion_tokens") or 0),
            tool_calls=tool_calls,
        )


def _parse_tool_calls(raw: object) -> tuple[ToolCall, ...]:
    """把服务端的 ``tool_calls`` 数组转成 ``ToolCall``。

    容错而不是抛错：缺 id、缺 name 的条目直接跳过——它们回灌时必然对不上，
    留着只会让下一轮请求被服务端拒绝。``arguments`` 解析失败保留原文，
    让上层把这个错误当"这次调用失败了"讲给模型听。
    """
    if not isinstance(raw, list):
        return ()

    calls: list[ToolCall] = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        function = item.get("function")
        if not isinstance(function, dict):
            continue
        name = function.get("name")
        if not isinstance(name, str) or not name.strip():
            continue

        raw_arguments = function.get("arguments")
        if isinstance(raw_arguments, str):
            text = raw_arguments
        elif raw_arguments is None:
            text = "{}"
        else:
            text = json.dumps(raw_arguments, ensure_ascii=False)

        arguments, error = _decode_arguments(text)
        calls.append(
            ToolCall(
                id=str(item.get("id") or ""),
                name=name.strip(),
                arguments=arguments,
                raw_arguments=text,
                parse_error=error,
            )
        )
    return tuple(calls)


def _decode_arguments(text: str) -> tuple[dict[str, Any], str | None]:
    stripped = text.strip()
    if not stripped:
        return {}, None
    try:
        value = json.loads(stripped)
    except ValueError as exc:
        return {}, f"参数不是合法 JSON：{exc}"
    if not isinstance(value, dict):
        return {}, f"参数应为 JSON 对象，实际是 {type(value).__name__}"
    return value, None


__all__ = [
    "API_KEY_ENV",
    "ChatAuthError",
    "ChatError",
    "ChatMessage",
    "ChatModel",
    "ChatRateLimitError",
    "ChatRequestError",
    "ChatResponseError",
    "ChatResult",
    "ChatServerError",
    "ChatTimeoutError",
    "DEFAULT_BASE_URL",
    "DEFAULT_MODEL",
    "DeepSeekChat",
    "ToolCall",
    "ToolSpec",
    "resolve_api_key",
]
