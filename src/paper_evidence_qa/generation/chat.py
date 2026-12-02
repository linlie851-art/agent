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

import os
from dataclasses import dataclass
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
class ChatMessage:
    """一条对话消息。``role`` 取 ``system`` / ``user`` / ``assistant``。"""

    role: str
    content: str

    def to_payload(self) -> dict[str, str]:
        return {"role": self.role, "content": self.content}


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
        content = message.get("content") if isinstance(message, dict) else None
        if not isinstance(content, str) or not content.strip():
            # 推理模型可能把内容全放在 reasoning_content 里，content 为 null。
            # 这里不兜底去读它：格式不符就报错，让调用方知道"这次没拿到答案"。
            raise ChatResponseError("生成模型返回的 content 为空或 null")

        usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
        return ChatResult(
            content=content,
            model=str(data.get("model") or self.model_name),
            finish_reason=first.get("finish_reason"),
            prompt_tokens=int(usage.get("prompt_tokens") or 0),
            completion_tokens=int(usage.get("completion_tokens") or 0),
        )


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
    "resolve_api_key",
]
