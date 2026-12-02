"""生成层（M8）。

``chat``    模型客户端：发消息、收文本，不做别的事
``prompt``  把召回结果编号、裁剪、拼成消息数组
``parse``   把模型返回的 JSON 翻成结构化断言，并逐个校验引用
``service`` 组装成 M1 契约的 ``Answer``，可落库
"""

from __future__ import annotations

from paper_evidence_qa.generation.chat import (
    ChatAuthError,
    ChatError,
    ChatMessage,
    ChatModel,
    ChatRateLimitError,
    ChatRequestError,
    ChatResponseError,
    ChatResult,
    ChatServerError,
    ChatTimeoutError,
    DeepSeekChat,
    resolve_api_key,
)

__all__ = [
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
    "DeepSeekChat",
    "resolve_api_key",
]
