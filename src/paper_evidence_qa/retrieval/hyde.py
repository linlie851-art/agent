"""HyDE（Hypothetical Document Embeddings）查询改写。

思路：用户的口语化问题与论文正文在措辞和体裁上差得很远（"为什么会退化" vs
"We observe a systematic degradation..."）。与其直接编码问题，不如先让生成模型
写一段"**假设性的论文段落**"，再用这段文字的向量去召回——它的用词、句式更接近
库里的块，句向量落点也更靠近证据区。

三条边界：

1. **只改写查询，不碰索引**：库里的向量一个字节都不变，HyDE 只是"换一种问法"。
   开不开由调用方决定（默认关），这样开关前后可以同库对照。
2. **空输出必须报错**：模型返回空串时抛 ``HyDEError``，不静默退回原问题——
   静默回退会让"HyDE 生效了"和"模型没返回东西"在结果上看起来一样。
3. **确定性**：温度固定 0，同一问题同一假设段落，评估对比才不会被采样噪声污染。

BM25 路不使用假设段落：假设段落里塞满了模型"猜"的术语，会把词法匹配带偏；
所以混合检索下语义路用假设段落、词法路仍用原问题（见 ``service.py``）。
"""

from __future__ import annotations

import os
import re
from typing import TYPE_CHECKING

from paper_evidence_qa.generation.chat import ChatMessage

if TYPE_CHECKING:  # pragma: no cover - 仅类型检查用
    from paper_evidence_qa.generation.chat import ChatModel

HYDE_ENV_VAR = "PAPER_QA_HYDE"
"""环境变量开关：1/true/on 开启，0/false/off 关闭，未设置视为关闭。"""

DEFAULT_MAX_CHARS = 600
"""假设段落长度上限（字符）。一段 100~200 词的段落足够表达术语与句式，再长只会
稀释向量里真正关键的几个主题词。"""

DEFAULT_MAX_TOKENS = 256
"""生成预算。中文约 1 字 1 token，256 足够写完一段并留余量。"""

DEFAULT_MAX_QUERY_CHARS = 1000
"""问题长度上限，与 ask 工具的入参约束保持一致。"""

SYSTEM_PROMPT = """你是科研文献检索助手。请针对用户的问题，写一段**假设性的论文正文段落**来回答它。

要求：
1. 用论文正文的书面语和术语来写，像真论文里会出现的段落，不要用对话口吻。
2. 只写一段，120~200 字（英文 80~150 词），直接给出可能相关的术语、机制和结论。
3. 不要编造具体数字、作者名或引用编号，不要写"根据研究"之类的空话。
4. 使用与问题相同的语言（中文问题用中文写，英文问题用英文写）。
5. 只输出段落正文，不要标题、不要 Markdown、不要解释你在做什么。"""

USER_TEMPLATE = "问题：{query}\n请写一段假设性的论文段落来回答这个问题。"

_TRUE_VALUES = {"1", "true", "yes", "on"}
_FALSE_VALUES = {"0", "false", "no", "off"}

_FENCE = re.compile(r"^```[a-zA-Z]*\s*\n?|\n?```\s*$")


class HyDEError(RuntimeError):
    """假设段落生成失败（模型返回空内容等）。"""


def hyde_default_from_env() -> bool:
    """读 ``PAPER_QA_HYDE`` 作为默认开关；非法值明确报错，不默当关闭。"""
    raw = os.environ.get(HYDE_ENV_VAR, "").strip().lower()
    if not raw:
        return False
    if raw in _TRUE_VALUES:
        return True
    if raw in _FALSE_VALUES:
        return False
    raise ValueError(
        f"{HYDE_ENV_VAR} 只能是 {'/'.join(sorted(_TRUE_VALUES))} 或 "
        f"{'/'.join(sorted(_FALSE_VALUES))}，收到 {raw!r}"
    )


class HyDEExpander:
    """把问题改写成一段假设性论文段落。

    只依赖 ``ChatModel`` 协议，测试可注入假模型；构造本身不调模型、不读网络。
    """

    def __init__(
        self,
        chat: "ChatModel",
        *,
        max_chars: int = DEFAULT_MAX_CHARS,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        max_query_chars: int = DEFAULT_MAX_QUERY_CHARS,
        temperature: float = 0.0,
    ) -> None:
        if max_chars <= 0:
            raise ValueError(f"max_chars 必须为正数，收到 {max_chars}")
        if max_tokens <= 0:
            raise ValueError(f"max_tokens 必须为正数，收到 {max_tokens}")
        self._chat = chat
        self._max_chars = max_chars
        self._max_tokens = max_tokens
        self._max_query_chars = max_query_chars
        # 固定 0：同一问题应得到同一假设段落，否则前后对比会被采样噪声污染
        self._temperature = temperature

    def expand(self, query: str) -> str:
        text = " ".join((query or "").split())
        if not text:
            raise ValueError("查询不能为空")
        if len(text) > self._max_query_chars:
            raise ValueError(
                f"查询过长（{len(text)} 字符，上限 {self._max_query_chars}）——"
                "HyDE 要基于问题写假设段落，问题本身应是完整的一句问话"
            )

        messages = [
            ChatMessage("system", SYSTEM_PROMPT),
            ChatMessage("user", USER_TEMPLATE.format(query=text)),
        ]
        result = self._chat.complete(
            messages,
            temperature=self._temperature,
            max_tokens=self._max_tokens,
        )
        passage = self._clean(result.content)
        if not passage:
            raise HyDEError(
                f"生成模型没有返回假设段落（finish_reason={result.finish_reason!r}）"
            )
        return passage

    def _clean(self, content: str) -> str:
        """去代码围栏、压空白、截断到上限；全空则返回空串由调用方报错。"""
        text = (content or "").strip()
        text = _FENCE.sub("", text).strip()
        text = " ".join(text.split())
        if len(text) > self._max_chars:
            text = text[: self._max_chars].rstrip()
        return text


__all__ = [
    "DEFAULT_MAX_CHARS",
    "DEFAULT_MAX_QUERY_CHARS",
    "DEFAULT_MAX_TOKENS",
    "HYDE_ENV_VAR",
    "HyDEExpander",
    "HyDEError",
    "hyde_default_from_env",
]
