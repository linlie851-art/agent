"""对话式入口包。

``python -m paper_evidence_qa.chat`` 进 REPL；带一个字符串参数则单次问答。
"""

from __future__ import annotations

from paper_evidence_qa.chat.cli import main

__all__ = ["main"]
