"""Agent 编排层（M9）。

``state``       运行状态与预算：还剩几轮、扣了多少 token、这轮有几个新块
``retry``       重试策略：只重试 retryable 的模型异常
``sufficiency`` 充分性判断：够不够答，不够下一步检索什么
``graph``       手写状态机：检索 → 作答 → 判断，三条出边
``tools``       把已有能力包成模型能自己调用的动作（五个工具 + 参数容错）
``chat_loop``   对话循环：模型要工具 → 执行 → 回灌 → 直到它不再要（多轮有记忆）
``followups``   追问建议：一轮结束后生成 3 条可点击的下一句（独立调用，不进主回答）

``graph`` 与 ``chat_loop`` 是两种编排：前者流程固定（我们的检索-作答管线），
后者流程由模型定（它可能先查库、也可能先联网）。前者适合评估与复现，
后者适合"一句话下达多步任务"。
"""

from __future__ import annotations

from paper_evidence_qa.agent.retry import call_with_retry
from paper_evidence_qa.agent.state import Budget, RunState, Step, StopReason

__all__ = [
    "Budget",
    "RunState",
    "Step",
    "StopReason",
    "call_with_retry",
]
