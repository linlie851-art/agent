"""编排层的运行状态与预算（M9-1）。

刻意**不做判断**：只记账。还剩几轮、扣了几个工具调用、这一步带来了
几个新块——判断"证据够不够"是 ``sufficiency`` 的事。

分开的理由：预算算错会让所有判断失效，而它恰好最容易写错。循环里少减
一个数，单次问答完全看不出来，跑批时表现成"莫名其妙多检索了十几轮"。
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from enum import Enum
from types import MappingProxyType

from paper_evidence_qa.retrieval.semantic import Hit

DEFAULT_MAX_ROUNDS = 3
"""最多几轮"检索 → 判断"。3 轮是经验值：第一轮正常召回，第二轮换查询补漏，

第三轮基本只剩重复——再多就是模型在替同一批块换说法。"""

DEFAULT_MAX_TOOL_CALLS = 12
"""一轮最多 2~3 次工具调用（召回 + 作答），3 轮留足余量。"""

DEFAULT_MAX_TOKENS = 24_000
"""累计 token 上限。按实测算，单次作答约 2000~5000 tokens，够跑 4~5 次。"""


class StopReason(str, Enum):
    """为什么停下。三条出边 + 三种预算耗尽，必须能区分。

    合并成一个"结束"会让 M10 的留痕失去价值：用户问"为什么这轮没结果"，
    日志只能回答"结束了"，等于没答。
    """

    ANSWERED = "answered"
    """拿到带引用的回答。"""

    REFUSED = "refused"
    """证据不足且无路可走，明确拒答。这是正确行为，不是失败。"""

    ROUNDS_EXHAUSTED = "rounds_exhausted"
    CALLS_EXHAUSTED = "calls_exhausted"
    TOKENS_EXHAUSTED = "tokens_exhausted"

    NO_NEW_EVIDENCE = "no_new_evidence"
    """新一轮一块新内容都没捞到。继续检索必然重复，这是最硬的终止信号。"""


@dataclass(frozen=True)
class Budget:
    """一次运行的硬上限。三个都要能单独调，因为它们的成本量级不同。"""

    max_rounds: int = DEFAULT_MAX_ROUNDS
    max_tool_calls: int = DEFAULT_MAX_TOOL_CALLS
    max_tokens: int = DEFAULT_MAX_TOKENS

    def __post_init__(self) -> None:
        for name in ("max_rounds", "max_tool_calls", "max_tokens"):
            value = getattr(self, name)
            # 写成 0 或负数不是"不限"，而是"一次都不许"。静默当成无穷大会
            # 让跑批一路烧到账单上限才发现。
            if not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} 必须为 ≥1 的整数，收到 {value!r}")


@dataclass(frozen=True)
class Step:
    """一次动作的留痕。M10 的检索轨迹与 M11 的失败归因都读它。"""

    index: int
    kind: str
    """``retrieve`` / ``answer``。"""

    detail: str
    """具体做了什么：查询文本、召回模式、k 值。事后复盘靠它。"""

    outcome: str
    """``ok`` / ``empty`` / ``refused`` / ``error``。"""

    new_chunks: int = 0
    """这一步带来的**新**块数（已跨轮去重）。零新增是终止判据。"""

    elapsed_ms: int = 0
    tokens: int = 0


class RunState:
    """一次问答的完整运行状态。可变对象，随图推进而演进。"""

    def __init__(self, question: str, budget: Budget | None = None) -> None:
        text = (question or "").strip()
        if not text:
            raise ValueError("问题不得为空")
        self.question = text
        self.budget = budget or Budget()
        self.rounds_started = 0
        self.tool_calls = 0
        self.tokens_used = 0
        self.stop_reason: StopReason | None = None
        self._steps: list[Step] = []
        self._hits: dict[str, Hit] = {}
        self._hits_view: Mapping[str, Hit] = MappingProxyType(self._hits)

    # ---------- 轮次与调用 ----------

    def can_start_round(self) -> bool:
        return self.rounds_started < self.budget.max_rounds

    def begin_round(self) -> int:
        if not self.can_start_round():
            raise RuntimeError(
                f"已开始 {self.rounds_started} 轮，达到上限 {self.budget.max_rounds}——"
                "调用方应先查 can_start_round()"
            )
        self.rounds_started += 1
        return self.rounds_started

    def can_call_tool(self) -> bool:
        return self.tool_calls < self.budget.max_tool_calls

    def record_tool_call(self) -> None:
        if not self.can_call_tool():
            raise RuntimeError(
                f"工具调用已达上限 {self.budget.max_tool_calls}——"
                "调用方应先查 can_call_tool()"
            )
        self.tool_calls += 1

    # ---------- token ----------

    def can_afford_tokens(self) -> bool:
        return self.tokens_used < self.budget.max_tokens

    def add_tokens(self, count: int) -> None:
        # 负数说明调用方把"剩余"当成了"消耗"。当场拒绝，别让它悄悄抵账。
        if count < 0:
            raise ValueError(f"token 计数不得为负，收到 {count}")
        self.tokens_used += count

    # ---------- 证据累积 ----------

    def absorb(self, hits: Iterable[Hit]) -> tuple[Hit, ...]:
        """吸收一批召回结果，返回**本次新增**的那部分。

        跨轮按 ``chunk_id`` 去重：两轮检索必然大量重叠，不去重会让同一段
        原文在 prompt 里出现两次——白占预算，还会让模型误以为有两份独立
        证据在互相印证。

        分数保留**先到**的那个：两轮用的是不同查询，余弦值不在同一可比的
        尺度上，用新分覆盖旧分等于拿两把刻度不同的尺子量同一根棍子还比大小。
        """
        fresh: list[Hit] = []
        for hit in hits:
            if hit.chunk_id in self._hits:
                continue
            self._hits[hit.chunk_id] = hit
            fresh.append(hit)
        return tuple(fresh)

    @property
    def hits(self) -> Mapping[str, Hit]:
        return self._hits_view

    @property
    def all_hits(self) -> tuple[Hit, ...]:
        """按首次出现顺序返回全部命中。这个顺序就是送进 prompt 的顺序。"""
        return tuple(self._hits.values())

    # ---------- 留痕 ----------

    def record_step(
        self,
        *,
        kind: str,
        detail: str,
        outcome: str,
        new_chunks: int = 0,
        elapsed_ms: int = 0,
        tokens: int = 0,
    ) -> Step:
        step = Step(
            index=len(self._steps) + 1,
            kind=kind,
            detail=detail,
            outcome=outcome,
            new_chunks=new_chunks,
            elapsed_ms=elapsed_ms,
            tokens=tokens,
        )
        self._steps.append(step)
        return step

    @property
    def steps(self) -> tuple[Step, ...]:
        """只读副本。留痕一旦写入就不该被调用方改掉——它是事后复盘唯一依据。"""
        return tuple(self._steps)


__all__ = [
    "DEFAULT_MAX_ROUNDS",
    "DEFAULT_MAX_TOKENS",
    "DEFAULT_MAX_TOOL_CALLS",
    "Budget",
    "RunState",
    "Step",
    "StopReason",
]
