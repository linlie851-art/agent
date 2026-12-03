"""状态机：检索 → 作答 → 判断，三条出边（M9-3）。

手写而不是上 LangGraph：节点只有两个（召回、作答），加上判断与三条出边，
总共不到 200 行。框架带来可视化与 checkpoint，代价是把 token 预算与重试
边界这两件**必须精确控制**的事藏进配置层——而它们恰好是 M11 要复算的东西。
真需要持久化再换，那时迁移成本也不高。

三条出边：

- **够** → 结束，返回带引用的回答；
- **不够** → 换查询再检索一轮。原查询重跑必然同样结果，所以"继续"必须
  意味着"换词"，否则那一轮纯浪费，而且从输出上完全看不出来；
- **不可恢复** → 拒答（轮次/预算耗尽，或模型说不出缺什么）。

异常一律向上抛，不转成拒答。网络故障伪装成"证据不足"，会让 M11 的拒答率
从此不可信——这是 M8 定下的纪律，编排层不能破。
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable

from paper_evidence_qa.agent.retry import call_with_retry
from paper_evidence_qa.agent.state import Budget, RunState, StopReason
from paper_evidence_qa.agent.sufficiency import judge_round
from paper_evidence_qa.generation.service import AnswerResult
from paper_evidence_qa.retrieval.semantic import Hit
from paper_evidence_qa.schemas.domain import Answer, SufficiencyJudgment


@dataclass(frozen=True)
class RunOutcome:
    """一次运行的完整产物。M10 的留痕直接吃这个结构。"""

    state: RunState
    result: AnswerResult | None
    """最后一次作答的结果。``None`` 表示预算在第一次作答前就耗尽了。"""

    stop_reason: StopReason
    judgments: tuple[SufficiencyJudgment, ...]
    """每一轮的判断。多轮失败时，"哪一轮开始变得没意义"只能从这里看出来。"""

    @property
    def answer(self) -> Answer | None:
        return self.result.answer if self.result is not None else None


class AgentRunner:
    """把召回与作答串成多轮循环。

    ``retriever`` 只要求有 ``retrieve(query, mode=, k=)``——不绑死 M6 的
    具体类，测试才能塞一个记账用的假件。
    """

    def __init__(
        self,
        retriever,  # noqa: ANN001 — 结构化约定，避免 retrieval 与 agent 互相导入
        generator,  # noqa: ANN001
        *,
        mode: str = "hybrid",
        k: int = 8,
        budget: Budget | None = None,
        sleeper: Callable[[float], None] = time.sleep,
    ) -> None:
        self.retriever = retriever
        self.generator = generator
        self.mode = mode
        self.k = k
        self.budget = budget or Budget()
        self._sleeper = sleeper

    def run(self, question: str) -> RunOutcome:
        state = RunState(question, self.budget)
        judgments: list[SufficiencyJudgment] = []
        result: AnswerResult | None = None
        tried: set[str] = set()
        query = state.question

        while True:
            if not state.can_start_round():
                state.stop_reason = _exhausted(state)
                break

            # 同一个查询再查一遍，结果必然一样——除了多花几秒和一笔嵌入，
            # 什么都不会变。
            if query in tried:
                state.stop_reason = StopReason.NO_NEW_EVIDENCE
                break
            tried.add(query)

            state.begin_round()

            hits = self._retrieve(state, query)
            if hits is None:
                break

            result = self._answer(state, hits)
            if result is None:
                break

            judgment = judge_round(
                result,
                round_index=state.rounds_started,
                can_continue=self._can_continue(state),
            )
            judgments.append(judgment)

            if judgment.is_sufficient:
                state.stop_reason = StopReason.ANSWERED
                break

            if not judgment.can_continue:
                state.stop_reason = _exhausted(state)
                break

            # 一次一轮只查一条：一轮只有一次召回预算，多条缺口留给后续轮次
            # ——那些轮次会用模型最新给出的 missing，比现在的更准。
            query = judgment.next_queries[0]

        return RunOutcome(
            state=state,
            result=result,
            stop_reason=state.stop_reason or StopReason.REFUSED,
            judgments=tuple(judgments),
        )

    # ---------- 两个节点 ----------

    def _retrieve(self, state: RunState, query: str) -> list[Hit] | None:
        """返回本轮命中；预算不足时返回 ``None`` 并把停止原因写进状态。"""
        if not state.can_call_tool():
            state.stop_reason = StopReason.CALLS_EXHAUSTED
            return None

        state.record_tool_call()
        started = time.monotonic()
        hits = self.retriever.retrieve(query, mode=self.mode, k=self.k)
        elapsed = _ms_since(started)

        fresh = state.absorb(hits)
        state.record_step(
            kind="retrieve",
            detail=f"{query}（{self.mode}, k={self.k}）",
            outcome="ok" if hits else "empty",
            new_chunks=len(fresh),
            elapsed_ms=elapsed,
        )
        return list(hits)

    def _answer(self, state: RunState, hits: list[Hit]) -> AnswerResult | None:
        if not state.can_call_tool():
            state.stop_reason = StopReason.CALLS_EXHAUSTED
            return None

        state.record_tool_call()
        candidates = _prompt_order(hits, state)
        started = time.monotonic()
        result = call_with_retry(
            lambda: self.generator.answer(
                state.question, candidates, retrieval_round=state.rounds_started
            ),
            sleeper=self._sleeper,
        )
        elapsed = _ms_since(started)

        tokens = result.prompt_tokens + result.completion_tokens
        state.add_tokens(tokens)
        state.record_step(
            kind="answer",
            detail=f"第 {state.rounds_started} 轮，{len(candidates)} 段证据",
            outcome="refused" if result.answer.refused else "answered",
            tokens=tokens,
            elapsed_ms=elapsed,
        )
        return result

    def _can_continue(self, state: RunState) -> bool:
        return (
            state.can_start_round()
            and state.can_afford_tokens()
            and state.can_call_tool()
        )


# ---------------------------------------------------------------------- 工具


def _prompt_order(hits: list[Hit], state: RunState) -> list[Hit]:
    """本轮命中在前，历史命中补位。

    顺序不是小事：``fit_hits`` 超预算时**从尾部丢块**。若按累积顺序
    （第一轮在前）拼 prompt，第一轮的块会占满预算，第二轮辛苦补进来的新块
    反而被截掉——第二轮白做，而且从最终答案上完全看不出来。
    """
    current = list(hits)
    seen = {hit.chunk_id for hit in current}
    return current + [hit for hit in state.all_hits if hit.chunk_id not in seen]


def _exhausted(state: RunState) -> StopReason:
    """不足且走不下去时，到底是哪一项预算卡住了。

    顺序即优先级：轮次最硬（换什么查询都不会再有），其次是 token，
    最后是调用数。都不是，就是内容上真的无解。
    """
    if not state.can_start_round():
        return StopReason.ROUNDS_EXHAUSTED
    if not state.can_afford_tokens():
        return StopReason.TOKENS_EXHAUSTED
    if not state.can_call_tool():
        return StopReason.CALLS_EXHAUSTED
    return StopReason.REFUSED


def _ms_since(started: float) -> int:
    return int((time.monotonic() - started) * 1000)


__all__ = ["AgentRunner", "RunOutcome"]
