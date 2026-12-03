"""编排层基础件：预算、步骤留痕、运行状态（M9-1）。

这一层刻意**不做任何判断**，只负责"数得清楚"：还剩几轮、扣了多少预算、
这一轮到底有没有带来新证据。判断"够不够"放在 ``sufficiency`` 里。

分开的理由很实际：预算算错会让所有判断失效，而它恰好是最容易写错的一类
代码——循环里少减一个数，单次问答完全看不出来，跑批时表现成"莫名其妙多
检索了十几轮"。所以这段逻辑要能被单独测。
"""

from __future__ import annotations

import pytest

from paper_evidence_qa.agent.state import Budget, RunState, StopReason
from paper_evidence_qa.retrieval.semantic import Hit


def make_hit(chunk_id: str, *, rank: int = 1, score: float = 0.55) -> Hit:
    return Hit(
        chunk_id=chunk_id,
        paper_id="ppr_0000000000000001",
        score=score,
        rank=rank,
        chunk_index=1,
        page_from=1,
        page_to=1,
        text=f"正文 {chunk_id}",
    )


class TestBudget:
    def test_defaults_are_conservative(self) -> None:
        budget = Budget()
        assert budget.max_rounds == 3
        assert budget.max_tool_calls == 12
        assert budget.max_tokens == 24_000

    @pytest.mark.parametrize(
        "field", ["max_rounds", "max_tool_calls", "max_tokens"]
    )
    def test_rejects_non_positive(self, field: str) -> None:
        """上限写成 0 或负数不是"不限"，而是"一次都不许"——必须当场拒绝。

        静默当成无穷大会让跑批时一路烧到账单上限才发现。
        """
        with pytest.raises(ValueError):
            Budget(**{field: 0})
        with pytest.raises(ValueError):
            Budget(**{field: -1})


class TestRounds:
    def test_starts_at_zero(self) -> None:
        state = RunState("问题", Budget(max_rounds=2))
        assert state.rounds_started == 0
        assert state.can_start_round() is True

    def test_begin_round_increments(self) -> None:
        state = RunState("问题", Budget(max_rounds=2))
        assert state.begin_round() == 1
        assert state.begin_round() == 2
        assert state.rounds_started == 2

    def test_stops_at_limit(self) -> None:
        state = RunState("问题", Budget(max_rounds=2))
        state.begin_round()
        state.begin_round()
        assert state.can_start_round() is False

    def test_begin_round_past_limit_raises(self) -> None:
        """越界必须是编程错误，不能返回一个"第 4 轮"。

        真出现时说明调用方没查 ``can_start_round``，这种 bug 要让它在
        第一次运行就炸，而不是安静地多花一次模型调用。
        """
        state = RunState("问题", Budget(max_rounds=1))
        state.begin_round()
        with pytest.raises(RuntimeError):
            state.begin_round()


class TestToolCalls:
    def test_counts_calls(self) -> None:
        state = RunState("问题", Budget(max_tool_calls=2))
        assert state.can_call_tool() is True
        state.record_tool_call()
        state.record_tool_call()
        assert state.can_call_tool() is False

    def test_record_past_limit_raises(self) -> None:
        state = RunState("问题", Budget(max_tool_calls=1))
        state.record_tool_call()
        with pytest.raises(RuntimeError):
            state.record_tool_call()


class TestTokens:
    def test_accumulates(self) -> None:
        state = RunState("问题", Budget(max_tokens=100))
        state.add_tokens(30)
        state.add_tokens(40)
        assert state.tokens_used == 70
        assert state.can_afford_tokens() is True

    def test_exhausted(self) -> None:
        state = RunState("问题", Budget(max_tokens=100))
        state.add_tokens(100)
        assert state.can_afford_tokens() is False

    def test_zero_is_not_a_parse_failure(self) -> None:
        """模型可能不返回用量。0 不等于"预算用完"。"""
        state = RunState("问题", Budget(max_tokens=100))
        state.add_tokens(0)
        assert state.can_afford_tokens() is True


class TestEvidenceAccumulation:
    def test_first_batch_is_all_new(self) -> None:
        state = RunState("问题", Budget())
        fresh = state.absorb([make_hit("chk_a"), make_hit("chk_b")])

        assert [hit.chunk_id for hit in fresh] == ["chk_a", "chk_b"]
        assert len(state.hits) == 2

    def test_repeated_chunk_is_not_new(self) -> None:
        state = RunState("问题", Budget())
        state.absorb([make_hit("chk_a")])

        assert state.absorb([make_hit("chk_a")]) == ()
        assert len(state.hits) == 1

    def test_cross_round_dedup(self) -> None:
        """两轮检索必然有重叠——第二轮通常是"上一轮的前几名 + 几个新的"。

        不去重会让同一段原文在 prompt 里出现两次，白占预算，还会让模型
        以为有两份独立证据在互相印证。
        """
        state = RunState("问题", Budget())
        state.absorb([make_hit("chk_a"), make_hit("chk_b")])
        fresh = state.absorb([make_hit("chk_b"), make_hit("chk_c")])

        assert [hit.chunk_id for hit in fresh] == ["chk_c"]

    def test_keeps_insertion_order(self) -> None:
        state = RunState("问题", Budget())
        state.absorb([make_hit("chk_a")])
        state.absorb([make_hit("chk_b")])
        state.absorb([make_hit("chk_c")])

        assert [hit.chunk_id for hit in state.all_hits] == ["chk_a", "chk_b", "chk_c"]

    def test_keeps_first_score_on_conflict(self) -> None:
        """同一块第二次被召回时不覆盖分数。

        两轮用的是**不同查询**，余弦值不在同一个可比的尺度上；用新分覆盖
        旧分，等于拿两把刻度不同的尺子量同一根棍子还比大小。先到先得。
        """
        state = RunState("问题", Budget())
        state.absorb([make_hit("chk_a", score=0.51)])
        state.absorb([make_hit("chk_a", score=0.78)])

        assert state.hits["chk_a"].score == 0.51

    def test_empty_batch_leaves_state_untouched(self) -> None:
        state = RunState("问题", Budget())
        assert state.absorb([]) == ()
        assert state.all_hits == ()


class TestSteps:
    def test_numbers_steps_from_one(self) -> None:
        state = RunState("问题", Budget())
        state.record_step(kind="retrieve", detail="第一轮查询", outcome="ok")
        state.record_step(kind="answer", detail="作答", outcome="answered")

        assert [step.index for step in state.steps] == [1, 2]
        assert [step.kind for step in state.steps] == ["retrieve", "answer"]

    def test_steps_are_read_only_from_outside(self) -> None:
        """留痕一旦写进去就不该被调用方改掉——它是事后复盘的唯一依据。"""
        state = RunState("问题", Budget())
        state.record_step(kind="retrieve", detail="查询", outcome="ok")

        assert isinstance(state.steps, tuple)

    def test_step_carries_new_chunk_count(self) -> None:
        state = RunState("问题", Budget())
        state.record_step(kind="retrieve", detail="查询", outcome="ok", new_chunks=0)
        assert state.steps[0].new_chunks == 0


class TestStopReasons:
    def test_reasons_are_distinct_strings(self) -> None:
        values = {reason.value for reason in StopReason}
        assert len(values) == len(StopReason)

    def test_covers_the_three_exits(self) -> None:
        """三条出边都要有对应原因，否则日志里"为什么停了"说不清。"""
        assert StopReason.ANSWERED.value == "answered"
        assert StopReason.REFUSED.value == "refused"
        assert StopReason.ROUNDS_EXHAUSTED.value == "rounds_exhausted"
