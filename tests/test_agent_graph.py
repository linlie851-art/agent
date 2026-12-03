"""状态机测试（M9-3）。

三条出边：够 → 结束；不够 → 换查询再检索；不可恢复 → 拒答。

这里用**真实的** ``AnswerGenerator`` 配一个按次序吐响应的假客户端，而不是
再伪造一个 generator。解析、引用校验、拒答判定都是真代码，测出来的才是
编排本身的逻辑；否则测的是"我的假件和我的实现是否一致"，那没有意义。

最要紧的两类断言不在输出上：

- 检索器被问了哪些查询（拿原查询重跑一轮，输出看起来完全正常，但那轮白做）；
- 送进 prompt 的块顺序（第二轮补进来的新块若排在后面，会被 ``fit_hits``
  从尾部截掉——第二轮白做，而且从答案上完全看不出来）。
"""

from __future__ import annotations

import json

import pytest

from paper_evidence_qa.agent.graph import AgentRunner
from paper_evidence_qa.agent.state import Budget, StopReason
from paper_evidence_qa.generation.chat import (
    ChatAuthError,
    ChatResult,
    ChatTimeoutError,
)
from paper_evidence_qa.generation.service import AnswerGenerator
from paper_evidence_qa.retrieval.semantic import Hit


class FakeChat:
    """按调用次序吐出不同响应。

    用真实 ``AnswerGenerator`` 而不是假 generator：解析、引用校验、拒答
    判定都是真实代码，测的才是编排本身的逻辑。
    """

    model_name = "fake-chat"

    def __init__(self, payloads: list[dict]) -> None:
        self._payloads = payloads
        self.calls = 0

    def complete(self, messages, **kwargs):  # noqa: ANN001, ANN003, ANN201
        index = min(self.calls, len(self._payloads) - 1)
        self.calls += 1
        return ChatResult(
            content=json.dumps(self._payloads[index], ensure_ascii=False),
            model=self.model_name,
            finish_reason="stop",
            prompt_tokens=1000,
            completion_tokens=100,
        )


class FakeRetriever:
    """按查询返回预置结果，并记录被问过什么。

    ``queries`` 是本文件最重要的断言对象之一：状态机如果拿原查询重跑一轮，
    表现上完全正常（有答案、有引用），但那一轮是纯浪费——只有查它问了
    什么才能发现。
    """

    def __init__(self, table: dict[str, list[Hit]]) -> None:
        self._table = table
        self.queries: list[str] = []

    def retrieve(self, query, *, mode="hybrid", k=8, candidate_k=None):  # noqa: ANN001, ANN003, ANN201
        self.queries.append(query)
        return list(self._table.get(query, []))


def make_hit(index: int, *, text: str | None = None) -> Hit:
    return Hit(
        chunk_id=f"chk_{index:016d}",
        paper_id=f"ppr_{index:016d}",
        score=0.55,
        rank=index,
        chunk_index=index,
        page_from=index,
        page_to=index,
        text=text or f"第 {index} 段正文，讨论 chunk size 的影响。",
        title=f"论文 {index}",
        year=2024,
    )


def good_answer() -> dict:
    return {
        "answerable": True,
        "summary": "结论。",
        "claims": [{"text": "有一条有据可查的断言。", "citations": [1]}],
    }


def refuse(missing: list[str] | None = None) -> dict:
    return {
        "answerable": False,
        "summary": "现有片段无法回答。",
        "claims": [],
        "missing": missing or [],
    }


def build(retriever: FakeRetriever, payloads: list[dict], **kwargs):  # noqa: ANN201
    generator = AnswerGenerator(FakeChat(payloads))
    return AgentRunner(retriever, generator, **kwargs)


class TestHappyPath:
    def test_single_round_when_evidence_suffices(self) -> None:
        retriever = FakeRetriever({"问题": [make_hit(1), make_hit(2)]})
        runner = build(retriever, [good_answer()])

        outcome = runner.run("问题")

        assert outcome.stop_reason is StopReason.ANSWERED
        assert outcome.state.rounds_started == 1
        assert [step.kind for step in outcome.state.steps] == ["retrieve", "answer"]
        assert outcome.answer.refused is False

    def test_retrieves_with_the_original_question(self) -> None:
        retriever = FakeRetriever({"原始问题": [make_hit(1)]})
        runner = build(retriever, [good_answer()])

        runner.run("原始问题")

        assert retriever.queries == ["原始问题"]

    def test_passes_mode_and_k_to_retriever(self) -> None:
        retriever = FakeRetriever({"问题": [make_hit(1)]})
        runner = build(retriever, [good_answer()], mode="semantic", k=5)

        runner.run("问题")

        assert runner.mode == "semantic"
        assert runner.k == 5

    def test_records_judgment_for_every_answered_round(self) -> None:
        retriever = FakeRetriever({"问题": [make_hit(1)]})
        runner = build(retriever, [good_answer()])

        outcome = runner.run("问题")

        assert len(outcome.judgments) == 1
        assert outcome.judgments[0].is_sufficient is True


class TestSecondRound:
    def test_follows_up_with_missing_as_next_query(self) -> None:
        """第一轮拒答并说"缺 X"，第二轮就该拿 X 去查。

        这是整个 M9 存在的理由：一次检索没捞到，不等于这件事查不到。
        """
        retriever = FakeRetriever(
            {
                "问题": [make_hit(1)],
                "chunk size 的实验设置": [make_hit(1), make_hit(2)],
            }
        )
        runner = build(
            retriever,
            [refuse(["缺少 chunk size 的实验设置"]), good_answer()],
        )

        outcome = runner.run("问题")

        assert retriever.queries == ["问题", "chunk size 的实验设置"]
        assert outcome.stop_reason is StopReason.ANSWERED
        assert outcome.state.rounds_started == 2

    def test_never_retries_the_same_query(self) -> None:
        """原查询重跑必然同样结果，那一轮是纯浪费。"""
        retriever = FakeRetriever({"问题": [make_hit(1)]})
        runner = build(retriever, [refuse(["问题"])], budget=Budget(max_rounds=5))

        outcome = runner.run("问题")

        assert retriever.queries == ["问题"]
        assert outcome.stop_reason is StopReason.NO_NEW_EVIDENCE

    def test_current_round_hits_come_first(self) -> None:
        """第二轮的新块必须排在 prompt 前面。

        ``fit_hits`` 超预算时从尾部丢块。若按"累积顺序"（第一轮在前）
        拼 prompt，第一轮的块会占满预算，第二轮补进来的新块反而被截掉——
        那第二轮就白做了，而且从输出上完全看不出来。
        """
        retriever = FakeRetriever(
            {
                "问题": [make_hit(1)],
                "新缺口": [make_hit(1), make_hit(2)],
            }
        )
        seen: list[tuple[str, ...]] = []

        class Recorder(AnswerGenerator):
            def answer(self, question, hits, **kwargs):  # noqa: ANN001, ANN003, ANN201
                seen.append(tuple(hit.chunk_id for hit in hits))
                return super().answer(question, hits, **kwargs)

        generator = Recorder(FakeChat([refuse(["新缺口"]), good_answer()]))
        runner = AgentRunner(retriever, generator)

        runner.run("问题")

        assert seen[0] == ("chk_0000000000000001",)
        # 第二轮：本轮命中（1、2）在前，历史不重复补位
        assert seen[1] == ("chk_0000000000000001", "chk_0000000000000002")

    def test_history_fills_in_when_current_round_is_short(self) -> None:
        """本轮只捞回 1 块，但上一轮还有 2 块有用——不该丢。"""
        retriever = FakeRetriever(
            {
                "问题": [make_hit(1), make_hit(2), make_hit(3)],
                "新缺口": [make_hit(1)],
            }
        )
        seen: list[tuple[str, ...]] = []

        class Recorder(AnswerGenerator):
            def answer(self, question, hits, **kwargs):  # noqa: ANN001, ANN003, ANN201
                seen.append(tuple(hit.chunk_id for hit in hits))
                return super().answer(question, hits, **kwargs)

        generator = Recorder(FakeChat([refuse(["新缺口"]), good_answer()]))
        runner = AgentRunner(retriever, generator)

        runner.run("问题")

        assert seen[1] == (
            "chk_0000000000000001",
            "chk_0000000000000002",
            "chk_0000000000000003",
        )


class TestRefusal:
    def test_refuses_when_model_names_no_gap(self) -> None:
        """模型说不出缺什么，就没有下一轮可查的东西。"""
        retriever = FakeRetriever({"问题": [make_hit(1)]})
        runner = build(retriever, [refuse([])])

        outcome = runner.run("问题")

        assert outcome.stop_reason is StopReason.REFUSED
        assert outcome.answer.refused is True

    def test_empty_recall_refuses_without_calling_model(self) -> None:
        """库是空的就别问模型了。

        给空证据还去问，等于邀请它凭训练知识作答——而防止这件事正是
        整条链路存在的理由。
        """
        retriever = FakeRetriever({})
        chat = FakeChat([good_answer()])
        runner = AgentRunner(retriever, AnswerGenerator(chat))

        outcome = runner.run("问题")

        assert chat.calls == 0
        assert outcome.stop_reason is StopReason.REFUSED
        assert outcome.state.rounds_started == 1

    def test_rounds_exhausted_refuses_with_last_result(self) -> None:
        """三轮都答不出，最终要给出拒答——不能返回 None 让调用方自己去猜。

        停止原因记 ``ROUNDS_EXHAUSTED`` 而不是 ``REFUSED``：前者说的是
        "预算不够，可能再给两轮就答上了"，后者说的是"问题本身在库里无解"。
        M11 归因失败时必须能分开这两种，否则会把"预算调小"当成"语料不足"。
        """
        retriever = FakeRetriever({"问题": [make_hit(1)]})
        runner = build(
            retriever,
            [refuse(["缺口一"]), refuse(["缺口二"]), refuse(["缺口三"])],
            budget=Budget(max_rounds=3),
        )

        outcome = runner.run("问题")

        assert outcome.stop_reason is StopReason.ROUNDS_EXHAUSTED
        assert outcome.answer.refused is True
        assert outcome.state.rounds_started == 3


class TestBudgets:
    def test_stops_at_round_limit(self) -> None:
        retriever = FakeRetriever(
            {
                "问题": [make_hit(1)],
                "缺口一": [make_hit(2)],
                "缺口二": [make_hit(3)],
                "缺口三": [make_hit(4)],
            }
        )
        runner = build(
            retriever,
            [refuse(["缺口一"]), refuse(["缺口二"]), refuse(["缺口三"])],
            budget=Budget(max_rounds=2),
        )

        outcome = runner.run("问题")

        assert outcome.state.rounds_started == 2
        assert outcome.stop_reason is StopReason.ROUNDS_EXHAUSTED

    def test_tokens_exhausted_stops_before_another_round(self) -> None:
        """预算按"事后记账"判：一轮跑完才知道花了多少。

        单轮约 1100 tokens，上限给 1000——第一轮照跑，但跑完就没余量开
        第二轮了。这个语义是有意的：事前预估每轮用量需要猜 prompt 长度，
        猜错就会把本该答上的问题拦在门外。
        """
        retriever = FakeRetriever({"问题": [make_hit(1)], "缺口一": [make_hit(2)]})
        runner = build(
            retriever,
            [refuse(["缺口一"]), good_answer()],
            budget=Budget(max_rounds=5, max_tokens=1000),
        )

        outcome = runner.run("问题")

        assert outcome.state.rounds_started == 1
        assert outcome.stop_reason is StopReason.TOKENS_EXHAUSTED

    def test_tool_call_limit_stops_the_run(self) -> None:
        """一次检索 + 一次作答 = 2 次调用。上限给 1 时，检索完就没了。"""
        retriever = FakeRetriever({"问题": [make_hit(1)]})
        runner = build(
            retriever,
            [good_answer()],
            budget=Budget(max_tool_calls=1),
        )

        outcome = runner.run("问题")

        assert outcome.state.tool_calls == 1
        assert outcome.stop_reason is StopReason.CALLS_EXHAUSTED
        assert outcome.answer is None

    def test_tokens_are_accumulated_across_rounds(self) -> None:
        retriever = FakeRetriever({"问题": [make_hit(1)], "缺口一": [make_hit(2)]})
        runner = build(retriever, [refuse(["缺口一"]), good_answer()])

        outcome = runner.run("问题")

        assert outcome.state.tokens_used == 2200


class TestSteps:
    def test_every_round_records_two_steps(self) -> None:
        retriever = FakeRetriever({"问题": [make_hit(1)], "缺口一": [make_hit(2)]})
        runner = build(retriever, [refuse(["缺口一"]), good_answer()])

        outcome = runner.run("问题")

        kinds = [step.kind for step in outcome.state.steps]
        assert kinds == ["retrieve", "answer", "retrieve", "answer"]

    def test_retrieve_step_records_new_chunk_count(self) -> None:
        retriever = FakeRetriever({"问题": [make_hit(1), make_hit(2)]})
        runner = build(retriever, [good_answer()])

        outcome = runner.run("问题")

        assert outcome.state.steps[0].new_chunks == 2

    def test_empty_round_records_zero_new_chunks(self) -> None:
        """零新增是终止判据的一部分，必须留痕。"""
        retriever = FakeRetriever({"问题": []})
        runner = build(retriever, [good_answer()])

        outcome = runner.run("问题")

        assert outcome.state.steps[0].new_chunks == 0
        assert outcome.state.steps[0].outcome == "empty"

    def test_answer_step_records_tokens(self) -> None:
        retriever = FakeRetriever({"问题": [make_hit(1)]})
        runner = build(retriever, [good_answer()])

        outcome = runner.run("问题")

        assert outcome.state.steps[1].tokens == 1100


class TestErrorsAreNotRefusals:
    def test_model_error_propagates(self) -> None:
        """网络故障不能伪装成"证据不足"。

        一旦转成拒答，M11 会把"API 挂了"统计成"模型判断答不了"，
        拒答率从此不可信。M8 定的纪律，编排层必须遵守。
        """

        class Boom:
            model_name = "boom"

            def complete(self, messages, **kwargs):  # noqa: ANN001, ANN003, ANN201
                raise ChatAuthError("401")

        runner = AgentRunner(FakeRetriever({"问题": [make_hit(1)]}), AnswerGenerator(Boom()))

        with pytest.raises(ChatAuthError):
            runner.run("问题")

    def test_transient_error_is_retried_before_giving_up(self) -> None:
        class Flaky:
            model_name = "flaky"

            def __init__(self) -> None:
                self.calls = 0

            def complete(self, messages, **kwargs):  # noqa: ANN001, ANN003, ANN201
                self.calls += 1
                if self.calls == 1:
                    raise ChatTimeoutError("超时")
                return ChatResult(
                    content=json.dumps(good_answer(), ensure_ascii=False),
                    model=self.model_name,
                    finish_reason="stop",
                    prompt_tokens=10,
                    completion_tokens=5,
                )

        flaky = Flaky()
        runner = AgentRunner(
            FakeRetriever({"问题": [make_hit(1)]}),
            AnswerGenerator(flaky),
            sleeper=lambda _: None,
        )

        outcome = runner.run("问题")

        assert flaky.calls == 2
        assert outcome.stop_reason is StopReason.ANSWERED


class TestRunOutcome:
    def test_answer_is_none_when_never_reached(self) -> None:
        retriever = FakeRetriever({"问题": [make_hit(1)]})
        runner = build(retriever, [good_answer()], budget=Budget(max_tool_calls=1))

        outcome = runner.run("问题")

        assert outcome.answer is None
        assert outcome.result is None

    def test_records_elapsed_time(self) -> None:
        retriever = FakeRetriever({"问题": [make_hit(1)]})
        runner = build(retriever, [good_answer()])

        outcome = runner.run("问题")

        assert all(step.elapsed_ms >= 0 for step in outcome.state.steps)
