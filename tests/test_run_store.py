"""运行留痕测试（M10 前身）。

存的是**整段轨迹**，不只是最终答案。理由：用户问"为什么这轮没结果"时，
最终答案是"失败"，而轨迹才说得出是哪一步失败的——是第一次召回就空、
还是第二轮的查询没带来新块、还是 token 用完了。

这决定了列的取舍：``stop_reason`` 必须单独成列（要能按它聚合"预算不够"
占多少），而每一步的细节整段塞进 JSON（字段会随 M9 演进，拆列意味着每加
一个字段就一次迁移）。
"""

from __future__ import annotations

import json
from pathlib import Path

from paper_evidence_qa.agent.graph import AgentRunner
from paper_evidence_qa.agent.state import Budget, StopReason
from paper_evidence_qa.generation.chat import ChatResult
from paper_evidence_qa.generation.service import AnswerGenerator
from paper_evidence_qa.retrieval.semantic import Hit
from paper_evidence_qa.storage.run_store import RUN_ID_PREFIX, RunStore


class FakeChat:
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
    def __init__(self, table: dict[str, list[Hit]]) -> None:
        self._table = table

    def retrieve(self, query, *, mode="hybrid", k=8, candidate_k=None):  # noqa: ANN001, ANN003, ANN201
        return list(self._table.get(query, []))


def make_hit(index: int) -> Hit:
    return Hit(
        chunk_id=f"chk_{index:016d}",
        paper_id=f"ppr_{index:016d}",
        score=0.55,
        rank=index,
        chunk_index=index,
        page_from=index,
        page_to=index,
        text=f"第 {index} 段正文",
        title=f"论文 {index}",
        year=2024,
    )


GOOD = {
    "answerable": True,
    "summary": "结论。",
    "claims": [{"text": "断言。", "citations": [1]}],
}
REFUSE = {"answerable": False, "summary": "答不了。", "claims": [], "missing": ["实验设置"]}


def run_outcome(*, payloads: list[dict], table: dict[str, list[Hit]], budget=None):  # noqa: ANN001, ANN201
    runner = AgentRunner(
        FakeRetriever(table), AnswerGenerator(FakeChat(payloads)), budget=budget
    )
    return runner.run("问题")


class TestSaveAndLoad:
    def test_returns_prefixed_id(self, tmp_path: Path) -> None:
        store = RunStore(tmp_path / "kb.sqlite3")
        try:
            run_id = store.save(run_outcome(
                payloads=[GOOD], table={"问题": [make_hit(1)]}
            ))
        finally:
            store.close()

        assert run_id.startswith(RUN_ID_PREFIX + "_")

    def test_round_trip_core_fields(self, tmp_path: Path) -> None:
        store = RunStore(tmp_path / "kb.sqlite3")
        try:
            outcome = run_outcome(payloads=[GOOD], table={"问题": [make_hit(1)]})
            run_id = store.save(outcome, kb_version="kb_test", mode="hybrid")
            record = store.load(run_id)
        finally:
            store.close()

        assert record["question"] == "问题"
        assert record["stop_reason"] == StopReason.ANSWERED.value
        assert record["rounds"] == 1
        assert record["tokens"] == 1100
        assert record["refused"] == 0
        assert record["kb_version"] == "kb_test"
        assert record["mode"] == "hybrid"

    def test_steps_are_preserved_in_order(self, tmp_path: Path) -> None:
        store = RunStore(tmp_path / "kb.sqlite3")
        try:
            outcome = run_outcome(payloads=[GOOD], table={"问题": [make_hit(1)]})
            run_id = store.save(outcome)
            trace = json.loads(store.load(run_id)["trace_json"])
        finally:
            store.close()

        assert [step["kind"] for step in trace["steps"]] == ["retrieve", "answer"]
        assert trace["steps"][0]["new_chunks"] == 1
        assert trace["steps"][1]["tokens"] == 1100

    def test_judgments_are_preserved(self, tmp_path: Path) -> None:
        """多轮失败时，"哪一轮开始变得没意义"只能从判断记录里看出来。"""
        store = RunStore(tmp_path / "kb.sqlite3")
        try:
            outcome = run_outcome(
                payloads=[REFUSE, GOOD],
                table={"问题": [make_hit(1)], "实验设置": [make_hit(2)]},
            )
            run_id = store.save(outcome)
            trace = json.loads(store.load(run_id)["trace_json"])
        finally:
            store.close()

        assert len(trace["judgments"]) == 2
        assert trace["judgments"][0]["is_sufficient"] is False
        assert trace["judgments"][1]["is_sufficient"] is True

    def test_budget_is_preserved(self, tmp_path: Path) -> None:
        store = RunStore(tmp_path / "kb.sqlite3")
        try:
            outcome = run_outcome(
                payloads=[GOOD],
                table={"问题": [make_hit(1)]},
                budget=Budget(max_rounds=2, max_tool_calls=5, max_tokens=9000),
            )
            run_id = store.save(outcome)
            trace = json.loads(store.load(run_id)["trace_json"])
        finally:
            store.close()

        assert trace["budget"] == {
            "max_rounds": 2,
            "max_tool_calls": 5,
            "max_tokens": 9000,
        }


class TestRefusal:
    def test_refused_run_is_marked(self, tmp_path: Path) -> None:
        store = RunStore(tmp_path / "kb.sqlite3")
        try:
            outcome = run_outcome(payloads=[REFUSE], table={"问题": [make_hit(1)]})
            run_id = store.save(outcome)
            record = store.load(run_id)
        finally:
            store.close()

        assert record["refused"] == 1
        assert record["answer_json"] is not None

    def test_never_answered_run_has_null_answer(self, tmp_path: Path) -> None:
        """预算在第一次作答前就用完，确实没有答案可存。

        存成 ``{}`` 会让"没答过"和"答了个空的"混为一谈。
        """
        store = RunStore(tmp_path / "kb.sqlite3")
        try:
            outcome = run_outcome(
                payloads=[GOOD],
                table={"问题": [make_hit(1)]},
                budget=Budget(max_tool_calls=1),
            )
            run_id = store.save(outcome)
            record = store.load(run_id)
        finally:
            store.close()

        assert record["answer_json"] is None
        assert record["stop_reason"] == StopReason.CALLS_EXHAUSTED.value


class TestListing:
    def test_counts_runs(self, tmp_path: Path) -> None:
        store = RunStore(tmp_path / "kb.sqlite3")
        try:
            for _ in range(2):
                store.save(run_outcome(payloads=[GOOD], table={"问题": [make_hit(1)]}))
            assert store.count() == 2
        finally:
            store.close()

    def test_repeated_question_stores_two_rows(self, tmp_path: Path) -> None:
        """同一个问题跑两次得到不同结果，本身就是要被发现的现象。"""
        store = RunStore(tmp_path / "kb.sqlite3")
        try:
            first = store.save(run_outcome(payloads=[GOOD], table={"问题": [make_hit(1)]}))
            second = store.save(run_outcome(payloads=[REFUSE], table={"问题": [make_hit(1)]}))
            assert first != second
            assert store.count() == 2
        finally:
            store.close()

    def test_list_recent_returns_newest_first(self, tmp_path: Path) -> None:
        store = RunStore(tmp_path / "kb.sqlite3")
        try:
            first = store.save(run_outcome(payloads=[GOOD], table={"问题": [make_hit(1)]}))
            second = store.save(run_outcome(payloads=[REFUSE], table={"问题": [make_hit(1)]}))
            recent = store.list_recent(limit=2)
        finally:
            store.close()

        assert [row["run_id"] for row in recent] == [second, first]

    def test_load_unknown_id_raises(self, tmp_path: Path) -> None:
        store = RunStore(tmp_path / "kb.sqlite3")
        try:
            try:
                store.load("run_missing")
            except KeyError:
                pass
            else:  # pragma: no cover
                raise AssertionError("应当抛 KeyError")
        finally:
            store.close()
