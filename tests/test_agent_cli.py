"""Agent 命令行测试（M9-4）。

只测结构正确的部分：轨迹有哪些行、退出码怎么分。措辞会变，不必锁死。

重点在退出码：``0`` 答出 / ``1`` 拒答或预算耗尽 / ``2`` 配置错误。
跑批脚本靠它决定"该重试"还是"该修配置"，把这三类混成一个非零，
就得人工去看日志。
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest

from paper_evidence_qa.agent.cli import (
    EXIT_ANSWERED,
    EXIT_CONFIG,
    EXIT_REFUSED,
    _print_trace,
    main,
)
from paper_evidence_qa.agent.graph import AgentRunner
from paper_evidence_qa.agent.state import Budget
from paper_evidence_qa.generation.chat import ChatResult
from paper_evidence_qa.generation.service import AnswerGenerator
from paper_evidence_qa.retrieval.semantic import Hit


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
REFUSE = {
    "answerable": False,
    "summary": "答不了。",
    "claims": [],
    "missing": ["实验设置"],
}


def outcome(*, payloads: list[dict], table: dict[str, list[Hit]], budget=None):  # noqa: ANN001, ANN201
    runner = AgentRunner(
        FakeRetriever(table), AnswerGenerator(FakeChat(payloads)), budget=budget
    )
    return runner.run("问题")


class TestPrintTrace:
    def test_prints_one_line_per_step(self, capsys: pytest.CaptureFixture[str]) -> None:
        _print_trace(outcome(payloads=[GOOD], table={"问题": [make_hit(1)]}))
        out = capsys.readouterr().out

        assert "[轮 1] 检索" in out
        assert "[轮 1] 作答" in out

    def test_prints_judgment_per_round(self, capsys: pytest.CaptureFixture[str]) -> None:
        _print_trace(
            outcome(
                payloads=[REFUSE, GOOD],
                table={"问题": [make_hit(1)], "实验设置": [make_hit(2)]},
            )
        )
        out = capsys.readouterr().out

        assert out.count("[判断]") == 2
        assert "[判断] 不足" in out
        assert "[判断] 充分" in out

    def test_prints_final_stop_reason(self, capsys: pytest.CaptureFixture[str]) -> None:
        _print_trace(outcome(payloads=[GOOD], table={"问题": [make_hit(1)]}))
        out = capsys.readouterr().out

        assert "[结束] answered" in out
        assert "1 轮" in out

    def test_marks_empty_recall(self, capsys: pytest.CaptureFixture[str]) -> None:
        """零命中必须显式标出来——它是"库是空的"与"查询写错了"的唯一分界线。"""
        _print_trace(outcome(payloads=[GOOD], table={}))
        out = capsys.readouterr().out

        assert "无命中" in out

    def test_numbering_follows_retrieval_not_answer(self, capsys: pytest.CaptureFixture[str]) -> None:
        """轮次编号跟着检索走，否则预算耗尽时会出现"作答了但没有轮次"。"""
        _print_trace(
            outcome(
                payloads=[GOOD],
                table={"问题": [make_hit(1)]},
                budget=Budget(max_tool_calls=1),
            )
        )
        out = capsys.readouterr().out

        assert "[轮 1] 检索" in out
        assert "[轮 1] 作答" not in out


class TestExitCodes:
    def test_missing_database_is_config_error(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        code = main(["--db", str(tmp_path / "nope.sqlite3"), "问题"])

        assert code == EXIT_CONFIG
        assert "找不到知识库" in capsys.readouterr().err

    def test_missing_api_key_is_config_error(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """缺密钥要在加载 BGE-M3 之前报出来——否则用户等半分钟才看到"没配密钥"。"""
        monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
        db = tmp_path / "kb.sqlite3"
        sqlite3.connect(db).close()

        code = main(
            [
                "--db",
                str(db),
                "--env-file",
                str(tmp_path / "none.env"),
                "问题",
            ]
        )

        assert code == EXIT_CONFIG
        assert "DEEPSEEK_API_KEY" in capsys.readouterr().err

    def test_exit_codes_are_distinct(self) -> None:
        assert len({EXIT_ANSWERED, EXIT_REFUSED, EXIT_CONFIG}) == 3
