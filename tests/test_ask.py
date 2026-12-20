"""问答命令行测试（M8）。

只测输出的**结构正确性**，不测措辞。

最要紧的一条：正文里的 ``[1]`` 与引用列表里的 ``[1]`` 必须是同一段。
编号错位是这类工具最难自查的缺陷——输出看起来完全正常，读者顺着编号
翻到的是另一篇论文，而且不会有任何报错。
"""

from __future__ import annotations

import json
import re

import pytest

from paper_evidence_qa.ask import _print_result, main
from paper_evidence_qa.generation.chat import ChatResult
from paper_evidence_qa.generation.service import AnswerGenerator
from paper_evidence_qa.retrieval.semantic import Hit


class FakeChat:
    model_name = "fake-chat"

    def __init__(self, reply: dict) -> None:
        self.reply = json.dumps(reply, ensure_ascii=False)

    def complete(self, messages, **kwargs) -> ChatResult:
        return ChatResult(
            content=self.reply,
            model=self.model_name,
            finish_reason="stop",
            prompt_tokens=1200,
            completion_tokens=180,
        )


def make_hit(index: int) -> Hit:
    return Hit(
        chunk_id=f"chk_{index:016d}",
        paper_id=f"ppr_{index:016d}",
        score=0.55,
        rank=index,
        chunk_index=index,
        page_from=index,
        page_to=index,
        text=f"第 {index} 段的正文内容，用来验证引用定位。",
        title=f"论文标题 {index}",
        authors=("张三",),
        year=2024,
    )


def build_result(claims, hits, *, summary="整体回答。", answerable=True):
    reply = {"answerable": answerable, "summary": summary, "claims": claims}
    return AnswerGenerator(FakeChat(reply)).answer("测试问题", hits)


class TestPrintResult:
    def test_shows_summary_and_claims(self, capsys: pytest.CaptureFixture[str]) -> None:
        result = build_result(
            [{"text": "第一条结论", "citations": [1]}], [make_hit(1)]
        )
        _print_result(result, show_evidence=False)
        out = capsys.readouterr().out

        assert "[回答] 整体回答。" in out
        assert "第一条结论" in out

    def test_citation_numbers_match_between_body_and_list(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """这条是整个 CLI 的正确性核心：**同号必须同源**。"""
        hits = [make_hit(1), make_hit(2)]
        result = build_result([{"text": "只引第二段", "citations": [2]}], hits)

        _print_result(result, show_evidence=False)
        out = capsys.readouterr().out

        body_line = next(line for line in out.splitlines() if "只引第二段" in line)
        assert "[2]" in body_line
        assert "[1]" not in body_line

        citation_lines = [
            line for line in out.splitlines() if re.match(r"\s*\[\d+\]", line)
        ]
        # 只有被引用的第 2 段进列表，第 1 段虽然召回了但没被引用
        assert len(citation_lines) == 1
        assert citation_lines[0].strip().startswith("[2]")
        assert "p.2" in citation_lines[0]

    def test_prints_citation_label_with_page(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        result = build_result([{"text": "结论", "citations": [1]}], [make_hit(1)])
        _print_result(result, show_evidence=False)
        out = capsys.readouterr().out

        # 单作者不加"等"：写"张三 等"会暗示还有别的作者，是错误信息
        # 块序号区分同页多块（make_hit(1) 的 chunk_index 由夹具决定）
        assert "张三 (2024) p.1" in out
        assert "块" in out

    def test_refusal_shows_reason_only(self, capsys: pytest.CaptureFixture[str]) -> None:
        result = build_result([], [make_hit(1)], summary="证据里没有相关信息。", answerable=False)
        _print_result(result, show_evidence=False)
        out = capsys.readouterr().out

        assert "[拒答]" in out
        assert "证据里没有相关信息。" in out
        assert "[引用]" not in out

    def test_show_evidence_prints_quote(self, capsys: pytest.CaptureFixture[str]) -> None:
        result = build_result([{"text": "结论", "citations": [1]}], [make_hit(1)])
        _print_result(result, show_evidence=True)
        out = capsys.readouterr().out

        assert "用来验证引用定位" in out

    def test_hide_evidence_by_default(self, capsys: pytest.CaptureFixture[str]) -> None:
        result = build_result([{"text": "结论", "citations": [1]}], [make_hit(1)])
        _print_result(result, show_evidence=False)
        assert "用来验证引用定位" not in capsys.readouterr().out

    def test_reports_unused_hits(self, capsys: pytest.CaptureFixture[str]) -> None:
        result = build_result(
            [{"text": "只引第一段", "citations": [1]}], [make_hit(1), make_hit(2)]
        )
        _print_result(result, show_evidence=False)
        assert "1 段召回未被引用" in capsys.readouterr().out

    def test_reports_token_usage(self, capsys: pytest.CaptureFixture[str]) -> None:
        result = build_result([{"text": "结论", "citations": [1]}], [make_hit(1)])
        _print_result(result, show_evidence=False)
        out = capsys.readouterr().out
        assert "输入 1200" in out
        assert "输出 180" in out


class TestEarlyExits:
    def test_missing_db_returns_2(
        self, tmp_path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        code = main(["问题", "--db", str(tmp_path / "nope.sqlite3")])
        assert code == 2
        assert "找不到知识库" in capsys.readouterr().err

    def test_missing_api_key_returns_2(
        self, tmp_path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """缺密钥要在**打开库之前**就失败，不能先编码 211 块向量再报错。

        入口层会读当前目录的 ``.env``，所以必须把工作目录挪到空的临时目录，
        才能构造出"环境变量和 .env 都没有"这个真实缺省场景；否则在仓库根
        跑测试时会读到开发者自己的 .env，用例通过与否取决于本机配置。
        """
        monkeypatch.chdir(tmp_path)
        monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
        db = tmp_path / "kb.sqlite3"
        db.write_bytes(b"")

        code = main(["问题", "--db", str(db)])

        assert code == 2
        assert "DEEPSEEK_API_KEY" in capsys.readouterr().err
