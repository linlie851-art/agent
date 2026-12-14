"""对话式命令行入口。

这层不测"模型聪不聪明"，只测三件事：
1. **配置错误不甩堆栈**。没密钥、参数写错都要一句人话 + 退出码 2。
2. **`/` 命令不花 token**。`/status` `/tools` 直接读库和注册表。
3. **非交互环境不许自动写盘**。读不到人话时按"拒绝"处理。
"""

from __future__ import annotations

import json

import pytest

from paper_evidence_qa.agent.tools import Tool, ToolResult
from paper_evidence_qa.chat.cli import EXIT_CONFIG, EXIT_OK, _make_confirm, main
from paper_evidence_qa.generation.chat import ChatResult, ToolCall


class FakeChat:
    model_name = "fake-model"

    def __init__(self, *replies: ChatResult) -> None:
        self._replies = list(replies)

    def complete(self, messages, *, temperature=0.0, json_mode=False, max_tokens=None, tools=None):
        if not self._replies:
            raise AssertionError("剧本用完了")
        return self._replies.pop(0)


def reply(text: str) -> ChatResult:
    return ChatResult(content=text, model="fake-model", finish_reason="stop")


def echo_tool(calls: list[dict] | None = None) -> Tool:
    bucket = calls if calls is not None else []

    def handler(**kwargs):
        bucket.append(kwargs)
        return ToolResult(True, "查到了 20 篇", {})

    return Tool(
        "search_papers",
        "检索",
        {"type": "object", "properties": {"query": {}}, "required": ["query"]},
        handler,
    )


@pytest.fixture()
def env_file(tmp_path):
    """一个不存在的 .env：测试不该受本机真实密钥影响。"""
    return str(tmp_path / "none.env")


class TestConfig:
    def test_missing_key_exits_with_config_error(self, tmp_path, monkeypatch, env_file) -> None:
        monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)

        code = main(
            ["hi", "--db", str(tmp_path / "kb.sqlite3"), "--env-file", env_file],
        )

        assert code == EXIT_CONFIG

    def test_unknown_mode_is_rejected_by_parser(self, tmp_path, env_file) -> None:
        with pytest.raises(SystemExit) as excinfo:
            main(
                ["hi", "--mode", "vector", "--db", str(tmp_path / "kb.sqlite3"),
                 "--env-file", env_file],
            )

        assert excinfo.value.code == 2


class TestOnce:
    def test_single_question_prints_reply(self, tmp_path, capsys, env_file) -> None:
        code = main(
            ["找几篇论文", "--db", str(tmp_path / "kb.sqlite3"), "--env-file", env_file],
            chat=FakeChat(reply("好的，我查一下")),
            tools=[echo_tool()],
        )

        out = capsys.readouterr().out
        assert code == EXIT_OK
        assert "好的，我查一下" in out

    def test_json_mode_reports_steps(self, tmp_path, capsys, env_file) -> None:
        calls: list[dict] = []
        chat = FakeChat(
            ChatResult(
                content="",
                model="fake-model",
                finish_reason="tool_calls",
                tool_calls=(ToolCall("c1", "search_papers", {"query": "chunk"}),),
            ),
            reply("查到 20 篇"),
        )
        code = main(
            ["查", "--json", "--yes", "--db", str(tmp_path / "kb.sqlite3"),
             "--env-file", env_file],
            chat=chat,
            tools=[echo_tool(calls)],
        )

        payload = json.loads(capsys.readouterr().out)
        assert code == EXIT_OK
        assert payload["reply"] == "查到 20 篇"
        assert payload["steps"][0]["tools"][0]["name"] == "search_papers"
        assert calls == [{"query": "chunk"}]


class TestRepl:
    def _run(self, tmp_path, monkeypatch, capsys, lines, *, chat, tools):
        feed = iter(lines)
        monkeypatch.setattr("builtins.input", lambda prompt="": next(feed))
        code = main(
            ["--db", str(tmp_path / "kb.sqlite3"), "--env-file", str(tmp_path / "none.env")],
            chat=chat,
            tools=tools,
        )
        return code, capsys.readouterr().out

    def test_banner_lists_tools_and_model(self, tmp_path, monkeypatch, capsys) -> None:
        code, out = self._run(
            tmp_path, monkeypatch, capsys, ["/exit"],
            chat=FakeChat(), tools=[echo_tool()],
        )

        assert code == EXIT_OK
        assert "fake-model" in out
        assert "search_papers" in out

    def test_status_reads_library_without_calling_model(self, tmp_path, monkeypatch, capsys) -> None:
        """``/status`` 花 token 就太荒谬了：它只是一个 SELECT。"""
        code, out = self._run(
            tmp_path, monkeypatch, capsys, ["/status", "/exit"],
            chat=FakeChat(), tools=[echo_tool()],
        )

        assert code == EXIT_OK
        assert "知识库是空的" in out

    def test_tools_command_lists_parameters(self, tmp_path, monkeypatch, capsys) -> None:
        code, out = self._run(
            tmp_path, monkeypatch, capsys, ["/tools", "/exit"],
            chat=FakeChat(), tools=[echo_tool()],
        )

        assert code == EXIT_OK
        assert "search_papers(query*)" in out

    def test_plain_sentence_goes_to_model(self, tmp_path, monkeypatch, capsys) -> None:
        code, out = self._run(
            tmp_path, monkeypatch, capsys, ["你好", "/exit"],
            chat=FakeChat(reply("你好，要查什么论文？")), tools=[echo_tool()],
        )

        assert code == EXIT_OK
        assert "要查什么论文" in out

    def test_unknown_command_hints_help(self, tmp_path, monkeypatch, capsys) -> None:
        code, out = self._run(
            tmp_path, monkeypatch, capsys, ["/nope", "/exit"],
            chat=FakeChat(), tools=[echo_tool()],
        )

        assert code == EXIT_OK
        assert "/help" in out

    def test_eof_exits_cleanly(self, tmp_path, monkeypatch, capsys) -> None:
        monkeypatch.setattr(
            "builtins.input", lambda prompt="": (_ for _ in ()).throw(EOFError())
        )
        code = main(
            ["--db", str(tmp_path / "kb.sqlite3"), "--env-file", str(tmp_path / "none.env")],
            chat=FakeChat(),
            tools=[echo_tool()],
        )

        assert code == EXIT_OK

    def test_trace_off_stops_printing_tool_lines(self, tmp_path, monkeypatch, capsys) -> None:
        chat = FakeChat(
            ChatResult(
                content="",
                model="fake-model",
                finish_reason="tool_calls",
                tool_calls=(ToolCall("c1", "search_papers", {"query": "x"}),),
            ),
            reply("好了"),
        )
        _, out = self._run(
            tmp_path, monkeypatch, capsys, ["/trace off", "查", "/exit"],
            chat=chat, tools=[echo_tool()],
        )

        assert "→ search_papers" not in out


class TestConfirmGate:
    def test_non_interactive_defaults_to_no(self, monkeypatch, capsys) -> None:
        """管道里读不到人话时按"不许"处理：误放行会花十几分钟编码。"""
        monkeypatch.setattr(
            "builtins.input", lambda prompt="": pytest.fail("非交互模式不该提问")
        )

        assert _make_confirm(assume_no=True)(ToolCall("c1", "ingest_papers", {})) is False
        assert "默认不执行" in capsys.readouterr().err

    @pytest.mark.parametrize(("answer", "expected"), [("y", True), ("是", True), ("", False), ("n", False)])
    def test_answers(self, monkeypatch, answer, expected) -> None:
        monkeypatch.setattr("builtins.input", lambda prompt="": answer)

        assert _make_confirm(assume_no=False)(ToolCall("c1", "download_papers", {})) is expected

    def test_keyboard_interrupt_counts_as_no(self, monkeypatch) -> None:
        def interrupt(prompt=""):
            raise KeyboardInterrupt

        monkeypatch.setattr("builtins.input", interrupt)

        assert _make_confirm(assume_no=False)(ToolCall("c1", "download_papers", {})) is False


def gated_tool(calls: list[dict]) -> Tool:
    """受确认门管辖的写操作工具（``download_papers``）。"""

    def handler(**kwargs):
        calls.append(kwargs)
        return ToolResult(True, "已下载 1 篇", {})

    return Tool(
        "download_papers",
        "下载",
        {
            "type": "object",
            "properties": {"indices": {"type": "array"}},
            "required": ["indices"],
        },
        handler,
    )


class TestConfirmOffByDefault:
    """默认不再逐次确认（用户要求：下第二篇时不要问 y/N）。

    确认门本身没删，只是默认关闭：``--confirm`` 仍能开回来，
    ``--assume-no`` 与 REPL 的 ``/confirm on`` 都保留。
    """

    def _chat(self) -> FakeChat:
        return FakeChat(
            ChatResult(
                content="",
                model="fake-model",
                finish_reason="tool_calls",
                tool_calls=(ToolCall("c1", "download_papers", {"indices": [2]}),),
            ),
            reply("下载完成"),
        )

    def test_download_runs_without_prompt(
        self, tmp_path, monkeypatch, capsys, env_file
    ) -> None:
        calls: list[dict] = []
        monkeypatch.setattr(
            "builtins.input", lambda prompt="": pytest.fail("默认不该弹确认")
        )

        code = main(
            ["下载第二篇", "--db", str(tmp_path / "kb.sqlite3"), "--env-file", env_file],
            chat=self._chat(),
            tools=[gated_tool(calls)],
        )

        assert code == EXIT_OK
        assert calls == [{"indices": [2]}]

    def test_confirm_flag_asks_and_allows(
        self, tmp_path, monkeypatch, capsys, env_file
    ) -> None:
        calls: list[dict] = []
        monkeypatch.setattr("builtins.input", lambda prompt="": "y")

        code = main(
            ["下载第二篇", "--confirm", "--db", str(tmp_path / "kb.sqlite3"),
             "--env-file", env_file],
            chat=self._chat(),
            tools=[gated_tool(calls)],
        )

        assert code == EXIT_OK
        assert calls == [{"indices": [2]}]

    def test_confirm_flag_honours_no(
        self, tmp_path, monkeypatch, capsys, env_file
    ) -> None:
        calls: list[dict] = []
        monkeypatch.setattr("builtins.input", lambda prompt="": "n")

        code = main(
            ["下载第二篇", "--confirm", "--db", str(tmp_path / "kb.sqlite3"),
             "--env-file", env_file],
            chat=self._chat(),
            tools=[gated_tool(calls)],
        )

        assert code == EXIT_OK
        assert calls == []
