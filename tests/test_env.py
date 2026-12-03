"""``.env`` 读取测试（入口层）。

重点不是"能不能解析"，而是**不覆盖已有的环境变量**：本地文件不该顶掉
CI 或线上注入的密钥。这条错了，排查时会变成"为什么我的 key 不生效"。
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from paper_evidence_qa.env import load_dotenv


def write(tmp_path: Path, text: str) -> Path:
    path = tmp_path / ".env"
    path.write_text(text, encoding="utf-8")
    return path


class TestParsing:
    def test_injects_plain_pair(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("PAPER_QA_TEST_KEY", raising=False)
        path = write(tmp_path, "PAPER_QA_TEST_KEY=abc123\n")

        assert load_dotenv(path) == {"PAPER_QA_TEST_KEY": "abc123"}

    def test_skips_comments_and_blanks(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("A_KEY", raising=False)
        path = write(tmp_path, "# 注释\n\nA_KEY=v\n   \n# 又一行注释\n")

        assert load_dotenv(path) == {"A_KEY": "v"}

    @pytest.mark.parametrize("quoted", ['"abc"', "'abc'"])
    def test_strips_paired_quotes(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, quoted: str
    ) -> None:
        monkeypatch.delenv("Q_KEY", raising=False)
        path = write(tmp_path, f"Q_KEY={quoted}\n")

        assert load_dotenv(path)["Q_KEY"] == "abc"

    def test_keeps_unpaired_quote(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """半截引号多半是密钥本身就含引号，别自作聪明地砍掉。"""
        monkeypatch.delenv("Q_KEY", raising=False)
        path = write(tmp_path, 'Q_KEY=sk-"abc\n')

        assert load_dotenv(path)["Q_KEY"] == 'sk-"abc'

    def test_supports_export_prefix(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("E_KEY", raising=False)
        path = write(tmp_path, "export E_KEY=v\n")

        assert load_dotenv(path) == {"E_KEY": "v"}

    def test_splits_on_first_equals_only(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """密钥里可能有 ``=``，按第一个切。"""
        monkeypatch.delenv("S_KEY", raising=False)
        path = write(tmp_path, "S_KEY=ab=cd=ef\n")

        assert load_dotenv(path)["S_KEY"] == "ab=cd=ef"

    def test_ignores_lines_without_equals(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        path = write(tmp_path, "JUST_A_WORD\n")
        assert load_dotenv(path) == {}

    def test_ignores_empty_key(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        path = write(tmp_path, "=value\n")
        assert load_dotenv(path) == {}

    def test_trims_trailing_whitespace(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Windows 上复制粘贴常带尾部空格，密钥带空格会直接 401。"""
        monkeypatch.delenv("W_KEY", raising=False)
        path = write(tmp_path, "W_KEY=abc   \n")

        assert load_dotenv(path)["W_KEY"] == "abc"


class TestPrecedence:
    def test_does_not_override_existing(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("P_KEY", "from-env")
        path = write(tmp_path, "P_KEY=from-file\n")

        assert load_dotenv(path) == {}
        assert os.environ["P_KEY"] == "from-env"

    def test_override_true_replaces(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("P_KEY", "from-env")
        path = write(tmp_path, "P_KEY=from-file\n")

        assert load_dotenv(path, override=True) == {"P_KEY": "from-file"}
        assert os.environ["P_KEY"] == "from-file"


class TestMissingFile:
    def test_missing_file_is_not_an_error(self, tmp_path: Path) -> None:
        """可选配置文件不存在不该让命令跑不起来。"""
        assert load_dotenv(tmp_path / "nope.env") == {}

    def test_directory_path_is_not_an_error(self, tmp_path: Path) -> None:
        assert load_dotenv(tmp_path) == {}
