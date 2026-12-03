"""可读文件名的硬链接层：只加名字，不动内容寻址。"""
from __future__ import annotations

import os
from pathlib import Path

import pytest

from paper_evidence_qa.discover.naming import (
    backfill_readable_links,
    ensure_readable_link,
    readable_filename,
)

SHA = "28296441e7a995a64436dd9e065814faac24a395fd6754ccd2c58149f3ace660"


class TestReadableFilename:
    def test_keeps_title_and_short_hash(self) -> None:
        name = readable_filename("Dense X Retrieval: What Retrieval Granularity?", SHA)
        assert name == "Dense X Retrieval_ What Retrieval Granularity__28296441.pdf"

    def test_replaces_characters_windows_forbids(self) -> None:
        """标题里一个 / 就能把路径拆成两层目录，必须换成下划线。"""
        name = readable_filename('a/b\\c:d*e?f"g<h>i|j', SHA)
        assert not any(ch in name for ch in '/\\:*?"<>|')
        assert name.endswith("_28296441.pdf")

    def test_strips_trailing_dot_and_space(self) -> None:
        """Windows 不接受以点或空格结尾的段名，建链接会直接失败。"""
        name = readable_filename("Title. ", SHA)
        assert name == "Title_28296441.pdf"

    def test_empty_title_falls_back(self) -> None:
        assert readable_filename(None, SHA) == "untitled_28296441.pdf"
        assert readable_filename("   ", SHA) == "untitled_28296441.pdf"

    def test_reserved_device_name_is_prefixed(self) -> None:
        """CON.pdf 在 Windows 上是设备名，不是文件。"""
        assert readable_filename("CON", SHA).startswith("_CON")

    def test_long_title_is_truncated_but_hash_survives(self) -> None:
        name = readable_filename("很长" * 200, SHA)
        assert len(name) <= 80 + len("_28296441.pdf")
        assert name.endswith("_28296441.pdf")


class TestEnsureReadableLink:
    def test_creates_hard_link_sharing_content(self, tmp_path: Path) -> None:
        source = tmp_path / f"{SHA}.pdf"
        source.write_bytes(b"%PDF-1.4 fake")

        target = ensure_readable_link(tmp_path, SHA, "Dense X Retrieval")

        assert target is not None and target.is_file()
        assert target.read_bytes() == b"%PDF-1.4 fake"
        # 硬链接：同一 inode，不占第二份空间，也不复制
        assert os.stat(source).st_ino == os.stat(target).st_ino

    def test_is_idempotent(self, tmp_path: Path) -> None:
        source = tmp_path / f"{SHA}.pdf"
        source.write_bytes(b"x")

        first = ensure_readable_link(tmp_path, SHA, "T")
        second = ensure_readable_link(tmp_path, SHA, "T")

        assert first == second
        assert len(list((tmp_path / "by-title").glob("*.pdf"))) == 1

    def test_missing_source_returns_none(self, tmp_path: Path) -> None:
        """没有源文件时不能凭空造一个空 PDF，那是伪造内容。"""
        assert ensure_readable_link(tmp_path, SHA, "T") is None
        assert not (tmp_path / "by-title").exists()

    def test_hash_is_in_the_directory_not_flat(self, tmp_path: Path) -> None:
        """必须放进子目录：registered_files_in 用 glob('*.pdf') 非递归扫顶层，
        可读名一旦落到顶层，就会被当成"未登记的文件"或被误拾取。"""
        (tmp_path / f"{SHA}.pdf").write_bytes(b"x")
        target = ensure_readable_link(tmp_path, SHA, "T")

        assert target is not None
        assert target.parent.name == "by-title"
        assert list(tmp_path.glob("*.pdf")) == [tmp_path / f"{SHA}.pdf"]


class TestBackfill:
    def test_counts_linked_and_skipped(self, tmp_path: Path) -> None:
        (tmp_path / f"{SHA}.pdf").write_bytes(b"x")

        linked, skipped = backfill_readable_links(
            tmp_path,
            [(SHA, "有标题"), ("deadbeef", "文件不在"), (SHA, None)],
        )

        # 第 1 条建成 标题_sha8；第 2 条源文件不在，跳过；第 3 条无标题但源文件在，
        # 建成 untitled_sha8（用户至少能靠哈希对上 paper_files 那一行）。
        assert (linked, skipped) == (2, 1)

    @pytest.mark.parametrize("title", ["", None])
    def test_no_title_still_gets_readable_name(self, tmp_path: Path, title) -> None:
        """标题缺失时要建 untitled_<sha8>，而不是跳过：
        用户至少能靠哈希对上 paper_files 里的那一行。"""
        (tmp_path / f"{SHA}.pdf").write_bytes(b"x")
        linked, _ = backfill_readable_links(tmp_path, [(SHA, title)])
        assert linked == 1
        assert (tmp_path / "by-title" / f"untitled_{SHA[:8]}.pdf").is_file()
