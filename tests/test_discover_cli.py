"""发现命令行里可离线验证的策略（discover/cli.py）。

联网检索与下载不放进 pytest（项目纪律），这里只测"落库边界"：
哪些论文该写进身份表、只列表时是否真的零写入。
"""

from __future__ import annotations

import argparse
from pathlib import Path

from paper_evidence_qa.dedup import MergeResult
from paper_evidence_qa.discover.batch import (
    BatchItem,
    BatchReport,
    ItemStatus,
    registered_files_in,
)
from paper_evidence_qa.discover.cli import (
    _record_files,
    _resolve_selection,
    _save_identities,
    main,
)
from paper_evidence_qa.discover.view import BlockerCode, build_views
from paper_evidence_qa.schemas.domain import OAStatus
from paper_evidence_qa.sources.base import SourceCandidate
from paper_evidence_qa.storage.identity_store import IdentityStore
from tests.factories import make_paper


def make_result(number: int) -> MergeResult:
    paper = make_paper(
        paper_id=f"ppr_{number:016x}",
        title=f"Paper {number}",
        doi=f"10.0000/fixture.{number}",
        oa_status=OAStatus.OPEN,
        oa_url=f"https://x/{number}.pdf",
    )
    return MergeResult(
        candidate=SourceCandidate(paper=paper, license="cc-by"),
        keys=frozenset(),
        absorbed=0,
        decisions=(),
    )


def downloaded(number: int) -> BatchItem:
    return BatchItem(
        index=number,
        paper_id=f"ppr_{number:016x}",
        title=f"Paper {number}",
        status=ItemStatus.DOWNLOADED,
    )


def open_store(tmp_path: Path) -> IdentityStore:
    return IdentityStore(tmp_path / "kb.sqlite3")


def test_only_downloaded_papers_are_written(tmp_path: Path):
    """这一轮看到 3 篇、只下了 1 篇 → 身份表只能有 1 条。

    早先按 demo 的做法写全量，下一次检索报"复用库中 N 篇"而库里只有 1 篇，
    身份表就失去了"库里有谁"的含义。
    """
    results = [make_result(1), make_result(2), make_result(3)]
    report = BatchReport(
        items=[
            downloaded(1),
            BatchItem(2, "ppr_2", "Paper 2", ItemStatus.SKIPPED, BlockerCode.LICENSE_NOT_ALLOWED),
            BatchItem(3, "ppr_3", "Paper 3", ItemStatus.FAILED, BlockerCode.DOWNLOAD_FAILED),
        ]
    )
    store = open_store(tmp_path)
    try:
        _save_identities(store, results, {}, [], {}, report)
        known = store.load_known()
    finally:
        store.close()

    assert [item.paper_id for item in known] == ["ppr_0000000000000001"]


def test_nothing_downloaded_writes_nothing(tmp_path: Path):
    results = [make_result(1)]
    report = BatchReport(
        items=[
            BatchItem(1, "ppr_1", "Paper 1", ItemStatus.SKIPPED, BlockerCode.ALREADY_IN_LIBRARY)
        ]
    )
    store = open_store(tmp_path)
    try:
        _save_identities(store, results, {}, [], {}, report)
        known = store.load_known()
    finally:
        store.close()

    assert known == []


def test_identity_store_none_is_noop():
    """不传 --db 时 identity 为 None，不能因此抛错。"""
    _save_identities(None, [make_result(1)], {}, [], {}, BatchReport(items=[]))


def test_in_library_paper_gets_authors_and_year_filled(tmp_path: Path):
    """老记录只有标题时，检索到它顺手补作者年份——只 UPDATE，不新建行。"""
    result = make_result(1)
    paper_id = result.paper.paper_id
    store = open_store(tmp_path)
    try:
        store.save_metadata(paper_id, title="Paper 1")

        _save_identities(
            store, [result], {}, [], {}, BatchReport(items=[]), {paper_id}
        )

        meta = store.load_metadata([paper_id])[paper_id]
        assert meta.authors == ("Zhang San", "Li Si")
        assert meta.year == 2024
        assert [item.paper_id for item in store.load_known()] == [paper_id]
    finally:
        store.close()


# ---- 按标题选论文（--title）：序号在两次运行之间会漂移，不能当稳定引用 ----


def make_titled(number: int, title: str, *, downloadable: bool = True) -> MergeResult:
    paper = make_paper(
        paper_id=f"ppr_{number:016x}",
        title=title,
        doi=f"10.0000/fixture.{number}",
        oa_status=OAStatus.OPEN if downloadable else OAStatus.CLOSED,
        oa_url=f"https://x/{number}.pdf" if downloadable else None,
    )
    return MergeResult(
        candidate=SourceCandidate(paper=paper, license="cc-by" if downloadable else None),
        keys=frozenset(),
        absorbed=0,
        decisions=(),
    )


def args_for(**overrides) -> argparse.Namespace:
    base = {"pick": None, "title": None, "max_download": 20}
    base.update(overrides)
    return argparse.Namespace(**base)


def test_title_selects_only_matching_candidates():
    """标题筛选要能一次选中"所有讲 chunk 的"，而不是靠人肉抄序号。"""
    views = build_views(
        [
            make_titled(1, "Document Chunking Strategies for RAG"),
            make_titled(2, "Dense Passage Retrieval"),
            make_titled(3, "Chunk Size Effects on Retrieval"),
        ]
    )

    selected = _resolve_selection(args_for(title=["chunk"]), views)

    assert selected == [1, 3]


def test_title_is_case_insensitive_regex():
    """大小写不该由用户猜，正则子串是最省事的表达。"""
    views = build_views([make_titled(1, "Lost in the Middle: LONG CONTEXT")])

    assert _resolve_selection(args_for(title=["long co"]), views) == [1]
    assert _resolve_selection(args_for(title=["^lost in the middle"]), views) == [1]


def test_title_skips_candidates_that_cannot_download():
    """标题匹配但下不了，不该进下载队列——否则报告里全是"选了却没下"。"""
    views = build_views(
        [
            make_titled(1, "Chunking Without OA", downloadable=False),
            make_titled(2, "Chunking With OA"),
        ]
    )

    assert _resolve_selection(args_for(title=["chunking"]), views) == [2]


def test_title_without_match_selects_nothing():
    views = build_views([make_titled(1, "Dense Passage Retrieval")])

    assert _resolve_selection(args_for(title=["chunk"]), views) == []


def test_title_respects_max_download():
    views = build_views([make_titled(i, f"Chunking Part {i}") for i in range(1, 5)])

    assert _resolve_selection(args_for(title=["chunk"], max_download=2), views) == [1, 2]


def test_title_and_pick_conflict_is_config_error(capsys):
    """两个选择器同时给，谁说了算说不清，直接拒。"""
    code = main(["x", "--title", "chunk", "--pick", "1", "--download"])

    assert code == 2
    assert "--title" in capsys.readouterr().err


def test_invalid_title_regex_is_config_error(capsys):
    """正则写错要联网前就报，别跑完 70 条候选才崩。"""
    code = main(["x", "--title", "chunk(", "--download"])

    assert code == 2
    assert "正则" in capsys.readouterr().err


def test_title_requires_download(capsys):
    code = main(["x", "--title", "chunk"])

    assert code == 2
    assert "--download" in capsys.readouterr().err


# ---- 文件登记：跨批次累积建版靠它认人 ----


def test_record_files_registers_downloaded_items(tmp_path: Path):
    """下载完必须登记 sha256 → paper_id，否则下一批入库时这篇会被另算 ID。"""
    store = open_store(tmp_path)
    try:
        _record_files(
            store,
            BatchReport(
                items=[
                    BatchItem(1, "ppr_0000000000000001", "A", ItemStatus.DOWNLOADED,
                              file_path=Path("data/files/aaa.pdf"), sha256="a" * 64),
                    # 失败项不该登记：文件根本不存在
                    BatchItem(2, "ppr_0000000000000002", "B", ItemStatus.FAILED,
                              file_path=Path("data/files/bbb.pdf"), sha256="b" * 64),
                ]
            ),
        )
        links = store.load_files()
    finally:
        store.close()

    assert links == {"a" * 64: "ppr_0000000000000001"}


def test_record_files_none_store_is_noop():
    _record_files(None, BatchReport(items=[]))


def test_registered_files_finds_earlier_downloads(tmp_path: Path):
    """上一轮下的 PDF 还躺在目录里、本批没动它，累积建版也要带上。"""
    (tmp_path / ("c" * 64 + ".pdf")).write_bytes(b"%PDF-1.4")
    (tmp_path / ("d" * 64 + ".pdf")).write_bytes(b"%PDF-1.4")  # 未登记，应被忽略

    found = registered_files_in(tmp_path, {"c" * 64: "ppr_0000000000000003"})

    assert [item[1] for item in found] == ["ppr_0000000000000003"]
    assert found[0][0].name == "c" * 64 + ".pdf"


def test_ingest_only_requires_db(capsys):
    code = main(["x", "--ingest-only"])

    assert code == 2
    assert "--db" in capsys.readouterr().err


def test_ingest_only_conflicts_with_download(capsys):
    """不联网却还要选论文下，语义打架，直接拒。"""
    code = main(["x", "--ingest-only", "--download", "--db", "x.sqlite3"])

    assert code == 2
    assert "--ingest-only" in capsys.readouterr().err


def test_ingest_only_without_registered_files_returns_1(tmp_path: Path, capsys):
    code = main(["x", "--ingest-only", "--db", str(tmp_path / "kb.sqlite3")])

    assert code == 1
    assert "没有登记过任何 PDF" in capsys.readouterr().err
