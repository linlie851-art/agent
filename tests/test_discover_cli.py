"""发现命令行里可离线验证的策略（discover/cli.py）。

联网检索与下载不放进 pytest（项目纪律），这里只测"落库边界"：
哪些论文该写进身份表、只列表时是否真的零写入。
"""

from __future__ import annotations

from pathlib import Path

from paper_evidence_qa.dedup import MergeResult
from paper_evidence_qa.discover.batch import BatchItem, BatchReport, ItemStatus
from paper_evidence_qa.discover.cli import _save_identities
from paper_evidence_qa.discover.view import BlockerCode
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
