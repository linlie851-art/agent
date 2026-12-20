"""批量下载（discover/batch.py）测试。

要守住的两条纪律：

1. **单篇失败不带走整批**——这是主干 B 与 demo 的根本区别。
2. **结果要能分类**——只记"失败"，事后没法回答"为什么这批只下了 3 篇"。
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

from paper_evidence_qa.discover.batch import (
    ItemStatus,
    accumulate_files,
    attach_ingest,
    run_batch,
    summarize,
)
from paper_evidence_qa.discover.view import BlockerCode, build_views
from paper_evidence_qa.dedup import MergeResult
from paper_evidence_qa.ids import random_id
from paper_evidence_qa.ingest.models import IngestResult, PaperIngestFailure, PaperIngestResult
from paper_evidence_qa.schemas.common import ErrorCode
from paper_evidence_qa.schemas.domain import DownloadRecord, DownloadStatus, OAStatus
from paper_evidence_qa.sources.base import SourceCandidate
from tests.factories import make_kb_version, make_paper

SHA = "b" * 64


def make_result(number: int, *, license: str | None = "cc-by", oa_url: str = "https://x/1.pdf"):
    paper = make_paper(
        paper_id=f"ppr_{number:016x}",
        title=f"Paper {number}",
        oa_status=OAStatus.OPEN,
        oa_url=oa_url,
    )
    return MergeResult(
        candidate=SourceCandidate(paper=paper, license=license),
        keys=frozenset(),
        absorbed=0,
        decisions=(),
    )


def ok_record(paper_id: str, url: str = "https://x/1.pdf", *, sha: str = SHA) -> DownloadRecord:
    return DownloadRecord(
        download_id=random_id("dl"),
        paper_id=paper_id,
        url=url,
        status=DownloadStatus.DOWNLOADED,
        checked_at=datetime.now(timezone.utc),
        file_type="pdf",
        file_size_bytes=2048,
        sha256=sha,
    )


def failed_record(paper_id: str, status: DownloadStatus, reason: str) -> DownloadRecord:
    return DownloadRecord(
        download_id=random_id("dl"),
        paper_id=paper_id,
        url="https://x/1.pdf",
        status=status,
        checked_at=datetime.now(timezone.utc),
        failure_reason=reason,
    )


class FakeDownloader:
    """按 paper_id 决定行为的假下载器；``calls`` 用于断言"有没有真的去下"。"""

    def __init__(self, behaviors: dict[str, object]) -> None:
        self.behaviors = behaviors
        self.calls: list[str] = []

    def download_candidate(self, candidate: SourceCandidate) -> DownloadRecord:
        paper_id = candidate.paper.paper_id
        self.calls.append(paper_id)
        behavior = self.behaviors.get(paper_id, Exception(f"没有为 {paper_id} 准备行为"))
        if isinstance(behavior, BaseException):
            raise behavior
        return behavior  # type: ignore[return-value]


def run(results, selected, behaviors, save_dir: Path = Path("data/files"), attempts: int = 1):
    """默认只试一次：测"失败隔离"时不该有重试掺进来，否则断言会变复杂。"""
    views = build_views(results)
    candidates = {view.index: results[view.index - 1].candidate for view in views}
    downloader = FakeDownloader(behaviors)
    report = run_batch(
        views,
        selected,
        candidates=candidates,
        downloader=downloader,
        save_dir=save_dir,
        attempts=attempts,
        sleeper=lambda _seconds: None,
    )
    return report, downloader


def test_success_records_file_path(tmp_path: Path):
    result = make_result(1)
    report, _ = run([result], [1], {result.paper.paper_id: ok_record(result.paper.paper_id)}, tmp_path)

    item = report.items[0]
    assert item.status is ItemStatus.DOWNLOADED
    assert item.sha256 == SHA
    assert item.file_path == tmp_path / f"{SHA}.pdf"
    assert item.chunk_count is None  # 入库还没发生


def test_blocked_view_is_skipped_without_calling_downloader():
    """列表上已经判定下不了，就不能再发一次请求——那既浪费也是审计上的自相矛盾。"""
    # 用明确非开放的授权；空 license 在 OPEN 下已放行，不再是拒绝场景。
    result = make_result(1, license="all-rights-reserved")
    report, downloader = run([result], [1], {})

    item = report.items[0]
    assert item.status is ItemStatus.SKIPPED
    assert item.reason is BlockerCode.LICENSE_NOT_ALLOWED
    assert downloader.calls == []


def test_exception_in_one_item_does_not_stop_batch():
    """第一篇抛异常，第二篇仍要被处理——这是 B-3 的核心。"""
    first, second = make_result(1), make_result(2)
    report, downloader = run(
        [first, second],
        [1, 2],
        {
            first.paper.paper_id: RuntimeError("连接被重置"),
            second.paper.paper_id: ok_record(second.paper.paper_id),
        },
    )

    assert report.items[0].status is ItemStatus.FAILED
    assert report.items[0].reason is BlockerCode.DOWNLOAD_FAILED
    assert "连接被重置" in (report.items[0].detail or "")
    assert report.items[1].status is ItemStatus.DOWNLOADED
    assert len(downloader.calls) == 2


def test_failed_record_is_classified_as_download_failed():
    result = make_result(1)
    report, _ = run(
        [result],
        [1],
        {result.paper.paper_id: failed_record(result.paper.paper_id, DownloadStatus.FAILED, "404")},
    )
    assert report.items[0].status is ItemStatus.FAILED
    assert report.items[0].reason is BlockerCode.DOWNLOAD_FAILED
    assert report.items[0].detail == "404"


def test_rejected_file_type_has_its_own_reason():
    result = make_result(1)
    report, _ = run(
        [result],
        [1],
        {
            result.paper.paper_id: failed_record(
                result.paper.paper_id, DownloadStatus.REJECTED_FILE_TYPE, "text/html"
            )
        },
    )
    assert report.items[0].reason is BlockerCode.REJECTED_FILE_TYPE


def test_items_follow_selected_order():
    results = [make_result(i) for i in range(1, 4)]
    report, _ = run(
        results,
        [3, 1],
        {result.paper.paper_id: ok_record(result.paper.paper_id) for result in results},
    )
    assert [item.index for item in report.items] == [3, 1]


def test_missing_candidate_is_reported_not_silently_skipped():
    """视图说有、候选表里没有，属于调用方 bug：宁可显式失败。"""
    result = make_result(1)
    views = build_views([result])
    report = run_batch(views, [1], candidates={}, downloader=FakeDownloader({}), save_dir=Path("x"))

    assert report.items[0].status is ItemStatus.FAILED
    assert "内部错误" in (report.items[0].detail or "")


# ---------------------------------------------------------------- 重试


class FlakyDownloader:
    """前 ``fail_times`` 次抛超时，之后成功。"""

    def __init__(self, fail_times: int, record: DownloadRecord) -> None:
        self.fail_times = fail_times
        self.record = record
        self.calls = 0

    def download_candidate(self, candidate: SourceCandidate) -> DownloadRecord:
        self.calls += 1
        if self.calls <= self.fail_times:
            raise TimeoutError("The read operation timed out")
        return self.record


def test_transient_timeout_is_retried():
    result = make_result(1)
    downloader = FlakyDownloader(1, ok_record(result.paper.paper_id))
    views = build_views([result])
    report = run_batch(
        views,
        [1],
        candidates={1: result.candidate},
        downloader=downloader,
        save_dir=Path("data/files"),
        attempts=2,
        sleeper=lambda _seconds: None,
    )

    assert downloader.calls == 2
    assert report.items[0].status is ItemStatus.DOWNLOADED


def test_retry_gives_up_and_reports_last_error():
    result = make_result(1)
    downloader = FlakyDownloader(99, ok_record(result.paper.paper_id))
    views = build_views([result])
    report = run_batch(
        views,
        [1],
        candidates={1: result.candidate},
        downloader=downloader,
        save_dir=Path("data/files"),
        attempts=2,
        sleeper=lambda _seconds: None,
    )

    assert downloader.calls == 2
    assert report.items[0].status is ItemStatus.FAILED
    assert "TimeoutError" in (report.items[0].detail or "")


# ------------------------------------------------------------------ 入库回填


def make_ingest_result(*, ok_path: Path, ok_paper: str, fail_path: Path) -> IngestResult:
    return IngestResult(
        papers=[
            PaperIngestResult(
                paper_id=ok_paper,
                source_path=str(ok_path),
                source_file_sha256="c" * 64,
                page_count=9,
                chunk_count=27,
            )
        ],
        failures=[
            PaperIngestFailure(
                source_path=str(fail_path),
                code=ErrorCode.PARSE_FAILED,
                message="没有可提取文本",
            )
        ],
        chunks=[],
        kb_version=make_kb_version(),
    )


def test_attach_ingest_fills_chunk_count_and_errors(tmp_path: Path):
    a, b = make_result(1), make_result(2)
    report, _ = run(
        [a, b],
        [1, 2],
        {
            a.paper.paper_id: ok_record(a.paper.paper_id, sha="d" * 64),
            b.paper.paper_id: ok_record(b.paper.paper_id, sha="e" * 64),
        },
        tmp_path,
    )
    ok_path = tmp_path / f"{'d' * 64}.pdf"
    fail_path = tmp_path / f"{'e' * 64}.pdf"

    attach_ingest(
        report,
        make_ingest_result(ok_path=ok_path, ok_paper=a.paper.paper_id, fail_path=fail_path),
    )

    assert report.items[0].chunk_count == 27
    assert report.items[0].ingest_error is None
    assert report.items[1].chunk_count is None
    assert "parse_failed" in (report.items[1].ingest_error or "")
    # 下载成功这条事实不该被解析失败改写
    assert report.items[1].status is ItemStatus.DOWNLOADED
    assert report.kb_version == make_kb_version().kb_version


def test_summarize_reports_reason_breakdown():
    results = [make_result(i) for i in range(1, 4)]
    results[1] = make_result(2, license="all-rights-reserved")
    report, _ = run(
        results,
        [1, 2, 3],
        {
            results[0].paper.paper_id: ok_record(results[0].paper.paper_id),
            results[2].paper.paper_id: RuntimeError("超时"),
        },
    )
    text = summarize(report)
    assert "下载成功 1 篇" in text
    assert "许可证不在允许清单 1 篇" in text
    assert "下载失败 1 篇" in text


# ---------------------------------------------------------------- 累积建版


def test_accumulate_files_keeps_existing_and_appends_new(tmp_path: Path):
    old_a = tmp_path / "a.pdf"
    old_b = tmp_path / "b.pdf"
    new_c = tmp_path / "c.pdf"
    for path in (old_a, old_b, new_c):
        path.write_bytes(b"%PDF-1.4")

    files, paper_ids, missing = accumulate_files(
        [(str(old_a), "ppr_a"), (str(old_b), "ppr_b")],
        [(new_c, "ppr_c")],
    )

    assert files == [old_a, old_b, new_c]
    assert paper_ids[str(old_a)] == "ppr_a"  # 旧论文的 ID 必须保住
    assert paper_ids[str(new_c)] == "ppr_c"
    assert missing == []


def test_accumulate_files_dedupes_same_path(tmp_path: Path):
    path = tmp_path / "a.pdf"
    path.write_bytes(b"%PDF-1.4")

    files, paper_ids, _ = accumulate_files([(str(path), "ppr_a")], [(path, "ppr_a")])

    assert files == [path]
    assert paper_ids == {str(path): "ppr_a"}


def test_accumulate_files_reports_missing_old_files(tmp_path: Path):
    gone = tmp_path / "gone.pdf"
    new = tmp_path / "new.pdf"
    new.write_bytes(b"%PDF-1.4")

    files, _, missing = accumulate_files([(str(gone), "ppr_gone")], [(new, "ppr_new")])

    assert gone in files  # 仍交给入库层，由它产出结构化失败
    assert missing == [gone]
