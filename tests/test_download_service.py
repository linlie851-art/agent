"""下载编排服务 DownloadService 测试（M3-3）。

验证 compliance -> fetch -> DownloadRecord 的编排契约。核心纪律：
1. 合规拒绝 = SKIPPED（不是 FAILED），且零 HTTP 调用；
2. fetch 的异常被翻译成明确状态，不向上炸；
3. 一批里单条失败被隔离，其它照常产出记录。
假客户端沿用 tests/fakes.py 的 FakeBinaryClient，全程离线。
"""

from __future__ import annotations

import pytest

from fakes import SAMPLE_PDF_BYTES, FakeBinaryClient, binary_response
from paper_evidence_qa.download.service import DownloadService
from paper_evidence_qa.schemas.domain import DownloadStatus, OAStatus
from tests.factories import make_paper
from paper_evidence_qa.sources.base import SourceCandidate


def make_candidate(*, oa_status=OAStatus.OPEN, license="cc-by", oa_url="https://x/1.pdf", paper_id=None):
    """构造一篇 M2 候选：paper 承载 OA 状态与链接，license 来自上游。

    PaperRecord 契约：OPEN 必须带 oa_url，CLOSED 不得带 oa_url。
    拒绝场景用 UNKNOWN（可带 oa_url），既触发合规拒绝，数据又合法。
    """
    overrides = {"oa_status": oa_status, "oa_url": oa_url}
    if paper_id is not None:
        overrides["paper_id"] = paper_id
    return SourceCandidate(paper=make_paper(**overrides), license=license)


def make_service(client: FakeBinaryClient) -> DownloadService:
    """被测服务：注入假客户端（真实构造见 service.py 的实现签名）。"""
    return DownloadService(http=client)


def test_rejected_candidate_is_skipped_with_zero_http_calls():
    """未确认开放（UNKNOWN）论文 -> SKIPPED，理由可落记录，且一个请求都不发。"""
    client = FakeBinaryClient()
    service = make_service(client)
    candidate = make_candidate(oa_status=OAStatus.UNKNOWN)

    record = service.download_candidate(candidate)

    assert record.status is DownloadStatus.SKIPPED_NOT_OPEN_ACCESS
    assert record.failure_reason
    assert client.call_count == 0


def test_allowed_candidate_is_downloaded_with_sha256():
    """合规 + 正常 PDF -> DOWNLOADED，sha256 与大小进记录。"""
    url = "https://x/1.pdf"
    client = FakeBinaryClient()
    client.responses[url] = binary_response(url, SAMPLE_PDF_BYTES)
    service = make_service(client)

    record = service.download_candidate(make_candidate(oa_url=url))

    assert record.status is DownloadStatus.DOWNLOADED
    assert record.sha256 is not None and len(record.sha256) == 64
    assert record.file_size_bytes == len(SAMPLE_PDF_BYTES)
    assert record.failure_reason is None
    assert record.url == url


def test_html_content_is_rejected_file_type():
    """合规但拿到 HTML -> REJECTED_FILE_TYPE，异常被翻译成记录。"""
    url = "https://x/page.html"
    client = FakeBinaryClient()
    client.responses[url] = binary_response(url, b"<html>not a pdf</html>")
    service = make_service(client)

    record = service.download_candidate(make_candidate(oa_url=url))

    assert record.status is DownloadStatus.REJECTED_FILE_TYPE
    assert record.failure_reason


def test_http_500_is_failed():
    """合规但服务器 500 -> FAILED，不把失败伪装成跳过。"""
    url = "https://x/500.pdf"
    client = FakeBinaryClient()
    client.responses[url] = binary_response(url, b"boom", status_code=500)
    service = make_service(client)

    record = service.download_candidate(make_candidate(oa_url=url))

    assert record.status is DownloadStatus.FAILED
    assert record.failure_reason


def test_one_failure_does_not_block_other_candidates():
    """失败隔离：一批里跳过 + 成功 + 失败各一条，互不影响。"""
    ok_url, bad_url = "https://x/ok.pdf", "https://x/bad.pdf"
    client = FakeBinaryClient()
    client.responses[ok_url] = binary_response(ok_url, SAMPLE_PDF_BYTES)
    client.responses[bad_url] = binary_response(bad_url, b"boom", status_code=500)
    service = make_service(client)

    skipped = service.download_candidate(make_candidate(oa_status=OAStatus.UNKNOWN, paper_id="ppr_0000000000000002"))
    downloaded = service.download_candidate(make_candidate(oa_url=ok_url, paper_id="ppr_0000000000000003"))
    failed = service.download_candidate(make_candidate(oa_url=bad_url, paper_id="ppr_0000000000000004"))

    assert [skipped.status, downloaded.status, failed.status] == [
        DownloadStatus.SKIPPED_NOT_OPEN_ACCESS,
        DownloadStatus.DOWNLOADED,
        DownloadStatus.FAILED,
    ]
    assert client.call_count == 2  # 只有两条合规的论文发了请求


def test_save_dir_writes_pdf_file(tmp_path):
    """配置落盘目录时，下载成功把字节写成 {sha256}.pdf（内容寻址，天然去重）。"""
    url = "https://x/ok.pdf"
    client = FakeBinaryClient()
    client.responses[url] = binary_response(url, SAMPLE_PDF_BYTES)
    service = DownloadService(http=client, save_dir=tmp_path)

    record = service.download_candidate(make_candidate(oa_url=url))

    saved = tmp_path / f"{record.sha256}.pdf"
    assert record.status is DownloadStatus.DOWNLOADED
    assert saved.exists()
    assert saved.read_bytes() == SAMPLE_PDF_BYTES


def test_no_save_dir_writes_nothing(tmp_path):
    """不配置落盘目录时行为与之前完全一致：记录照常产出，不产生任何文件。"""
    url = "https://x/ok.pdf"
    client = FakeBinaryClient()
    client.responses[url] = binary_response(url, SAMPLE_PDF_BYTES)
    service = DownloadService(http=client)

    record = service.download_candidate(make_candidate(oa_url=url))

    assert record.status is DownloadStatus.DOWNLOADED
    assert list(tmp_path.iterdir()) == []
