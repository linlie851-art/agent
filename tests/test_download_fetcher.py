"""下载执行器 Fetcher 测试（M3-2）。

全部离线：注入 FakeBinaryClient，模拟正常 / 失败 / 边界 / 安全四类场景。
Fetcher 的契约：失败一律抛 DownloadError（错误码明确），不静默截断、
不把非 PDF 内容当 PDF 落盘。
"""

from __future__ import annotations

import hashlib

import pytest

from fakes import SAMPLE_PDF_BYTES, FakeBinaryClient, binary_response
from paper_evidence_qa.download.errors import DownloadError
from paper_evidence_qa.download.fetcher import Fetcher
from paper_evidence_qa.schemas.common import ErrorCode


def _client_with(url: str, content: bytes, *, status_code: int = 200) -> FakeBinaryClient:
    """构造一个预置了单条路由的假客户端，减少各用例重复代码。"""
    client = FakeBinaryClient()
    client.responses[url] = binary_response(url, content, status_code=status_code)
    return client


def test_fetch_returns_bytes_and_sha256():
    """正常路径：返回文件字节，且 SHA256 与标准库独立复算结果一致。"""
    url = "https://arxiv.org/pdf/2401.00001"
    fetcher = Fetcher(_client_with(url, SAMPLE_PDF_BYTES))

    data, digest = fetcher.fetch(url)

    assert data == SAMPLE_PDF_BYTES
    assert len(digest) == 64
    assert digest == hashlib.sha256(SAMPLE_PDF_BYTES).hexdigest()


def test_http_500_raises_download_failed():
    """失败场景：非 200 状态码报 DOWNLOAD_FAILED，错误详情带 URL。"""
    url = "https://x/1.pdf"
    fetcher = Fetcher(_client_with(url, b"server error", status_code=500))

    with pytest.raises(DownloadError) as exc_info:
        fetcher.fetch(url)

    assert exc_info.value.code == ErrorCode.DOWNLOAD_FAILED
    assert exc_info.value.details["url"] == url


def test_oversized_file_rejected_without_truncation():
    """安全场景：超过大小上限直接报错，绝不静默截断。"""
    url = "https://x/big.pdf"
    oversized = b"x" * (51 * 1024 * 1024)  # 51MB，刚好超过 50MB 上限
    fetcher = Fetcher(_client_with(url, oversized))

    with pytest.raises(DownloadError) as exc_info:
        fetcher.fetch(url)

    assert exc_info.value.code == ErrorCode.DOWNLOAD_FAILED
    assert "超过上限" in exc_info.value.message


def test_html_content_rejected_as_unsupported_type():
    """安全场景：HTML 页面不是 PDF，报 UNSUPPORTED_FILE_TYPE，不落盘。"""
    url = "https://x/page.html"
    fetcher = Fetcher(_client_with(url, b"<html><body>not a pdf</body></html>"))

    with pytest.raises(DownloadError) as exc_info:
        fetcher.fetch(url)

    assert exc_info.value.code == ErrorCode.UNSUPPORTED_FILE_TYPE


def test_empty_content_rejected_as_unsupported_type():
    """边界场景：空响应（0 字节）同样过不了魔数检查。"""
    url = "https://x/empty.pdf"
    fetcher = Fetcher(_client_with(url, b""))

    with pytest.raises(DownloadError) as exc_info:
        fetcher.fetch(url)

    assert exc_info.value.code == ErrorCode.UNSUPPORTED_FILE_TYPE
