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


class _UaBlockClient:
    """模拟"按 UA 拦爬虫"的站点：无 headers 的请求 403，带浏览器 UA 才给 PDF。"""

    def __init__(self, *, allow_browser: bool) -> None:
        self.allow_browser = allow_browser
        self.requests: list[dict[str, str] | None] = []

    def get(self, url: str, *, headers: dict[str, str] | None = None):
        self.requests.append(headers)
        if headers and self.allow_browser:
            return binary_response(url, SAMPLE_PDF_BYTES, status_code=200)
        return binary_response(url, b"<html>403</html>", status_code=403)


def test_403_retries_once_with_browser_headers_and_succeeds():
    """实测 OJS 站点按 UA 拦爬虫：403 后换浏览器请求头重试一次能拿到 PDF。"""
    url = "https://ojs.example/article/download/1/2"
    client = _UaBlockClient(allow_browser=True)
    fetcher = Fetcher(client)

    data, _digest = fetcher.fetch(url)

    assert data == SAMPLE_PDF_BYTES
    assert len(client.requests) == 2
    assert client.requests[0] is None, "首次仍用工具自己的 UA，不主动伪装"
    assert "Mozilla" in (client.requests[1] or {}).get("User-Agent", "")


def test_403_twice_still_fails_with_download_failed():
    """安全场景：换 UA 仍被拒 → 不无限重试，明确报 HTTP 403。"""
    url = "https://ojs.example/article/download/1/2"
    client = _UaBlockClient(allow_browser=False)
    fetcher = Fetcher(client)

    with pytest.raises(DownloadError) as exc_info:
        fetcher.fetch(url)

    assert exc_info.value.code == ErrorCode.DOWNLOAD_FAILED
    assert "403" in exc_info.value.message
    assert len(client.requests) == 2


def test_404_does_not_retry_with_browser_headers():
    """链接真失效（404）不该换 UA 重试——那是骗自己，重试也拿不到。"""
    url = "https://x/gone.pdf"
    client = FakeBinaryClient()
    client.responses[url] = binary_response(url, b"not found", status_code=404)
    fetcher = Fetcher(client)

    with pytest.raises(DownloadError) as exc_info:
        fetcher.fetch(url)

    assert exc_info.value.code == ErrorCode.DOWNLOAD_FAILED
    assert client.call_count == 1

