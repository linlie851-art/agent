"""链接可用性预检测试（``download/probe.py``）。

全部离线：用 httpx.MockTransport 伪造响应，覆盖 正常 / 失效 / 反爬 / 非 PDF / 网络错误。
契约：预检结论必须与 ``Fetcher.fetch`` 同口径，否则会出现"预检说能下、下载又失败"。
"""

from __future__ import annotations

import httpx

from paper_evidence_qa.download.probe import probe_one, probe_urls

PDF_BYTES = b"%PDF-1.4\n%fake pdf for probe tests\n%%EOF"


def _client(handler) -> httpx.Client:
    return httpx.Client(
        transport=httpx.MockTransport(handler),
        follow_redirects=True,
        headers={"User-Agent": "paper-evidence-qa/test"},
    )


def test_pdf_response_is_ok():
    client = _client(lambda request: httpx.Response(200, content=PDF_BYTES))

    result = probe_one("https://x/ok.pdf", client)

    assert result.ok is True
    assert result.status_code == 200
    assert result.detail == ""


def test_404_is_reported_as_dead_link():
    client = _client(lambda request: httpx.Response(404, content=b"<html>not found</html>"))

    result = probe_one("https://x/gone.pdf", client)

    assert result.ok is False
    assert "404" in result.detail
    assert "失效" in result.detail


def test_403_retries_with_browser_user_agent():
    """与 Fetcher 同一条策略：403 换浏览器 UA 重试一次，成功即算可达。"""
    seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        ua = request.headers.get("User-Agent", "")
        seen.append(ua)
        if ua.startswith("Mozilla"):
            return httpx.Response(200, content=PDF_BYTES)
        return httpx.Response(403, content=b"<html>blocked</html>")

    result = probe_one("https://ojs.example/download/1/2", _client(handler))

    assert result.ok is True
    assert len(seen) == 2
    assert seen[1].startswith("Mozilla")


def test_403_after_retry_is_reported_as_refused():
    client = _client(lambda request: httpx.Response(403, content=b"<html>blocked</html>"))

    result = probe_one("https://ojs.example/download/1/2", client)

    assert result.ok is False
    assert result.status_code == 403
    assert "拒绝访问" in result.detail


def test_200_html_is_not_a_pdf():
    client = _client(
        lambda request: httpx.Response(
            200, content=b"<html>landing page</html>",
            headers={"content-type": "text/html"},
        )
    )

    result = probe_one("https://x/landing", client)

    assert result.ok is False
    assert "不是 PDF" in result.detail


def test_network_error_is_reported_not_raised():
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectTimeout("timeout")

    result = probe_one("https://slow.example/1.pdf", _client(handler))

    assert result.ok is False
    assert result.status_code is None
    assert "访问失败" in result.detail


def test_probe_urls_maps_back_by_key_and_isolates_failures():
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/dead.pdf":
            return httpx.Response(404)
        return httpx.Response(200, content=PDF_BYTES)

    urls = {
        1: "https://x/ok1.pdf",
        2: "https://x/dead.pdf",
        3: "https://x/ok3.pdf",
    }
    results = probe_urls(urls, client=_client(handler), max_workers=2)

    assert set(results) == {1, 2, 3}
    assert results[1].ok is True
    assert results[2].ok is False
    assert results[3].ok is True


def test_probe_urls_empty_input_makes_no_client():
    assert probe_urls({}) == {}
