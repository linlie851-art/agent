"""链接可用性预检：把"元数据上可下载"校准成"现在真能下"。

为什么需要这一层：``compliance.decide`` 只看元数据（开放状态、许可证、有没有
链接），从不访问链接本身。实测中文检索命中的小型 OJS 期刊高频出现两类失败：

- 403：站点按 UA 拦非浏览器请求——换浏览器请求头就能拿到 PDF（可救）；
- 404 / 5xx：文章已撤或链接失效，上游元数据却还停在旧状态（救不了，只能别许诺）。

列表写"可下载"、点下去却下不下来，正是这两类造成的。这里对每条候选链接发
一次轻量 GET：只读文件头 4 字节就断开、不落盘，把"现在就打不开"的结论交给
展示层改标原因（``BlockerCode.LINK_UNREACHABLE``），避免界面撒谎。
"""

from __future__ import annotations

from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import httpx

from paper_evidence_qa.download.fetcher import (
    BROWSER_RETRY_HEADERS,
    PDF_MAGIC,
    UA_BLOCK_STATUS_CODES,
)

PROBE_TIMEOUT_SECONDS = 8.0
PROBE_MAX_WORKERS = 8
DEAD_LINK_STATUS_CODES = frozenset({404, 410})


@dataclass(frozen=True)
class ProbeResult:
    """一条链接的探测结论。``ok=False`` 时 ``detail`` 是给人看的原因。"""

    url: str
    ok: bool
    status_code: int | None = None
    detail: str = ""


def probe_one(url: str, client: httpx.Client) -> ProbeResult:
    """探测单条链接：只读前几字节，不下载整篇。

    判定顺序与 ``Fetcher.fetch`` 保持一致（状态码 → 魔数），否则会出现
    "预检说能下、下载却失败"的第二套口径。403 与下载一样换浏览器请求头重试一次。
    """

    def attempt(headers: dict[str, str] | None) -> tuple[int, bytes]:
        with client.stream("GET", url, headers=headers) as response:
            status = response.status_code
            head = b""
            if status == 200:
                for chunk in response.iter_bytes():
                    head += chunk
                    if len(head) >= len(PDF_MAGIC):
                        break
            return status, head

    try:
        status, head = attempt(None)
        if status in UA_BLOCK_STATUS_CODES:
            status, head = attempt(BROWSER_RETRY_HEADERS)
    except httpx.HTTPError as exc:
        return ProbeResult(url, False, None, f"链接访问失败（{type(exc).__name__}）")

    if status == 200 and head.startswith(PDF_MAGIC):
        return ProbeResult(url, True, status)
    if status == 200:
        return ProbeResult(url, False, status, "链接返回的不是 PDF（可能是落地页）")
    if status in DEAD_LINK_STATUS_CODES:
        return ProbeResult(url, False, status, f"链接已失效（HTTP {status}）")
    if status in UA_BLOCK_STATUS_CODES:
        return ProbeResult(url, False, status, "站点拒绝访问（HTTP 403）")
    return ProbeResult(url, False, status, f"链接返回 HTTP {status}")


def probe_urls(
    urls: Mapping[int, str],
    *,
    user_agent: str | None = None,
    client: httpx.Client | None = None,
    timeout_seconds: float = PROBE_TIMEOUT_SECONDS,
    max_workers: int = PROBE_MAX_WORKERS,
) -> dict[int, ProbeResult]:
    """并发探测多篇的链接。``urls`` 是 "编号/序号 → URL"。

    并发是为了让 20 篇的检索不被 20 次串行等待拖慢；上限 ``PROBE_MAX_WORKERS``
    是对站点的基本礼貌。``client`` 可注入（测试用 MockTransport），谁创建谁关闭。
    """
    if not urls:
        return {}

    owns_client = client is None
    if client is None:
        client = httpx.Client(
            timeout=timeout_seconds,
            follow_redirects=True,
            headers={"User-Agent": user_agent} if user_agent else None,
        )
    try:
        workers = max(1, min(max_workers, len(urls)))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {key: pool.submit(probe_one, url, client) for key, url in urls.items()}
            return {key: future.result() for key, future in futures.items()}
    finally:
        if owns_client:
            client.close()


__all__ = [
    "DEAD_LINK_STATUS_CODES",
    "PROBE_MAX_WORKERS",
    "PROBE_TIMEOUT_SECONDS",
    "ProbeResult",
    "probe_one",
    "probe_urls",
]
