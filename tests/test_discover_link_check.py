"""链接可用性预检接入发现管线的测试。

要点：预检只改"合规已通过"的候选的 blocker，不动编号与顺序；
默认（``check_links=False``）不触网，保持离线测试与批量评估可复现。
"""

from __future__ import annotations

import httpx

from paper_evidence_qa.discover.service import _check_links, run_discovery
from paper_evidence_qa.discover.view import BlockerCode, CandidateView

from tests.fakes import FakeHttpClient, default_routes

PDF_BYTES = b"%PDF-1.4\n%fake pdf\n%%EOF"


def _view(index: int, url: str | None, blocker: BlockerCode | None = None) -> CandidateView:
    return CandidateView(
        index=index,
        paper_id=f"ppr_{index:016x}",
        title=f"Paper {index}",
        pdf_url=url,
        blocker=blocker,
    )


def _client(handler) -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(handler), follow_redirects=True)


def test_unreachable_link_becomes_blocker_and_keeps_order() -> None:
    views = [
        _view(1, "https://x/ok.pdf"),
        _view(2, "https://x/dead.pdf"),
        _view(3, None, BlockerCode.MISSING_OA_URL),
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/dead.pdf":
            return httpx.Response(404)
        return httpx.Response(200, content=PDF_BYTES)

    checked = _check_links(views, client=_client(handler))

    assert [v.index for v in checked] == [1, 2, 3]
    assert checked[0].can_download is True
    assert checked[1].blocker is BlockerCode.LINK_UNREACHABLE
    assert "404" in (checked[1].blocker_detail or "")
    # 已因合规原因被拦下的不参与预检，原因不被覆盖
    assert checked[2].blocker is BlockerCode.MISSING_OA_URL


def test_only_compliant_links_are_probed() -> None:
    """合规不通过的候选连请求都不该发（预检不是合规判定）。"""
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(str(request.url))
        return httpx.Response(200, content=PDF_BYTES)

    views = [
        _view(1, "https://x/ok.pdf"),
        _view(2, "https://x/blocked.pdf", BlockerCode.OA_NOT_CONFIRMED),
        _view(3, None),
    ]

    _check_links(views, client=_client(handler))

    assert calls == ["https://x/ok.pdf"]


def test_run_discovery_check_links_marks_dead_candidate() -> None:
    """走真实管线：check_links=True 时，404 链接的候选被改标且不能下载。"""
    baseline = run_discovery("chunk size retrieval", limit=10, http=FakeHttpClient(default_routes()))
    targets = [v for v in baseline.views if v.can_download and v.pdf_url]
    assert targets, "离线样本里应该有可下载候选"
    dead_url = targets[0].pdf_url
    dead_index = targets[0].index

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        wanted = dead_url.replace("https://", "").replace("http://", "")
        if wanted in url:
            return httpx.Response(404)
        return httpx.Response(200, content=PDF_BYTES)

    run = run_discovery(
        "chunk size retrieval",
        limit=10,
        http=FakeHttpClient(default_routes()),
        check_links=True,
        probe_http=_client(handler),
    )

    by_index = {v.index: v for v in run.views}
    assert by_index[dead_index].blocker is BlockerCode.LINK_UNREACHABLE
    assert "404" in (by_index[dead_index].blocker_detail or "")
    # 其余候选的判定不受影响（原本可下载的仍可下载，除了那一条死链）
    survivors = [
        v for v in run.views
        if v.can_download and v.index != dead_index
    ]
    assert {v.index for v in survivors} == {v.index for v in targets if v.index != dead_index}


def test_check_links_off_by_default_does_not_probe() -> None:
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(str(request.url))
        return httpx.Response(200, content=PDF_BYTES)

    run = run_discovery(
        "chunk size retrieval",
        limit=10,
        http=FakeHttpClient(default_routes()),
        probe_http=_client(handler),
    )

    assert calls == []
    assert not any(v.blocker is BlockerCode.LINK_UNREACHABLE for v in run.views)
