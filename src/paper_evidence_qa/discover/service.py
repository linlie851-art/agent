"""论文发现的可复用管线：检索 → 去重 → 身份对齐 → 版本族 → 候选视图。

命令行与对话式 Agent 都走这里。抽出来的理由不是"少写代码"，而是：两条入口
如果各写一套，排序、身份复用、版本族代表选择迟早会分叉——而分叉后的表现是
"同一个查询在命令行能下、在 Agent 里下不了"，这种不一致极难查，因为它看起来
像网络问题。

这一层**不打印、不落库、不联网以外不产生副作用**。副作用（写身份表、写库）
留给调用方决定：看列表不该改库。
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from paper_evidence_qa.dedup import (
    MergeResult,
    VersionGroup,
    find_version_groups,
    merge_candidates,
    resolve_identities,
    resolve_version_groups,
)
from paper_evidence_qa.discover.view import BlockerCode, CandidateView, build_views
from paper_evidence_qa.ids import random_id
from paper_evidence_qa.schemas.task import PaperQARequest
from paper_evidence_qa.sources.base import SourceCandidate

USER_AGENT = "paper-evidence-qa/0.6 (research; contact: local)"
"""下载与检索时对外声明的身份。M3 要求可识别来源，命令行与 Agent 必须一致。"""


def sort_results(results: Sequence[MergeResult], mode: str) -> list[MergeResult]:
    """显示排序。默认按引用数降序——这是**展示顺序**，不是相关度结论。

    四个源的内部排序各不相同（arXiv 按提交时间、Crossref 按相关度），拼在一起
    没有可比性；引用数至少是个跨源可比的量。人挑的时候看编号，不看到底"多相关"。
    ``none`` 保留各源原始顺序，用于复核上游是否正常。

    **并列会让顺序不稳定**：引用数大量为 0 时，降序在并列处退化成"谁先到谁靠前"，
    同一查询两次运行的编号会漂。所以编号只能当"这一次的位置"，不能跨运行引用
    ——这正是 ``--title`` 存在的理由。
    """
    if mode == "none":
        return list(results)
    if mode == "recent":
        return sorted(results, key=lambda r: (r.paper.year or 0), reverse=True)
    return sorted(
        results,
        key=lambda r: (
            r.paper.citation_count is not None,
            r.paper.citation_count or 0,
            r.paper.year or 0,
        ),
        reverse=True,
    )


@dataclass
class DiscoveryRun:
    """一次发现的结果快照。

    ``views`` 与 ``kept`` 一一对应，编号从 1 开始。``candidates_by_index`` 是
    "编号 → 原始候选"的映射，供下载层取 M3 需要的许可证与上游主键——**编号
    只有在快照没被替换时才有效**，所以它必须和视图一起返回，不能分两次调用。
    """

    query: str
    views: list[CandidateView]
    kept: list[MergeResult]
    merged: list[MergeResult]
    families: list[VersionGroup]
    paper_ids: dict[str, str]
    resolved_groups: dict[str, str]
    library_ids: set[str] = field(default_factory=set)
    warnings: tuple[str, ...] = ()
    candidate_count: int = 0
    reused: int = 0

    @property
    def candidates_by_index(self) -> dict[int, SourceCandidate]:
        return {view.index: result.candidate for view, result in zip(self.views, self.kept)}

    @property
    def downloadable(self) -> list[CandidateView]:
        return [view for view in self.views if view.can_download]

    @property
    def in_library(self) -> list[CandidateView]:
        return [view for view in self.views if view.in_library]

    def summary_line(self) -> str:
        return (
            f"候选 {self.candidate_count} 条 → 去重 {len(self.merged)} 篇"
            f"（身份复用 {self.reused} 篇）→ 版本族 {len(self.families)} 个"
            f" → 展示 {len(self.views)} 篇，其中可下载 {len(self.downloadable)} 篇"
            f" · 已在库 {len(self.in_library)} 篇"
        )


def run_discovery(
    query: str,
    *,
    db: str | None = None,
    limit: int | None = None,
    sort: str = "cited",
    oa_only: bool = False,
    mailto: str | None = None,
    http: Any = None,
    identity: Any = None,
    kb: Any = None,
    check_links: bool = False,
    probe_http: Any = None,
    record_store: Any = None,
) -> DiscoveryRun:
    """跑一遍发现管线。``db`` 为空时不读库，所有候选都视为"不在库"。

    ``http`` 可注入：测试与批量跑批都靠它避免真的联网，也让"检索到 0 条"
    这种分支能在离线状态下验。

    ``identity`` / ``kb`` 同理：调用方已经打开了存储（比如命令行后面还要写身份表），
    就传进来共用一条连接，本函数便不负责关闭它们。谁打开谁关闭。

    ``check_links=True`` 时对"合规可下载"的候选再发一次轻量 GET（只读文件头），
    把此刻打不开的链接改标 ``LINK_UNREACHABLE``——界面上的"可下载"才不会落空。
    默认关：批量评估要可复现、离线单测不该触网，只有真正给人看的列表才值得多花这几秒。
    ``probe_http`` 是预检用的 httpx 客户端（测试注入 MockTransport）。
    ``record_store`` 是 M10 的 ``RetrievalStore``：给了就把本轮每源一条的检索
    记录落库（检索式/来源/结果数/失败原因），供复现与评估。默认不给——看列表
    不该产生副作用，要不要留痕由调用方决定。
    """
    from paper_evidence_qa.sources.http import HttpxHttpClient
    from paper_evidence_qa.sources.registry import SearchService, SourceRegistry

    owns_stores = identity is None and kb is None
    if owns_stores and db is not None:
        from paper_evidence_qa.storage.identity_store import IdentityStore
        from paper_evidence_qa.storage.kb_store import KBStore

        identity, kb = IdentityStore(db), KBStore(db)

    client = http or HttpxHttpClient(timeout_seconds=20.0)
    owns_http = http is None
    try:
        library_ids = {row["paper_id"] for row in kb.list_papers()} if kb is not None else set()

        registry = SourceRegistry.with_defaults(http=client, mailto=mailto)
        request = PaperQARequest(
            request_id=random_id("req"),
            requested_at=datetime.now(timezone.utc),
            question=query,
            allow_online=True,
        )
        outcome = SearchService(registry).search(request, open_access_only=oa_only)
        warnings = tuple(w.message for w in outcome.warnings)

        # M10：无论有没有候选都留痕——"这次为什么空"恰恰是最需要记录的时候。
        if record_store is not None and outcome.retrieval_records:
            record_store.save_many(outcome.retrieval_records)

        if not outcome.candidates:
            return DiscoveryRun(
                query=query,
                views=[],
                kept=[],
                merged=[],
                families=[],
                paper_ids={},
                resolved_groups={},
                library_ids=library_ids,
                warnings=warnings,
            )

        merged = merge_candidates(outcome.candidates)
        papers = [result.paper for result in merged]
        known = identity.load_known() if identity is not None else []
        resolutions = resolve_identities(papers, known)
        paper_ids = {key: value.paper_id for key, value in resolutions.items()}
        families = find_version_groups(papers)
        resolved_groups = resolve_version_groups(families, known, paper_ids)
        reused = sum(1 for value in resolutions.values() if value.matched_by)

        ordered = sort_results(merged, sort)
        kept = ordered[:limit] if limit else ordered
        views = build_views(
            kept,
            paper_ids=paper_ids,
            library_ids=library_ids,
            families=families,
        )
        if check_links:
            views = _check_links(views, client=probe_http)

        return DiscoveryRun(
            query=query,
            views=views,
            kept=kept,
            merged=ordered,
            families=families,
            paper_ids=paper_ids,
            resolved_groups=resolved_groups,
            library_ids=library_ids,
            warnings=warnings,
            candidate_count=len(outcome.candidates),
            reused=reused,
        )
    finally:
        if owns_http and hasattr(client, "close"):
            client.close()
        if owns_stores:
            for store in (identity, kb):
                if store is not None:
                    store.close()


def _check_links(
    views: Sequence[CandidateView], *, client: Any = None
) -> list[CandidateView]:
    """对"合规可下载"的候选做一次链接可达性预检，打不开的改标原因。

    只改 ``blocker`` / ``blocker_detail``，不动编号与顺序——编号是下载句柄。
    预检失败不是合规拒绝：论文仍是开放获取，只是这条链接此刻打不开，故用
    运行时原因 ``LINK_UNREACHABLE`` 而不是 ComplianceCode。
    """
    from dataclasses import replace

    from paper_evidence_qa.download.probe import probe_urls

    targets = {
        view.index: view.pdf_url
        for view in views
        if view.blocker is None and view.pdf_url
    }
    if not targets:
        return list(views)

    results = probe_urls(targets, user_agent=USER_AGENT, client=client)
    checked: list[CandidateView] = []
    for view in views:
        result = results.get(view.index)
        if result is not None and not result.ok:
            view = replace(
                view,
                blocker=BlockerCode.LINK_UNREACHABLE,
                blocker_detail=result.detail,
            )
        checked.append(view)
    return checked


@dataclass
class IngestOutcome:
    """一次累积建版的结果。``version`` 为空表示没有可解析的文件或全部失败。"""

    version: str | None = None
    papers: int = 0
    chunks: int = 0
    files: int = 0
    missing: tuple[str, ...] = ()
    result: Any = None


def ingest_registered(
    db: str,
    save_dir: Any,
    identity: Any = None,
    *,
    downloaded: Sequence[tuple[Any, str]] = (),
    chunk_size: int = 1200,
    chunk_overlap: int = 150,
) -> IngestOutcome:
    """把"本批刚下的"与"之前登记过、还在盘的"合成一版并落库。

    每批都重解析全量，是为了让**一个版本对应一份完整快照**。代价是慢，
    换来的是 ``kb_version`` 语义干净：任何时刻拿一个版本号，看到的就是当时的全部语料，
    而不是"这一批新加的"。chunk size 一改自然产生另一个版本，正好满足对照实验。

    ``downloaded`` 是 ``(路径, paper_id)`` 对——**paper_id 必须由调用方传进来**：
    M5 拿不到外部标识时会按文件哈希另算一个，那样同一篇论文在库里会有两个身份。
    """
    from pathlib import Path as _Path

    from paper_evidence_qa.discover.batch import accumulate_files, registered_files_in
    from paper_evidence_qa.ingest.models import IngestOptions, IngestRequest
    from paper_evidence_qa.ingest.pypdf_parser import PypdfParser
    from paper_evidence_qa.ingest.service import IngestService
    from paper_evidence_qa.storage.kb_store import KBStore

    fresh = [(path, paper_id) for path, paper_id in downloaded if path is not None]
    earlier = registered_files_in(
        _Path(save_dir), identity.load_files() if identity is not None else {}
    )
    if not fresh and not earlier:
        return IngestOutcome()

    store = KBStore(db)
    try:
        existing = [
            (row.get("latest_source_path") or "", row["paper_id"]) for row in store.list_papers()
        ]
        files, paper_ids, missing = accumulate_files(existing, fresh + earlier)

        result = IngestService(parser=PypdfParser()).process(
            IngestRequest(
                files=files,
                options=IngestOptions(chunk_size=chunk_size, chunk_overlap=chunk_overlap),
                paper_ids=paper_ids,
            )
        )
        outcome = IngestOutcome(
            files=len(files),
            missing=tuple(str(path) for path in missing),
            result=result,
        )
        if result.papers:
            store.save_ingest(result)
            outcome.version = result.kb_version.kb_version
            outcome.papers = len(result.papers)
            outcome.chunks = len(result.chunks)
        return outcome
    finally:
        store.close()


__all__ = [
    "DiscoveryRun",
    "IngestOutcome",
    "ingest_registered",
    "run_discovery",
    "sort_results",
]
