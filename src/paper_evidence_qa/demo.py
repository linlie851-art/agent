from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path

import httpx

from paper_evidence_qa.dedup import (
    MergeResult,
    VersionGroup,
    find_version_groups,
    merge_candidates,
    resolve_identities,
    resolve_version_groups,
)
from paper_evidence_qa.download.compliance import decide
from paper_evidence_qa.download.service import DownloadService
from paper_evidence_qa.ids import random_id
from paper_evidence_qa.ingest.models import IngestOptions, IngestRequest
from paper_evidence_qa.ingest.pypdf_parser import PypdfParser
from paper_evidence_qa.ingest.service import IngestService
from paper_evidence_qa.schemas.domain import DownloadStatus
from paper_evidence_qa.schemas.task import PaperQARequest
from paper_evidence_qa.sources.base import SourceCandidate
from paper_evidence_qa.sources.http import HttpxHttpClient
from paper_evidence_qa.sources.registry import SearchService, SourceRegistry

USER_AGENT = "paper-evidence-qa/0.5 (research; contact: local)"
DEFAULT_MAILTO = "paper-evidence-qa@example.org"


def pick_allowed(candidates: list[SourceCandidate], *, limit: int = 3) -> list[SourceCandidate]:
    """按 M3 合规规则从候选中挑出允许下载者：保持原顺序，最多 limit 个。

    与 DownloadService 使用同一个 decide() 纯函数——两处判断永远一致。
    """
    picked: list[SourceCandidate] = []
    for candidate in candidates:
        paper = candidate.paper
        decision = decide(
            oa_status=paper.oa_status,
            license_value=candidate.license,
            oa_url=paper.oa_url,
        )
        if decision.allowed:
            picked.append(candidate)
            if len(picked) >= limit:
                break
    return picked


def pick_one_per_family(
    results: Sequence[MergeResult],
    families: Sequence[VersionGroup],
) -> list[MergeResult]:
    """同一项工作的多个版本只留一篇去下载。保持输入顺序。

    为什么必须去这一步：``merge_candidates`` 消除的是"同一篇论文的多源记录"，
    但预印本与它的会议版**是两条不同的记录**（DOI 不同、PDF 也不同）。都下都入库，
    同一项工作会在知识库里占多份、同一事实被算成多条证据——chunk 数量翻倍，
    chunk size 对照实验的指标直接失真。

    代表选择：权威版本能下就下权威版；否则退到族内能下到全文的那篇（常见情形是
    期刊版封闭、预印本开放）；全族都下不到时仍留权威版作代表，让下游合规层去拒绝
    ——不能返回空，否则"这一族下不了"和"没有这一族"就分不清了。
    """
    representative: dict[str, str] = {}
    for family in families:
        chosen = _representative_paper_id(family)
        for member in family.members:
            representative[member.paper_id] = chosen

    return [
        result
        for result in results
        if representative.get(result.paper.paper_id, result.paper.paper_id)
        == result.paper.paper_id
    ]


def _representative_paper_id(family: VersionGroup) -> str:
    """族内代表：权威版可下载 → 权威版；否则首个可下载成员；否则权威版。"""
    canonical = family.canonical
    canonical_id = canonical.paper_id if canonical else None

    if canonical is not None and canonical.oa_url:
        return canonical.paper_id
    for member in family.members:
        if member.oa_url:
            return member.paper_id
    return canonical_id if canonical_id else family.members[0].paper_id


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="M2 检索 -> M4 去重与身份对齐 -> M3 下载 -> M5 入库 -> M6 召回 串联演示"
    )
    parser.add_argument("question", help="研究问题（作为 M2 检索词）")
    parser.add_argument(
        "--db",
        type=Path,
        default=None,
        help="SQLite 路径；提供则落库，并启用跨轮次 paper_id / 版本族复用",
    )
    parser.add_argument("--save-dir", type=Path, default=Path("data/files"), help="PDF 保存目录")
    parser.add_argument("--mailto", default=DEFAULT_MAILTO, help="礼貌代理邮箱（M2 上游限流用）")
    parser.add_argument(
        "--ask",
        default=None,
        help="入库后立刻用这句话做一次召回（需要 --db；会先给本版建向量，CPU 上约 0.5s/块）",
    )
    parser.add_argument(
        "--mode",
        choices=("semantic", "hybrid"),
        default="semantic",
        help="召回模式：semantic=纯向量，hybrid=BGE-M3 + BM25 经 RRF 融合",
    )
    parser.add_argument("--k", type=int, default=5, help="召回条数")
    args = parser.parse_args(argv)

    # 身份索引要在下载前读（retrieval 结果一出来就得比对），所以连接开在流程最外层，
    # 由这里统一关——流程中途有多个提前 return，散着写容易漏。
    identity_store = None
    if args.db is not None:
        from paper_evidence_qa.storage.identity_store import IdentityStore

        identity_store = IdentityStore(args.db)
    try:
        return _run(args, identity_store)
    finally:
        if identity_store is not None:
            identity_store.close()


def _run(args: argparse.Namespace, identity_store) -> int:  # noqa: ANN001 — 可选依赖，避免顶层导入
    # ---- M2：跨源检索（仅开放获取） ----
    m2_http = HttpxHttpClient(timeout_seconds=20.0)
    registry = SourceRegistry.with_defaults(http=m2_http, mailto=args.mailto)
    request = PaperQARequest(
        request_id=random_id("req"),
        requested_at=datetime.now(timezone.utc),
        question=args.question,
        allow_online=True,  # 本演示要联网检索+下载；契约校验器要求两者成对出现
    )
    print(f"检索「{args.question}」…")
    outcome = SearchService(registry).search(request, open_access_only=True)
    print(f"共 {len(outcome.candidates)} 个候选（仅开放获取）")

    # ---- M4：跨源去重合并（同一论文多源各一条 -> 一条） ----
    merged = merge_candidates(outcome.candidates)
    absorbed = sum(result.absorbed for result in merged)
    merged_groups = sum(1 for result in merged if result.absorbed > 0)
    print(
        f"去重后 {len(merged)} 篇（吸收重复 {absorbed} 条，{merged_groups} 组发生合并）"
    )
    papers = [result.paper for result in merged]

    # ---- M4-4：跨轮次身份对齐（有库才有记忆，没库则全部按本轮 ID） ----
    known = identity_store.load_known() if identity_store is not None else []
    resolutions = resolve_identities(papers, known)
    paper_id_map = {key: value.paper_id for key, value in resolutions.items()}
    if identity_store is not None:
        reused = sum(1 for value in resolutions.values() if value.matched_by)
        print(f"身份比对（库中已知 {len(known)} 条）：{reused} 篇复用已有 paper_id")
        for value in resolutions.values():
            if value.conflicts:
                print(
                    f"  ! 冲突：{value.local_paper_id} 的 DOI 与 arXiv ID 分别命中 "
                    f"{value.paper_id} 与 {'、'.join(value.conflicts)}，取 DOI 那条",
                    file=sys.stderr,
                )

    # ---- M4-3：版本族（同一工作的预印本/会议版/期刊版只下一篇） ----
    families = find_version_groups(papers)
    resolved_group_ids = resolve_version_groups(families, known, paper_id_map)
    deduped = pick_one_per_family(merged, families)
    if families:
        print(
            f"版本族 {len(families)} 个（涉及 {sum(len(f.members) for f in families)} 篇）"
            f"，按族去重后剩 {len(deduped)} 篇"
        )
        for family in families:
            canonical = family.canonical
            label = canonical.title[:64] if canonical else "(无权威版)"
            print(f"  族 {family.group_id}：{len(family.members)} 篇 -> {label}")

    picked = pick_allowed([result.candidate for result in deduped])
    if not picked:
        print("没有合规可下载的候选，流程结束", file=sys.stderr)
        return 1
    print(f"其中 {len(picked)} 个通过合规预筛")

    # ---- M3：合规判断 + 下载落盘 + 记录 ----
    with httpx.Client(timeout=30.0, follow_redirects=True, headers={"User-Agent": USER_AGENT}) as dl_http:
        dl_service = DownloadService(http=dl_http, save_dir=args.save_dir)
        record = None
        chosen: SourceCandidate | None = None
        for index, candidate in enumerate(picked, start=1):
            url = candidate.paper.oa_url
            record = dl_service.download_candidate(candidate)
            if record.status is DownloadStatus.DOWNLOADED:
                chosen = candidate
                print(f"尝试 {index}: {url} -> downloaded ({record.file_size_bytes} bytes)")
                print(f"sha256={record.sha256}")
                final_id = paper_id_map.get(candidate.paper.paper_id, candidate.paper.paper_id)
                resolution = resolutions.get(candidate.paper.paper_id)
                # 不能靠"最终 ID 与本轮 ID 是否相同"判断是否复用：两轮输入一致时
                # 派生结果本来就相同，那样会把"复用了"误报成"本轮派生"。
                origin = (
                    f"复用库中，键={resolution.matched_by}"
                    if resolution is not None and resolution.matched_by
                    else "本轮派生"
                )
                print(f"paper_id={final_id}（{origin}）")
                break
            print(f"尝试 {index}: {url} -> {record.status.value}（{record.failure_reason}），换下一篇")
            record = None
    if record is None or chosen is None:
        print("所有合规候选都未下载成功，流程结束", file=sys.stderr)
        return 1
    local_file = Path(args.save_dir) / f"{record.sha256}.pdf"

    # ---- M5：解析切块入库（吃 M3 落盘的原始 PDF） ----
    print(f"解析 {local_file} …")
    ingest_service = IngestService(parser=PypdfParser())
    ingest_result = ingest_service.process(
        IngestRequest(
            files=[local_file],
            options=IngestOptions(chunk_size=1200, chunk_overlap=150),
            # 把 M4 定下的 paper_id 交给 M5：否则 M5 会按 PDF 哈希另算一个 ID，
            # 同一篇论文在"检索侧"和"入库侧"就成了两条记录。
            paper_ids={
                str(local_file): paper_id_map.get(
                    chosen.paper.paper_id, chosen.paper.paper_id
                )
            },
        )
    )
    kb = ingest_result.kb_version
    print(f"kb_version={kb.kb_version}  chunk_size={kb.chunk_size}  "
          f"分块总数={len(ingest_result.chunks)}")
    for paper in ingest_result.papers:
        print(f"paper_id={paper.paper_id}  页数={paper.page_count}  分块数={paper.chunk_count}")
    for failure in ingest_result.failures:
        print(f"入库失败 {failure.source_path}: {failure.code.value} {failure.message}", file=sys.stderr)

    if args.db is not None:
        from paper_evidence_qa.storage.kb_store import KBStore

        store = KBStore(args.db)
        try:
            store.save_ingest(ingest_result)
            print(f"[落库] 知识库 -> {args.db}")
        finally:
            store.close()

        if identity_store is not None:
            group_of: dict[str, str] = {}
            for family in families:
                final_group = resolved_group_ids[family.group_id]
                for member in family.members:
                    group_of[member.paper_id] = final_group
            identity_store.save_identities(
                papers, paper_id_map=paper_id_map, group_ids=group_of
            )
            identity_store.save_version_groups(
                families, resolved_ids=resolved_group_ids
            )
            print(f"[落库] 身份索引 -> {len(papers)} 条；版本族 -> {len(families)} 个")

    if args.ask is not None:
        if args.db is None:
            print("--ask 需要 --db：召回读的是落库后的知识库", file=sys.stderr)
            return 2
        return _show_retrieval(args, kb)

    return 0


def _show_retrieval(args: argparse.Namespace, kb) -> int:  # noqa: ANN001
    """给刚入库的这一版建向量并跑一次召回，打印带页码与分数的命中。

    走的是 ``index_chunks`` 的增量语义：库里已有向量的块不会再编码，
    所以同版本重跑这一步几乎不耗时。
    """
    from paper_evidence_qa.retrieval import BGEM3Embedder, Retriever, index_chunks
    from paper_evidence_qa.storage.identity_store import IdentityStore
    from paper_evidence_qa.storage.kb_store import KBStore
    from paper_evidence_qa.storage.vector_store import VectorStore

    store, vector_store = KBStore(args.db), VectorStore(args.db)
    identity = IdentityStore(args.db)
    try:
        _, chunks = store.load_kb(kb.kb_version)
        embedder = BGEM3Embedder()
        report = index_chunks(vector_store, embedder, chunks, kb_store=store)
        state = "全部已有向量，跳过编码" if report.is_noop else f"新编码 {report.embedded} 块"
        print(f"[向量] {kb.kb_version} 共 {report.total} 块，{state}（模型 {report.model_name}）")

        hits = Retriever(
            store,
            vector_store,
            kb.kb_version,
            embedder=embedder,
            metadata_store=identity,
        ).retrieve(args.ask, mode=args.mode, k=args.k)
    finally:
        identity.close()
        vector_store.close()
        store.close()

    if not hits:
        print(f"[召回] mode={args.mode} 没有命中", file=sys.stderr)
        return 1
    print(f"[召回] mode={args.mode} k={args.k} 查询「{args.ask}」")
    for hit in hits:
        routes = "+".join(hit.routes) or "-"
        body = " ".join(hit.text.split())[:70]
        print(f"  {hit.rank}. {hit.score:.4f}  {hit.citation_label}")
        print(f"      chunk {hit.chunk_index:>3}  [{routes}]  {body}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
