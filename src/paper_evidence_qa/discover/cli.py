"""论文发现命令行（主干 B）：检索 → 列候选 → 人选 → 批量下载 → 入库。

和 ``demo`` 的分工：

- ``demo``：跑通一次全链路，取前 3 篇能下的，用来验收"流程是通的"。
- ``discover``：**把候选全摆出来让人挑**，然后按挑选结果批量下载。
  做 chunk size 对照实验时，需要 20 篇主题一致、版本不重复的论文，
  "哪 20 篇"必须由人定；程序只负责执行和记账。

典型用法：

    # 只看：列 20 条候选，附"为什么不能下"
    python -m paper_evidence_qa.discover "RAG chunk size" --limit 20

    # 挑第 1、3-5 篇下载并入到现有库
    python -m paper_evidence_qa.discover "RAG chunk size" --limit 20 \\
        --db data/kb.sqlite3 --pick 1,3-5 --download --ingest

    # 按标题选（序号两次运行之间会漂移，要复现就靠标题）
    python -m paper_evidence_qa.discover "chunking strategies" --limit 40 \\
        --db data/kb.sqlite3 --title "chunk size" --title "granularity" --download

    # 不指定 --pick：下载所有可下的（最多 --max-download 篇），适合先灌一批
    python -m paper_evidence_qa.discover "retrieval augmented generation" \\
        --db data/kb.sqlite3 --download --ingest --max-download 20

    # 换 chunk size 重建一版（不联网、不重下）
    python -m paper_evidence_qa.discover x --db data/kb.sqlite3 \\
        --ingest-only --chunk-size 600 --chunk-overlap 80

退出码：``0`` 至少一篇完成 / ``1`` 没有候选或全部未成 / ``2`` 配置或参数错误。
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path

from paper_evidence_qa.discover.batch import (
    accumulate_files,
    attach_ingest,
    run_batch,
    summarize,
)
from paper_evidence_qa.discover.select import SelectionError, parse_selection
from paper_evidence_qa.discover.view import (
    BLOCKER_LABELS,
    CandidateView,
    build_views,
    render_table,
    summarize_blockers,
)
from paper_evidence_qa.env import DEFAULT_DOTENV, load_dotenv

DEFAULT_DB = Path("data/kb.sqlite3")
DEFAULT_SAVE_DIR = Path("data/files")
USER_AGENT = "paper-evidence-qa/0.6 (research; contact: local)"
DEFAULT_MAILTO = "paper-evidence-qa@example.org"

EXIT_OK = 0
EXIT_NOTHING = 1
EXIT_CONFIG = 2


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)

    # 参数组合错误在联网之前就拦掉：跑一次检索要几十秒，不该等到最后才发现参数没用
    if args.pick is not None and not args.download:
        print("[错误] --pick 需要配合 --download：只选不下什么也不会发生", file=sys.stderr)
        return EXIT_CONFIG
    if args.title is not None and not args.download:
        print("[错误] --title 需要配合 --download：只列候选不必筛选", file=sys.stderr)
        return EXIT_CONFIG
    if args.title is not None and args.pick is not None:
        print(
            "[错误] --title 与 --pick 只能给一个：两套选择器同时生效时，"
            "说不清是交集还是并集",
            file=sys.stderr,
        )
        return EXIT_CONFIG
    if args.ingest and not args.download:
        print("[错误] --ingest 需要配合 --download", file=sys.stderr)
        return EXIT_CONFIG
    if args.ingest and args.db is None:
        print("[错误] --ingest 需要 --db：不入库的解析结果只存在内存里", file=sys.stderr)
        return EXIT_CONFIG
    if args.ingest_only:
        if args.db is None:
            print("[错误] --ingest-only 需要 --db", file=sys.stderr)
            return EXIT_CONFIG
        if args.download or args.pick is not None or args.title is not None:
            print(
                "[错误] --ingest-only 不与 --download/--pick/--title 同用："
                "它不联网，选论文没有意义",
                file=sys.stderr,
            )
            return EXIT_CONFIG

    load_dotenv(args.env_file)

    if args.ingest_only:
        return _run_ingest_only(args)

    if args.pick is not None:
        try:
            parse_selection(args.pick)  # 先校验语法，越界等拿到候选数再查
        except SelectionError as exc:
            print(f"[错误] {exc}", file=sys.stderr)
            return EXIT_CONFIG

    if args.title is not None:
        try:
            _compile_titles(args.title)  # 正则写错要联网前报，不是跑完 70 条候选才崩
        except re.error as exc:
            print(f"[错误] --title 正则不合法：{exc}", file=sys.stderr)
            return EXIT_CONFIG

    return _run(args)


def _run_ingest_only(args: argparse.Namespace) -> int:
    """不联网，只用已登记的 PDF 重建一版知识库。

    存在的理由是对照实验：换 ``--chunk-size`` 要重新分块，但论文一篇都不用重下。
    走这条路径时查询词完全不参与（它仍占位置，是因为 argparse 的位置参数是必填的）。
    """
    from paper_evidence_qa.discover.batch import BatchReport
    from paper_evidence_qa.storage.identity_store import IdentityStore

    identity = IdentityStore(args.db)
    try:
        if not identity.load_files():
            print(
                "库里没有登记过任何 PDF：先跑一次 --download，"
                "下载时会把「文件 ↔ 论文」的对应关系记下来",
                file=sys.stderr,
            )
            return EXIT_NOTHING
        version = _ingest(args, BatchReport(), identity)
    finally:
        identity.close()

    return EXIT_OK if version else EXIT_NOTHING


def _run(args: argparse.Namespace) -> int:
    from paper_evidence_qa.dedup import (
        find_version_groups,
        merge_candidates,
        resolve_identities,
        resolve_version_groups,
    )
    from paper_evidence_qa.schemas.task import PaperQARequest
    from paper_evidence_qa.sources.http import HttpxHttpClient
    from paper_evidence_qa.sources.registry import SearchService, SourceRegistry
    from paper_evidence_qa.ids import random_id

    identity = kb = None
    if args.db is not None:
        from paper_evidence_qa.storage.identity_store import IdentityStore
        from paper_evidence_qa.storage.kb_store import KBStore

        identity, kb = IdentityStore(args.db), KBStore(args.db)

    try:
        library_ids = {
            row["paper_id"] for row in kb.list_papers()
        } if kb is not None else set()

        # ---- M2：跨源检索 ----
        http = HttpxHttpClient(timeout_seconds=20.0)
        registry = SourceRegistry.with_defaults(http=http, mailto=args.mailto)
        request = PaperQARequest(
            request_id=random_id("req"),
            requested_at=datetime.now(timezone.utc),
            question=args.query,
            allow_online=True,
        )
        print(f"检索「{args.query}」…", file=sys.stderr)
        outcome = SearchService(registry).search(request, open_access_only=args.oa_only)
        if not outcome.candidates:
            print("没有检索到候选：换个查询词，或检查网络与上游可用性", file=sys.stderr)
            for warning in outcome.warnings:
                print(f"  ! {warning.message}", file=sys.stderr)
            return EXIT_NOTHING

        # ---- M4：去重 / 身份对齐 / 版本族 ----
        merged = merge_candidates(outcome.candidates)
        papers = [result.paper for result in merged]
        known = identity.load_known() if identity is not None else []
        resolutions = resolve_identities(papers, known)
        paper_ids = {key: value.paper_id for key, value in resolutions.items()}
        families = find_version_groups(papers)
        resolved_groups = resolve_version_groups(families, known, paper_ids)
        reused = sum(1 for value in resolutions.values() if value.matched_by)

        merged = _sorted(merged, args.sort)
        truncated = merged[: args.limit] if args.limit else merged
        views = build_views(
            truncated,
            paper_ids=paper_ids,
            library_ids=library_ids,
            families=families,
        )

        downloadable = sum(1 for view in views if view.can_download)
        print(
            f"候选 {len(outcome.candidates)} 条 → 去重 {len(merged)} 篇"
            f"（身份复用 {reused} 篇）"
            f" → 版本族 {len(families)} 个"
            f" → 展示 {len(views)} 篇，其中可下载 {downloadable} 篇"
            f" · 已在库 {sum(1 for view in views if view.in_library)} 篇",
            file=sys.stderr,
        )
        for family in families:
            if len(family.members) > 1:
                print(
                    f"  族 {family.group_id}：{len(family.members)} 篇"
                    f"（代表 {family.canonical.title[:48] if family.canonical else '无'}）",
                    file=sys.stderr,
                )

        if not args.json:
            print()
            print(render_table(views))
            print()
            print(_blocker_summary(views))

        if not args.download:
            # 只列表时**不写库**：看一圈就改掉身份表，会让"这次没下"变成"库里有"的假象
            if args.json:
                print(json.dumps(_views_json(views), ensure_ascii=False, indent=2))
            return EXIT_OK

        selected = _resolve_selection(args, views)
        if selected is None:
            return EXIT_CONFIG
        if not selected:
            if args.title:
                print(
                    f"没有标题匹配且可下载的候选（筛选 {len(args.title)} 条正则）；"
                    "先不加 --title 看一眼候选标题，或放宽 --limit",
                    file=sys.stderr,
                )
            else:
                print("没有可下载的候选（全部被合规或去重拦下）", file=sys.stderr)
            return EXIT_NOTHING

        report = _download(args, views, truncated, selected)
        _record_files(identity, report)
        _save_identities(
            identity,
            truncated,
            paper_ids,
            families,
            resolved_groups,
            report,
            library_ids,
        )
        if args.ingest:
            _ingest(args, report, identity)

        if args.json:
            print(json.dumps(_report_json(views, report), ensure_ascii=False, indent=2))
        else:
            print()
            print(summarize(report))
            if report.kb_version:
                print(f"知识库版本 {report.kb_version}；接着跑 ask 会自动给新块建向量")

        return EXIT_OK if report.downloaded else EXIT_NOTHING
    finally:
        if identity is not None:
            identity.close()
        if kb is not None:
            kb.close()


def _save_identities(
    identity,  # noqa: ANN001 — IdentityStore | None
    results,  # noqa: ANN001 — list[MergeResult]
    paper_ids: dict[str, str],
    families,  # noqa: ANN001 — list[VersionGroup]
    resolved_groups: dict[str, str],
    report,  # noqa: ANN001 — BatchReport
    library_ids: set[str] | None = None,
) -> None:
    """只给**真的下了**的论文写身份记录。

    早先的做法是把这一轮的 59 篇全写进身份表（``demo`` 就是这么干的），结果是
    看一眼列表就有 59 条"已知身份"，下次检索报告"复用库中 58 篇"——可库里明明
    只有 5 篇。身份表因此失去"库里有谁"的含义，人也没法凭它判断要不要下载。

    现在只写已下载的：身份表 ≡ 库里真正有的论文（外加足够定位它们的强键）。
    没下的论文下次仍会派生出一模一样的 ``paper_id``（``derive_paper_id`` 是
    确定性函数），所以放弃写入不损失 ID 稳定性。

    已在库的论文顺带补作者与年份：``save_identities`` 只作用于本次下载的论文，
    而老记录可能是早期版本写进去的（只有标题）。这类修复**只 UPDATE 已有行**
    （``save_metadata`` 用 COALESCE，不会覆盖非空值），不会凭空造出身份记录。
    """
    if identity is None:
        return
    library = library_ids or set()
    downloaded = {item.paper_id for item in report.downloaded}

    def final_of(result) -> str:  # noqa: ANN001
        return paper_ids.get(result.paper.paper_id, result.paper.paper_id)

    kept_papers = [result.paper for result in results if final_of(result) in downloaded]
    refresh = [
        result.paper
        for result in results
        if final_of(result) in library and final_of(result) not in downloaded
    ]

    for paper in refresh:
        identity.save_metadata(
            paper_ids.get(paper.paper_id, paper.paper_id),
            authors=paper.authors,
            year=paper.year,
        )

    if not downloaded:
        return

    group_of: dict[str, str] = {}
    kept_families = []
    for family in families:
        final_ids = {
            paper_ids.get(member.paper_id, member.paper_id) for member in family.members
        }
        if not (final_ids & downloaded):
            continue
        kept_families.append(family)
        for member in family.members:
            group_of[paper_ids.get(member.paper_id, member.paper_id)] = resolved_groups[
                family.group_id
            ]

    identity.save_identities(kept_papers, paper_id_map=paper_ids, group_ids=group_of)
    if kept_families:
        identity.save_version_groups(kept_families, resolved_ids=resolved_groups)


def _compile_titles(patterns: Sequence[str]) -> list[re.Pattern[str]]:
    """把 ``--title`` 编译成不区分大小写的正则。

    用正则而不是精确匹配：标题里的连字符有 ``-``/``‐``（U+2010）两种、冒号有全角半角，
    精确匹配会因为一个不可见字符不同就选不中。子串匹配又太糙，``chunk`` 会误中
    ``Chunk-Caches`` 这类缓存论文。
    """
    return [re.compile(pattern, re.IGNORECASE) for pattern in patterns]


def _resolve_selection(
    args: argparse.Namespace, views: Sequence[CandidateView]
) -> list[int] | None:
    """返回要下载的序号；``None`` 表示参数错误（调用方按退出码 2 处理）。

    不用抛异常：越界是**用户输入问题**，不是程序错误，堆栈对它没有帮助。
    """
    if args.pick is not None:
        try:
            return list(parse_selection(args.pick, count=len(views)))
        except SelectionError as exc:
            # 语法在联网前查过了，能走到这里只剩越界
            print(f"[错误] {exc}", file=sys.stderr)
            return None

    patterns = _compile_titles(args.title) if getattr(args, "title", None) else []
    if patterns:
        # 标题命中也得能下载：否则报告里全是"选了却没下"，看不出是筛选错了还是撞上合规墙
        return [
            view.index
            for view in views
            if view.can_download
            and any(pattern.search(view.title) for pattern in patterns)
        ][: args.max_download]

    return [view.index for view in views if view.can_download][: args.max_download]


def _download(
    args: argparse.Namespace,
    views: Sequence[CandidateView],
    results,  # noqa: ANN001 — list[MergeResult]，避免顶层导入
    selected: Sequence[int],
) -> object:
    import httpx

    from paper_evidence_qa.download.service import DownloadService

    candidates = {view.index: results[view.index - 1].candidate for view in views}
    save_dir = Path(args.save_dir)
    print(f"\n[下载] 选中 {len(selected)} 篇：{','.join(str(n) for n in selected)}")
    with httpx.Client(
        timeout=args.timeout, follow_redirects=True, headers={"User-Agent": USER_AGENT}
    ) as http:
        downloader = DownloadService(http=http, save_dir=save_dir)
        report = run_batch(
            views,
            selected,
            candidates=candidates,
            downloader=downloader,
            save_dir=save_dir,
            attempts=args.attempts,
        )

    for item in report.items:
        if item.status.value == "downloaded":
            size = f"{item.size_bytes / 1024:.0f} KB" if item.size_bytes else "大小未知"
            print(f"  {item.index:>3}. 成功  {size}  {item.title[:56]}")
        else:
            label = item.reason_label or item.status.value
            detail = f"（{item.detail}）" if item.detail else ""
            print(f"  {item.index:>3}. {item.status.value:<9} {label}{detail}  {item.title[:44]}")
    return report


def _record_files(identity, report) -> None:  # noqa: ANN001 — IdentityStore | None, BatchReport
    """把"这份 PDF 是哪篇论文"写进库。

    入库时若不提供这个映射，M5 会按文件哈希另算 ``paper_id``，而 ``paper_id`` 由
    DOI/arXiv/标题派生——同一篇论文于是有两个身份：身份表一个、``papers`` 表一个。
    "这篇在不在库里"随即答错，去重也跟着失效。
    """
    if identity is None:
        return
    for item in report.downloaded:
        if item.file_path is None or not item.sha256:
            continue
        identity.save_file(item.paper_id, sha256=item.sha256, local_path=item.file_path)


def _ingest(args: argparse.Namespace, report, identity=None) -> str | None:  # noqa: ANN001 — BatchReport
    """解析入库并返回新版本号；没有可入的文件时返回 ``None``。"""
    from paper_evidence_qa.discover.batch import registered_files_in
    from paper_evidence_qa.ingest.models import IngestOptions, IngestRequest
    from paper_evidence_qa.ingest.pypdf_parser import PypdfParser
    from paper_evidence_qa.ingest.service import IngestService
    from paper_evidence_qa.storage.kb_store import KBStore

    downloaded = [item for item in report.downloaded if item.file_path is not None]
    # 之前几轮下好、这一轮没动的 PDF 也要进本版：否则"库里 18 篇"变成"最新版只有这一批"
    earlier = registered_files_in(
        Path(args.save_dir), identity.load_files() if identity is not None else {}
    )
    if not downloaded and not earlier:
        return None

    store = KBStore(args.db)
    try:
        existing = [
            (row.get("latest_source_path") or "", row["paper_id"])
            for row in store.list_papers()
        ]
        files, paper_ids, missing = accumulate_files(
            existing,
            [(item.file_path, item.paper_id) for item in downloaded] + earlier,
        )
        if missing:
            print(
                f"[警告] 库中 {len(missing)} 篇的 PDF 已不在原路径，本版将不包含它们：",
                file=sys.stderr,
            )
            for path in missing[:5]:
                print(f"  - {path}", file=sys.stderr)
        reused = len(files) - len(downloaded)
        print(
            f"\n[入库] 累积建版：库内已有 {reused} 篇 + 本批下载 {len(downloaded)} 篇"
            f" = {len(files)} 个文件",
            file=sys.stderr,
        )
        print("       每批都重解析全量，是为了让一个版本对应一份完整快照", file=sys.stderr)

        result = IngestService(parser=PypdfParser()).process(
            IngestRequest(
                files=files,
                options=IngestOptions(
                    chunk_size=args.chunk_size, chunk_overlap=args.chunk_overlap
                ),
                paper_ids=paper_ids,
            )
        )
        attach_ingest(report, result)

        for item in downloaded:
            if item.chunk_count is not None:
                print(f"  {item.index:>3}. {item.chunk_count} 块  {item.title[:56]}")
            elif item.ingest_error:
                print(
                    f"  {item.index:>3}. 解析失败  {item.ingest_error}  {item.title[:40]}",
                    file=sys.stderr,
                )

        if result.papers:
            store.save_ingest(result)
            print(
                f"[落库] {args.db} ← {result.kb_version.kb_version}"
                f"（{len(result.papers)} 篇 / {len(result.chunks)} 块）"
            )
            return result.kb_version.kb_version
        return None
    finally:
        store.close()


def _sorted(results: list, mode: str) -> list:  # noqa: ANN001
    """显示排序。默认按引用数降序——这是**展示顺序**，不是相关度结论。

    四个源的内部排序各不相同（arXiv 按提交时间、Crossref 按相关度），拼在一起
    没有可比性；引用数至少是个跨源可比的量。人挑的时候看编号，不看到底"多相关"。
    ``--sort none`` 保留各源原始顺序，用于复核上游是否正常。
    """
    if mode == "none":
        return list(results)
    if mode == "recent":
        return sorted(results, key=lambda r: (r.paper.year or 0), reverse=True)
    return sorted(
        results,
        key=lambda r: (r.paper.citation_count is not None, r.paper.citation_count or 0, r.paper.year or 0),
        reverse=True,
    )


def _blocker_summary(views: Sequence[CandidateView]) -> str:
    counts = summarize_blockers(views)
    if not counts:
        return "[原因汇总] 全部可下载"
    body = "；".join(
        f"{BLOCKER_LABELS.get(code, code.value)} {count}" for code, count in counts
    )
    return f"[原因汇总] {body}"


def _views_json(views: Sequence[CandidateView]) -> dict:
    return {
        "views": [
            {
                "index": view.index,
                "paper_id": view.paper_id,
                "title": view.title,
                "year": view.year,
                "venue": view.venue,
                "first_author": view.first_author,
                "author_count": view.author_count,
                "citation_count": view.citation_count,
                "oa_status": view.oa_status,
                "license": view.license,
                "pdf_url": view.pdf_url,
                "can_download": view.can_download,
                "blocker": view.blocker.value if view.blocker else None,
                "blocker_detail": view.blocker_detail,
                "family_id": view.family_id,
                "family_size": view.family_size,
                "in_library": view.in_library,
            }
            for view in views
        ]
    }


def _report_json(views: Sequence[CandidateView], report) -> dict:  # noqa: ANN001
    payload = _views_json(views)
    payload["items"] = [
        {
            "index": item.index,
            "paper_id": item.paper_id,
            "title": item.title,
            "status": item.status.value,
            "reason": item.reason.value if item.reason else None,
            "detail": item.detail,
            "sha256": item.sha256,
            "size_bytes": item.size_bytes,
            "chunk_count": item.chunk_count,
            "ingest_error": item.ingest_error,
        }
        for item in report.items
    ]
    payload["kb_version"] = report.kb_version
    payload["summary"] = {
        "downloaded": len(report.downloaded),
        "ingested": len(report.ingested),
        "reasons": {code.value: count for code, count in report.reason_counts()},
    }
    return payload


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m paper_evidence_qa.discover",
        description="检索候选 → 列表（含不可下载原因）→ 人选 → 批量下载 → 入库",
    )
    parser.add_argument("query", help="检索词（研究问题）")
    parser.add_argument("--limit", type=int, default=20, help="最多展示几条候选")
    parser.add_argument(
        "--sort", choices=("cited", "recent", "none"), default="cited",
        help="展示排序：cited=引用数降序（默认，仅影响展示）；recent=年份降序；none=上游原序",
    )
    parser.add_argument(
        "--oa-only", action="store_true",
        help="只向上游要开放获取结果（会隐藏'非 OA'这一类原因，默认关）",
    )
    parser.add_argument(
        "--pick", default=None,
        help="要下载的序号，如 1,3-5（需配合 --download；序号只对本次运行有效）",
    )
    parser.add_argument(
        "--title", action="append", metavar="PATTERN", default=None,
        help="按标题正则选（不区分大小写，可重复给多个）。序号两次运行之间会漂移，"
             "要复现\"上次选的那几篇\"请用标题",
    )
    parser.add_argument("--download", action="store_true", help="执行下载")
    parser.add_argument(
        "--max-download", type=int, default=20,
        help="未指定 --pick 时最多下几篇（默认 20）",
    )
    parser.add_argument(
        "--attempts", type=int, default=2,
        help="单篇下载遇到超时/连接错误时最多试几次（默认 2；404 这类不会重试）",
    )
    parser.add_argument(
        "--timeout", type=float, default=60.0,
        help="单次下载的读写超时秒数（默认 60；arXiv 忙时 30 秒会误判为失败）",
    )
    parser.add_argument("--ingest", action="store_true", help="下载后解析入库（需 --db）")
    parser.add_argument(
        "--ingest-only", action="store_true",
        help="不联网，直接用已登记的 PDF 重建一版（换了 --chunk-size 时用这个）",
    )
    parser.add_argument("--db", type=Path, default=None, help="知识库路径；提供则复用身份并落库")
    parser.add_argument("--save-dir", type=Path, default=DEFAULT_SAVE_DIR, help="PDF 保存目录")
    parser.add_argument("--chunk-size", type=int, default=1200, help="入库分块大小")
    parser.add_argument("--chunk-overlap", type=int, default=150, help="入库分块重叠")
    parser.add_argument("--mailto", default=DEFAULT_MAILTO, help="礼貌代理邮箱（上游限流用）")
    parser.add_argument("--json", action="store_true", help="输出 JSON（不打印表格）")
    parser.add_argument("--env-file", default=DEFAULT_DOTENV, help="从这里读环境变量")
    return parser


if __name__ == "__main__":
    raise SystemExit(main())
