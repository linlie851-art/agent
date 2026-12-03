"""批量下载与结构化结果（主干 B-3 / B-4）。

B-3 的核心不是"循环下载"，而是**单篇失败不能带走整批**。原来的 ``demo`` 是
``for ... break``：下到第一篇就停，因为是演示"跑通一次"；批量场景相反，20 篇里
2 篇 404、1 篇返回 HTML 是常态，正确行为是记下这 3 篇的原因，把剩下 17 篇做完。

B-4 的核心是**失败要说清是哪一类**。只记"失败"三个字，事后既没法统计（
"是许可证问题还是链接失效"），也没法修（"该改合规策略还是该换源"）。
所以每篇结果都带一个 ``BlockerCode``，汇总时按码计数。

异常边界只有一处：``download_candidate`` 的调用。它是 IO 边界，可能抛
httpx 的连接错误、OSError（磁盘满/权限）以及第三方库的任何东西；在这一层
统一兜住，是因为**任何**单篇异常都不该终止批处理，而库里其他位置仍应保持
"异常向上抛"的严格性。
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
import time

from paper_evidence_qa.discover.naming import ensure_readable_link
from paper_evidence_qa.discover.view import BLOCKER_LABELS, BlockerCode, CandidateView
from paper_evidence_qa.download.service import DownloadService
from paper_evidence_qa.schemas.domain import DownloadStatus
from paper_evidence_qa.sources.base import SourceCandidate


class ItemStatus(str, Enum):
    """单篇的最终去向。与"为什么"分开：状态是有限的三种，原因是可扩展的词表。"""

    DOWNLOADED = "downloaded"
    SKIPPED = "skipped"
    """按策略不下载（没选、已在库、同族重复、合规拒绝）。"""
    FAILED = "failed"
    """尝试过但失败（网络、文件类型、入库解析）。"""


@dataclass
class BatchItem:
    index: int
    paper_id: str
    title: str
    status: ItemStatus
    reason: BlockerCode | None = None
    detail: str | None = None
    file_path: Path | None = None
    sha256: str | None = None
    size_bytes: int | None = None
    chunk_count: int | None = None
    ingest_error: str | None = None

    @property
    def reason_label(self) -> str:
        if self.reason is None:
            return ""
        return BLOCKER_LABELS.get(self.reason, self.reason.value)


@dataclass
class BatchReport:
    items: list[BatchItem] = field(default_factory=list)
    kb_version: str | None = None

    @property
    def downloaded(self) -> list[BatchItem]:
        return [item for item in self.items if item.status is ItemStatus.DOWNLOADED]

    @property
    def ingested(self) -> list[BatchItem]:
        return [item for item in self.downloaded if item.chunk_count is not None]

    def reason_counts(self) -> list[tuple[BlockerCode, int]]:
        """按原因计数，多的在前；同数保持词表顺序，输出稳定。"""
        counts = Counter(
            item.reason for item in self.items if item.reason is not None
        )
        order = {code: position for position, code in enumerate(BlockerCode)}
        return sorted(counts.items(), key=lambda item: (-item[1], order[item[0]]))


def run_batch(
    views: Sequence[CandidateView],
    selected: Sequence[int],
    *,
    candidates: Mapping[int, SourceCandidate],
    downloader: DownloadService,
    save_dir: Path,
    attempts: int = 2,
    sleeper: Callable[[float], None] = time.sleep,
) -> BatchReport:
    """按序号逐篇下载。顺序照 ``selected`` 走，结果按同一顺序返回。

    ``candidates`` 以 ``index`` 为键：视图是只读投影，不带 M3 需要的许可证与
    上游主键，所以调用方要把原始候选按编号一并传进来。用编号而不是 paper_id
    做键，是因为同一篇论文在同一批里只应出现一次，而编号能同时查出视图与候选。

    ``attempts`` 只对**异常**重试（超时、连接重置）。上游明确回 404 或返回 HTML
    属于确定性失败，重试只是浪费 30 秒——真机上一批 20 篇里总有一两个源的响应慢，
    一次超时就把论文丢掉，比多花 30 秒代价大。
    """
    report = BatchReport()
    for number in selected:
        view = _find(views, number)
        if view.blocker is not None:
            # 人在列表上已经看到原因了，这里照抄，不重新判断
            report.items.append(
                BatchItem(
                    index=view.index,
                    paper_id=view.paper_id,
                    title=view.title,
                    status=ItemStatus.SKIPPED,
                    reason=view.blocker,
                    detail=view.blocker_detail,
                )
            )
            continue

        candidate = candidates.get(number)
        if candidate is None:
            # 视图标了可下却找不到候选，属于调用方 bug：宁可显式失败也不静默跳过
            report.items.append(
                BatchItem(
                    index=view.index,
                    paper_id=view.paper_id,
                    title=view.title,
                    status=ItemStatus.FAILED,
                    reason=BlockerCode.DOWNLOAD_FAILED,
                    detail="内部错误：视图与候选不匹配",
                )
            )
            continue

        report.items.append(
            _download_one(view, candidate, downloader, save_dir, attempts, sleeper)
        )
    return report


def _download_one(
    view: CandidateView,
    candidate: SourceCandidate,
    downloader: DownloadService,
    save_dir: Path,
    attempts: int,
    sleeper: Callable[[float], None],
) -> BatchItem:
    item = BatchItem(
        index=view.index,
        paper_id=view.paper_id,
        title=view.title,
        status=ItemStatus.FAILED,
    )
    record = None
    error: Exception | None = None
    for attempt in range(1, max(attempts, 1) + 1):
        try:
            record = downloader.download_candidate(candidate)
            break
        except Exception as exc:  # noqa: BLE001 — IO 边界，单篇异常不得终止整批
            error = exc
            if attempt < attempts:
                sleeper(float(attempt))  # 退避 1s、2s…：上游限流时立刻重试只会再被拒

    if record is None:
        item.reason = BlockerCode.DOWNLOAD_FAILED
        item.detail = f"{type(error).__name__}: {error}" if error is not None else "未执行下载"
        return item

    if record.status is DownloadStatus.DOWNLOADED:
        item.status = ItemStatus.DOWNLOADED
        item.sha256 = record.sha256
        item.size_bytes = record.file_size_bytes
        item.file_path = save_dir / f"{record.sha256}.pdf"
        # 顺手建一个可读名字的硬链接（不占额外空间），否则用户在 data/files 里
        # 只看到 32 位十六进制，认不出哪篇是哪篇。失败不影响下载本身。
        ensure_readable_link(save_dir, record.sha256, view.title)
        return item

    if record.status is DownloadStatus.REJECTED_FILE_TYPE:
        item.reason = BlockerCode.REJECTED_FILE_TYPE
    else:
        item.reason = BlockerCode.DOWNLOAD_FAILED
    item.detail = record.failure_reason
    return item


def registered_files_in(
    save_dir: Path, known: Mapping[str, str]
) -> list[tuple[Path, str]]:
    """``save_dir`` 里**已经登记过**的 PDF：``(路径, paper_id)``。

    为什么不能只看"本批下了什么"：一份 PDF 可能在上一轮就下好了，这一轮换了查询
    又选中它（内容寻址同名，不会重复占用磁盘）。若只把本批当输入，这些早就存在的
    文件就被漏出新建的版本——库里的论文数看着涨，检索范围反而缩了。

    ``known`` 是 ``sha256 -> paper_id``；文件名就是 sha256，所以拿 ``stem`` 查。
    查不到的不返回：目录里可能有手工丢进来的、或上一次试验遗留的文件，误收进来
    会让语料混进与研究问题无关的论文。
    """
    found: list[tuple[Path, str]] = []
    for path in sorted(Path(save_dir).glob("*.pdf")):
        paper_id = known.get(path.stem)
        if paper_id:
            found.append((path, paper_id))
    return found


def accumulate_files(
    existing: Sequence[tuple[str, str]],
    new: Sequence[tuple[Path, str]],
) -> tuple[list[Path], dict[str, str], list[Path]]:
    """把"库里已有的论文"和"本批新下载的论文"合成一次入库请求。

    为什么必须累积，而不是只入本批：M5 的 ``kb_version`` 是**文件哈希集合**的
    确定性派生值，一批文件 = 一个版本。只入本批就会产生一个"只含 5 篇"的新版本，
    而 ``ask``/``agent`` 默认取最新版——下完 5 篇，之前 40 篇立刻从检索范围里消失，
    库里数据还在，但查不到了。这种"静默缩水"最难发现，所以必须在入口处就避免。

    代价是每批都要把已有 PDF 重新解析一遍。20 篇量级几十秒，换来的是版本语义
    干净：**一个版本 = 一次完整快照**，chunk size 一改自然就是另一个版本，
    正好满足对照实验"每档一个版本"的要求。

    ``existing`` 是 ``(source_path, paper_id)``，来自 ``papers`` 表。必须带上
    ``paper_id``：已有论文当初可能用的是 M4 派生的 ID，如果重解析时丢掉这个映射，
    M5 会按 PDF 哈希另算一个 ID，同一篇论文在库里就变成两条。

    返回 ``(全部文件, 路径→paper_id, 找不到的旧文件)``。旧文件缺失不中断入库——
    文件被手工删掉是用户环境问题，不该让这一批白跑；但要单独返回，由调用方警告。
    """
    files: list[Path] = []
    paper_ids: dict[str, str] = {}
    seen: set[str] = set()

    for raw_path, paper_id in existing:
        if not raw_path:
            continue
        path = Path(raw_path)
        key = str(path.resolve()) if path.exists() else str(path)
        if key in seen:
            continue
        seen.add(key)
        files.append(path)
        paper_ids[str(path)] = paper_id

    for path, paper_id in new:
        key = str(path.resolve())
        if key in seen:
            continue
        seen.add(key)
        files.append(path)
        paper_ids[str(path)] = paper_id

    missing = [Path(raw) for raw, _ in existing if raw and not Path(raw).is_file()]
    return files, paper_ids, missing


def attach_ingest(report: BatchReport, ingest_result) -> None:  # noqa: ANN001 — IngestResult，避免环导入
    """把入库结果按路径回填到对应条目。

    只改 ``chunk_count`` / ``ingest_error``，不动 ``status``：下载成功但解析失败，
    这一篇的"下载"确实成功了，把状态改成 failed 会让"下载成功率"这个指标失真。
    入库失败单独记，汇总时分开报。
    """
    by_path = {str(Path(item.source_path).resolve()): item for item in ingest_result.papers}
    failures = {str(Path(item.source_path).resolve()): item for item in ingest_result.failures}

    for item in report.downloaded:
        if item.file_path is None:
            continue
        key = str(item.file_path.resolve())
        landed = by_path.get(key)
        if landed is not None:
            item.chunk_count = landed.chunk_count
            continue
        failure = failures.get(key)
        item.ingest_error = (
            f"{failure.code.value}: {failure.message}" if failure is not None else "未出现在入库结果里"
        )

    report.kb_version = ingest_result.kb_version.kb_version


def _find(views: Sequence[CandidateView], number: int) -> CandidateView:
    for view in views:
        if view.index == number:
            return view
    raise KeyError(f"没有编号为 {number} 的候选")


def summarize(report: BatchReport) -> str:
    """一行汇总：下了几篇、入了几篇、其余按原因分解。"""
    parts = [
        f"下载成功 {len(report.downloaded)} 篇",
        f"入库成功 {len(report.ingested)} 篇",
    ]
    skipped_or_failed = [item for item in report.items if item.status is not ItemStatus.DOWNLOADED]
    if skipped_or_failed:
        breakdown = "、".join(
            f"{BLOCKER_LABELS.get(code, code.value)} {count} 篇"
            for code, count in report.reason_counts()
        )
        parts.append(f"未下载 {len(skipped_or_failed)} 篇（{breakdown}）")
    parse_failed = [item for item in report.downloaded if item.ingest_error]
    if parse_failed:
        parts.append(f"解析失败 {len(parse_failed)} 篇")
    return "；".join(parts)


__all__ = [
    "BatchItem",
    "BatchReport",
    "ItemStatus",
    "accumulate_files",
    "attach_ingest",
    "registered_files_in",
    "run_batch",
    "summarize",
]
