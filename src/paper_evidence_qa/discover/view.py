"""候选视图（主干 B-1）：把检索结果变成"人能做决定"的一张表。

为什么要有这一层：M4 实弹 40 篇候选只有 3 篇真正下得下来（7.5%）。原来的
``demo.pick_allowed`` 是**先筛掉**再打印，于是"40 篇里 37 篇为什么不行"这个
信息在进入下载循环前就丢了，人只能看到"其中 3 个通过合规预筛"，既没法判断
该换检索词还是该改策略，也没法解释给评委听。

现在改成：先把**所有**候选都摆出来，每条带一个 ``blocker``（不下载的原因），
再由人决定下哪几篇。视图是只读投影，不参与任何判定——判定仍然只有
``compliance.decide`` 一个来源，避免"列表说能下、下载时又拒绝"。

字段取值原则：宁缺勿错。取不到就留 ``None``，不用 0 或空串冒充"没有引用"。
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import Enum

from paper_evidence_qa.dedup import MergeResult, VersionGroup, representative_map
from paper_evidence_qa.download.compliance import decide
from paper_evidence_qa.schemas.domain import PaperRecord


class BlockerCode(str, Enum):
    """不下载的原因码（B-4）。

    一份词表同时服务三处：列表上的"为什么不能下"、批量下载结果里的跳过原因、
    以及最后的按原因汇总。共用一套值是为了让 ``--json`` 输出能被 M10/M11 直接消费，
    而不是让每个环节各自发明一套字符串。

    前四个是**合规**原因（与 ``compliance.ComplianceCode`` 同值，由 ``decide`` 给出）；
    中间两个是**策略**原因（在库/同族已有代表，不需要再下一篇）；
    后三个是**运行时**原因（人没选、下载失败、入库失败）。
    """

    # --- 合规 ---
    MISSING_OA_URL = "missing_oa_url"
    BLOCKED_HOST = "blocked_host"
    OA_NOT_CONFIRMED = "oa_not_confirmed"
    LICENSE_NOT_ALLOWED = "license_not_allowed"
    # --- 策略 ---
    ALREADY_IN_LIBRARY = "already_in_library"
    FAMILY_DUPLICATE = "family_duplicate"
    # --- 运行时 ---
    NOT_SELECTED = "not_selected"
    DOWNLOAD_FAILED = "download_failed"
    REJECTED_FILE_TYPE = "rejected_file_type"
    INGEST_FAILED = "ingest_failed"
    LINK_UNREACHABLE = "link_unreachable"
    """合规通过、但展示前探测到链接已打不开（404/403/非 PDF，见 download/probe.py）。
    只在不启用链接预检的场合不会出现；它不是合规判定，不参与 decide()。"""


#: 给人看的中文说明。``--json`` 只输出码，终端表格输出码 + 这句话。
BLOCKER_LABELS: dict[BlockerCode, str] = {
    BlockerCode.MISSING_OA_URL: "没有开放获取链接",
    BlockerCode.BLOCKED_HOST: "链接指向绕过付费墙的站点",
    BlockerCode.OA_NOT_CONFIRMED: "开放状态未确认",
    BlockerCode.LICENSE_NOT_ALLOWED: "许可证不在允许清单",
    BlockerCode.ALREADY_IN_LIBRARY: "已在库中",
    BlockerCode.FAMILY_DUPLICATE: "同族已有代表",
    BlockerCode.NOT_SELECTED: "未选中",
    BlockerCode.DOWNLOAD_FAILED: "下载失败",
    BlockerCode.REJECTED_FILE_TYPE: "不是 PDF",
    BlockerCode.INGEST_FAILED: "解析入库失败",
    BlockerCode.LINK_UNREACHABLE: "链接打不开",
}


@dataclass(frozen=True)
class CandidateView:
    """一条候选的可展示形态。

    ``index`` 是 1 起的人选编号，``--pick`` 用的就是它。编号一旦排定就不再变，
    因此下载阶段回填结果时也按编号对齐，不按列表位置——中途过滤会让位置漂移。
    """

    index: int
    paper_id: str
    """身份对齐后的最终 ID（与 M4 落库口径一致，不是本轮临时 ID）。"""
    title: str
    year: int | None = None
    venue: str | None = None
    first_author: str | None = None
    author_count: int = 0
    citation_count: int | None = None
    oa_status: str = "unknown"
    license: str | None = None
    pdf_url: str | None = None
    blocker: BlockerCode | None = None
    blocker_detail: str | None = None
    """``blocker`` 的具体依据（合规理由原文 / 家族代表是谁）。"""
    family_id: str | None = None
    family_size: int = 1
    in_library: bool = False
    abstract: str | None = None

    @property
    def can_download(self) -> bool:
        return self.blocker is None

    @property
    def author_label(self) -> str:
        if not self.first_author:
            return "作者未知"
        if self.author_count > 1:
            return f"{self.first_author} 等 {self.author_count} 人"
        return self.first_author

    @property
    def year_label(self) -> str:
        return str(self.year) if self.year is not None else "年份未知"


def build_views(
    results: Sequence[MergeResult],
    *,
    paper_ids: Mapping[str, str] | None = None,
    library_ids: Sequence[str] | set[str] = frozenset(),
    families: Sequence[VersionGroup] = (),
) -> list[CandidateView]:
    """把合并后的候选投影成视图，编号按输入顺序从 1 开始。

    阻塞原因按**优先级**只给一个，顺序是有讲究的：

    1. 已在库 → 最该先说的原因。合规与否都无所谓，反正不用再下。
    2. 同族已有代表 → 说了"能下"会诱导人重复下载同一项工作，直接写清"另一篇是代表"。
    3. 合规拒绝 → 这才是真正的"下不了"。

    如果把 3 排在 1 前面，已入库的论文会显示成"许可证不允许"，人会去做无用的策略调整。
    """
    id_map = paper_ids or {}
    library = set(library_ids)
    representative = representative_map(families)

    views: list[CandidateView] = []
    for position, result in enumerate(results, start=1):
        paper = result.paper
        final_id = id_map.get(paper.paper_id, paper.paper_id)
        rep_id = representative.get(paper.paper_id, paper.paper_id)

        blocker, detail = _blocker_for(
            paper=paper,
            license_value=result.candidate.license,
            final_id=final_id,
            representative_id=rep_id,
            library=library,
        )
        family = _family_of(paper.paper_id, families)
        views.append(
            CandidateView(
                index=position,
                paper_id=final_id,
                title=paper.title,
                year=paper.year,
                venue=paper.venue,
                first_author=paper.authors[0] if paper.authors else None,
                author_count=len(paper.authors),
                citation_count=paper.citation_count,
                oa_status=paper.oa_status.value,
                license=result.candidate.license,
                pdf_url=paper.oa_url,
                blocker=blocker,
                blocker_detail=detail,
                family_id=family.group_id if family is not None else None,
                family_size=len(family.members) if family is not None else 1,
                in_library=final_id in library,
                abstract=paper.abstract,
            )
        )
    return views


def _blocker_for(
    *,
    paper: PaperRecord,
    license_value: str | None,
    final_id: str,
    representative_id: str,
    library: set[str],
) -> tuple[BlockerCode | None, str | None]:
    if final_id in library:
        return BlockerCode.ALREADY_IN_LIBRARY, f"库里已有 {final_id}"

    if representative_id != final_id:
        return BlockerCode.FAMILY_DUPLICATE, f"同族代表是 {representative_id}"

    decision = decide(
        oa_status=paper.oa_status,
        license_value=license_value,
        oa_url=paper.oa_url,
    )
    if decision.allowed:
        return None, None
    # 合规码与 BlockerCode 同值，直接按值转换；不同值说明两处词表漂移了，应当立刻暴露。
    return BlockerCode(decision.code.value), decision.reason


def _family_of(paper_id: str, families: Sequence[VersionGroup]) -> VersionGroup | None:
    for family in families:
        if any(member.paper_id == paper_id for member in family.members):
            return family
    return None


def render_table(views: Sequence[CandidateView], *, abstract_chars: int = 80) -> str:
    """终端表格。每条两行：标题行（编号 + 可下标记 + 原因）与元信息行。

    不追求等宽对齐：中文标题宽度不定，用空格硬凑在不同终端里都会错位；
    靠缩进 + 分隔符读起来更稳。
    """
    if not views:
        return "（没有候选）"

    lines: list[str] = []
    for view in views:
        if view.blocker is None:
            mark = "[可下]"
            reason = ""
        else:
            mark = "[跳过]"
            label = BLOCKER_LABELS.get(view.blocker, view.blocker.value)
            reason = f"  ← {label}"

        lines.append(f"{view.index:>3}. {mark} {view.title}{reason}")

        meta = [
            view.year_label,
            view.venue or "无期刊信息",
            view.author_label,
            f"引用 {view.citation_count}" if view.citation_count is not None else "引用数未知",
            f"OA={view.oa_status}",
        ]
        if view.license:
            meta.append(f"许可 {view.license}")
        if view.family_size > 1:
            meta.append(f"版本族 {view.family_id}（{view.family_size} 篇）")
        if view.in_library:
            meta.append("已在库")
        lines.append("     " + " · ".join(meta))

        if view.blocker_detail:
            lines.append(f"     原因：{view.blocker_detail}")
        if view.abstract:
            snippet = " ".join(view.abstract.split())
            if len(snippet) > abstract_chars:
                snippet = snippet[:abstract_chars] + "…"
            lines.append(f"     摘要：{snippet}")
    return "\n".join(lines)


def summarize_blockers(views: Sequence[CandidateView]) -> list[tuple[BlockerCode, int]]:
    """按原因计数，多的在前；同数时按枚举定义顺序，保证输出稳定。"""
    counts: dict[BlockerCode, int] = {}
    for view in views:
        if view.blocker is not None:
            counts[view.blocker] = counts.get(view.blocker, 0) + 1
    order = {code: position for position, code in enumerate(BlockerCode)}
    return sorted(counts.items(), key=lambda item: (-item[1], order[item[0]]))


__all__ = [
    "BLOCKER_LABELS",
    "BlockerCode",
    "CandidateView",
    "build_views",
    "render_table",
    "summarize_blockers",
]
