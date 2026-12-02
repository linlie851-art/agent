"""合并裁决（M4-2）。

M4-1 回答了"哪些候选是同一篇论文"，这一层回答"压成一条记录时每个字段听谁的"。

**难点不是合并，是冲突。** 同一篇论文在四个源上的元数据几乎不会一致：

| 字段 | 典型分歧 | 本模块的裁决 |
| --- | --- | --- |
| 标题 | arXiv 是投稿版，期刊是定稿 | 取**非预印本源**的标题 |
| 作者 | 有的源截断成 et al. | 取**最长**列表 |
| 年份 | 预印本 2023，期刊 2024 | 取**最早** |
| 摘要 | 截断长度不同 | 取**最长** |
| 类型 | 一处 preprint、一处 conference | 按固定优先级：综述 > 会议 > 期刊 > 预印本 > 其它 |
| 引用数 | 统计口径不同 | 取**最大**值 |
| 开放获取 | 一个说 open 带链接，一个说 closed | 有链接即可下载 → 按 open |

每条规则都写死在代码里、都能在测试里单独钉住、都在 ``decisions`` 里留一条
trace（"取了这个值、来自哪个源、依据哪条规则"）。答辩问"凭什么"时答案在代码里。

**关于 ``paper_id``：这里不引入第三套算法。** ID 始终由
``sources.normalize.derive_paper_id`` 派生（DOI > arXiv ID > 标题+年份），
与 M2 完全一致。M4 只决定"写哪条字段"，不决定"ID 怎么算"。好处是：组内有 DOI 时，
合并后的 ID 恰好等于 M2 对那条带 DOI 候选算出的 ID——不会凭空冒出一个新 ID。

**这里不能解决的问题**（留给 M4-4 落库层）：跨轮次的 ID 漂移。这一轮检索拿到了 DOI，
下一轮 DOI 源失败只剩 arXiv ID，两轮算出的 ID 会不同。纯函数无法记忆"上次用的是哪个 ID"，
必须在落库时按 DOI/arXiv 反查已有记录并复用。
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime

from paper_evidence_qa.dedup.keys import group_candidates, identity_keys
from paper_evidence_qa.schemas import DocType, OAStatus, PaperRecord, SourceName
from paper_evidence_qa.sources.base import SourceCandidate
from paper_evidence_qa.sources.normalize import derive_paper_id

DOC_TYPE_PRIORITY = (
    DocType.REVIEW,
    DocType.CONFERENCE_PAPER,
    DocType.JOURNAL_ARTICLE,
    DocType.PREPRINT,
    DocType.OTHER,
)
"""类型优先级（高 → 低）。综述信息量最大，预印本最低——论文正式发表后 arXiv 不会撤销，
留着 preprint 会让误判一路传下去。"""

PREPRINT_SOURCES = (SourceName.ARXIV,)
"""被视为预印本源的名字。这些源的标题与会议名不是定稿，合并时让位。"""

OA_EVIDENCE_LIMIT = 256
"""``ShortText`` 的长度上限，合并出的 OA 依据要在此之内。"""


@dataclass(frozen=True, slots=True)
class MergeDecision:
    """一条字段裁决的 trace。只用于解释与调试，不落库、不进契约。"""

    field: str
    value: object
    origin: SourceName | None
    rule: str


@dataclass(frozen=True, slots=True)
class MergeResult:
    """一组候选合并后的结果。

    ``candidate`` 是**合并后的候选**（``PaperRecord`` + 许可证 + 上游主键），
    可以直接喂给 M3 的 ``DownloadService.download_candidate()``——合并与下载之间
    不需要再转换一次类型。
    """

    candidate: SourceCandidate
    keys: frozenset[str]
    """合并后重新派生的匹配键。落库层按这些键建索引查重。"""

    absorbed: int
    """被吸收掉的候选条数（= 组内条数 - 1）。"""

    decisions: tuple[MergeDecision, ...]

    @property
    def paper(self) -> PaperRecord:
        return self.candidate.paper


def merge_group(group: Sequence[SourceCandidate]) -> MergeResult:
    """把一组同源候选压成一条记录。

    单条组**原样返回**，不重建：没有冲突就没有裁决，重建只会带来漏抄字段的风险，
    还会让人误以为发生过合并。
    """
    if not group:
        raise ValueError("合并组不得为空；空组属于调用方 bug")

    if len(group) == 1:
        only = group[0]
        return MergeResult(
            candidate=only,
            keys=identity_keys(only.paper),
            absorbed=0,
            decisions=(),
        )

    decisions: list[MergeDecision] = []

    def record(field: str, value: object, origin: SourceName | None, rule: str) -> None:
        decisions.append(
            MergeDecision(field=field, value=value, origin=origin, rule=rule)
        )

    # ---- 强键：取组内任意一条非空值。理论上组内的 DOI 不会冲突（冲突的候选
    # 不会走到一起），但通过 arXiv 桥接时仍可能出现，此时取输入首条并留痕。
    doi = _first_value(group, key=lambda c: c.paper.doi)
    arxiv_id = _first_value(group, key=lambda c: c.paper.arxiv_id)

    # ---- 标题：定稿优先
    formal = [candidate for candidate in group if not _is_preprint(candidate)]
    title_owner = formal[0] if formal else group[0]
    title = title_owner.paper.title
    record(
        "title",
        title,
        _origin(title_owner),
        "取非预印本源标题（期刊/会议版为定稿）；无出版源时取输入首条",
    )

    # ---- 作者：最长列表
    authors_owner = max(group, key=lambda c: len(c.paper.authors))
    authors = list(authors_owner.paper.authors)
    record(
        "authors",
        authors,
        _origin(authors_owner),
        "取作者数最多的候选（短列表通常是上游截断为 et al.）",
    )

    # ---- 年份：最早
    year_owners = [candidate for candidate in group if candidate.paper.year is not None]
    year_owner = min(year_owners, key=lambda c: c.paper.year) if year_owners else None
    year = year_owner.paper.year if year_owner else None
    record(
        "year",
        year,
        _origin(year_owner) if year_owner else None,
        "取最早年份（预印本先于正式出版；且后续新增源只可能使年份更早，减少漂移）",
    )

    # ---- 会议/期刊名：定稿优先
    venue_owner = next((c for c in formal if c.paper.venue), None) or next(
        (c for c in group if c.paper.venue), None
    )
    venue = venue_owner.paper.venue if venue_owner else None
    record(
        "venue",
        venue,
        _origin(venue_owner) if venue_owner else None,
        "取非预印本源的首个非空会议/期刊名",
    )

    # ---- 摘要：最长
    abstract_owner = max(group, key=lambda c: len(c.paper.abstract or ""))
    abstract = abstract_owner.paper.abstract
    record(
        "abstract",
        abstract,
        _origin(abstract_owner) if abstract else None,
        "取最长摘要（各源截断程度不同，最长者信息最全）",
    )

    # ---- 类型：固定优先级
    present_types = {candidate.paper.doc_type for candidate in group}
    doc_type = next(
        (candidate for candidate in DOC_TYPE_PRIORITY if candidate in present_types),
        DocType.OTHER,
    )
    doc_type_owner = next((c for c in group if c.paper.doc_type is doc_type), None)
    record(
        "doc_type",
        doc_type,
        _origin(doc_type_owner) if doc_type_owner else None,
        "按固定优先级取：综述 > 会议 > 期刊 > 预印本 > 其它（预印本标记最低）",
    )

    # ---- 开放获取：有链接即可下载
    opener = next(
        (
            candidate
            for candidate in group
            if candidate.paper.oa_status is OAStatus.OPEN and candidate.paper.oa_url
        ),
        None,
    )
    if opener is not None:
        oa_status = OAStatus.OPEN
        oa_url = opener.paper.oa_url
        oa_rule = "组内存在'明确开放且给出链接'的候选，按开放处理（链接可验证，封闭声明常源于未核查）"
    else:
        has_unknown = any(
            candidate.paper.oa_status is OAStatus.UNKNOWN for candidate in group
        )
        oa_status = OAStatus.UNKNOWN if has_unknown else OAStatus.CLOSED
        oa_url = None
        oa_rule = (
            "组内无可下载链接；存在 unknown 则保留 unknown（无证据不臆断封闭）"
            if has_unknown
            else "全组均声明封闭且无链接"
        )
    record("oa_status", oa_status, _origin(opener) if opener else None, oa_rule)
    record(
        "oa_url",
        oa_url,
        _origin(opener) if opener else None,
        "跟随 oa_status：仅当判为 open 时携带链接（契约禁止 closed 带链接）",
    )

    # ---- 引用数：最大
    cited = [candidate for candidate in group if candidate.paper.citation_count is not None]
    citation_owner = (
        max(cited, key=lambda c: c.paper.citation_count) if cited else None
    )
    citation_count = citation_owner.paper.citation_count if citation_owner else None
    record(
        "citation_count",
        citation_count,
        _origin(citation_owner) if citation_owner else None,
        "取最大值（各源统计口径不同，最大值最接近真实传播广度）",
    )

    # ---- 来源：并集，保持首次出现顺序
    sources: list[SourceName] = []
    for candidate in group:
        for name in candidate.paper.sources:
            if name not in sources:
                sources.append(name)
    record(
        "sources",
        sources,
        None,
        "取并集并保持首次出现顺序，便于追溯这条记录由哪几个源拼出",
    )

    # ---- 上游外部 ID：合并，同键以先出现者为准
    external_ids: dict[str, str] = {}
    for candidate in group:
        for key, value in candidate.paper.external_ids.items():
            external_ids.setdefault(key, value)
    record("external_ids", external_ids, None, "合并各源外部 ID，同键以先出现者为准")

    # ---- 时间戳：首次取最早，刷新取最晚（两个方向相反）
    first_seen = min(candidate.paper.first_seen_at for candidate in group)
    last_refreshed = max(candidate.paper.last_refreshed_at for candidate in group)
    record(
        "first_seen_at",
        first_seen,
        None,
        "取最早（这篇论文第一次被我们看见的时间）",
    )
    record(
        "last_refreshed_at",
        last_refreshed,
        None,
        "取最晚（这篇论文最近一次被刷新核对的时间）",
    )

    # ---- paper_id：复用 M2 规则，不新造算法
    try:
        paper_id = derive_paper_id(
            doi=doi, arxiv_id=arxiv_id, title=title, year=year
        )
        id_rule = "复用 M2 derive_paper_id（DOI > arXiv ID > 标题+年份），不引入新算法"
    except ValueError:  # 标题归一化后为空等极端情况
        paper_id = group[0].paper.paper_id
        id_rule = "无法派生（标题归一化后为空），回退组内首条候选的既有 ID"
    record("paper_id", paper_id, None, id_rule)

    # ---- 组装。未做合并版本族的记录，version_group_id 留给 M4-3
    paper = PaperRecord(
        paper_id=paper_id,
        title=title,
        authors=authors,
        year=year,
        venue=venue,
        doi=doi,
        arxiv_id=arxiv_id,
        abstract=abstract,
        doc_type=doc_type,
        sources=sources,
        external_ids=external_ids,
        oa_status=oa_status,
        oa_url=oa_url,
        citation_count=citation_count,
        is_in_local_kb=any(candidate.paper.is_in_local_kb for candidate in group),
        version_group_id=None,
        first_seen_at=first_seen,
        last_refreshed_at=last_refreshed,
    )

    # 许可证优先跟随"开放那条"，但那条常留空（OpenAlex 通常不给 license），
    # 此时退到组内任一条非空许可证——M3 的合规白名单靠它放行，缺了会被误判为不可下载。
    license_value = (
        opener.license if opener and opener.license else _first_value(group, key=lambda c: c.license)
    )

    merged = SourceCandidate(
        paper=paper,
        upstream_id=_first_value(group, key=lambda c: c.upstream_id),
        license=license_value,
        oa_evidence=_build_oa_evidence(group, opener),
    )

    return MergeResult(
        candidate=merged,
        keys=identity_keys(paper),
        absorbed=len(group) - 1,
        decisions=tuple(decisions),
    )


def merge_candidates(candidates: Sequence[SourceCandidate]) -> list[MergeResult]:
    """M4 的对外入口：跨源候选 → 去重合并后的记录列表。

    组间顺序与候选首次出现顺序一致，组内按输入相对顺序排列（由 M4-1 保证）。
    """
    return [merge_group(group) for group in group_candidates(candidates)]


def _is_preprint(candidate: SourceCandidate) -> bool:
    """判断这条候选是否代表"预印本形态"。

    两种信号取其一即算：显式 ``doc_type=preprint``，或来源全是预印本源。
    """
    if candidate.paper.doc_type is DocType.PREPRINT:
        return True
    return all(name in PREPRINT_SOURCES for name in candidate.paper.sources)


def _origin(candidate: SourceCandidate) -> SourceName | None:
    """取候选的主来源名，用于 trace。"""
    return candidate.paper.sources[0] if candidate.paper.sources else None


def _first_value(group: Sequence[SourceCandidate], *, key) -> object | None:
    """按输入顺序取第一个非空字段值。"""
    for candidate in group:
        value = key(candidate)
        if value:
            return value
    return None


def _build_oa_evidence(
    group: Sequence[SourceCandidate], opener: SourceCandidate | None
) -> str | None:
    """合并后的开放获取依据。必须能回答"凭什么判定这篇能下载"。"""
    if opener is None:
        return None
    origin = _origin(opener)
    text = (
        f"合并 {len(group)} 条候选后取可下载者："
        f"{origin.value if origin else 'unknown'} 声明 open 且提供链接 {opener.paper.oa_url}"
    )
    return text[:OA_EVIDENCE_LIMIT]


__all__ = [
    "DOC_TYPE_PRIORITY",
    "OA_EVIDENCE_LIMIT",
    "PREPRINT_SOURCES",
    "MergeDecision",
    "MergeResult",
    "merge_candidates",
    "merge_group",
]
