"""版本族识别（M4-3）。

M4-1/M4-2 回答"这些记录是不是**同一篇**论文"——是就合并成一条。这一层回答
另一个问题：**两篇不同的论文，是不是同一项工作的不同版本**。

| 关系 | 例子 | 处理 |
| --- | --- | --- |
| 同一篇（多源记录） | OpenAlex 一条 + arXiv 一条，都是 2406.15319 | M4-1/M4-2：合并成一条 |
| 同族不同篇 | arXiv 预印本 → EMNLP 会议版 → 期刊扩写版 | **本模块**：不合并，标 `vgr_` 族 + 选权威版本 |
| 不同篇不同族 | 两篇都叫 LongRAG，作者完全不同 | 各自独立，不建族 |

**为什么不能用标题相似度当主判据。** 学术标题高度模板化，撞名是常态。真实检索里
抓到的两篇 LongRAG（Ziyan Jiang 等 / Qi Zhao 等，2024）关键词相似度 0.40，但作者
重叠 0.00——它们是两个独立工作。反过来，同一工作的会议版常在标题前加项目名
（``TeleOracle: Fine-Tuned RAG...`` 与 ``Leveraging Fine-Tuned RAG...``），关键词
相似度只有 0.50，作者重叠 0.86。

所以判定顺序是：**作者姓氏重叠**是主判据（人换了就是换了工作），**标题关键词**
只是进门门槛，**年份差**做兜底。三个条件同时满足才建族。

**传递性陷阱。** A~B、B~C 各自成立不代表 A~C 成立（同一位作者的不同项目会串成链）。
本模块不做无条件并查集，而是"逐对验证后才能挂靠/合并"，保证族内任意两篇都满足条件。
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import combinations

from paper_evidence_qa.ids import deterministic_id
from paper_evidence_qa.schemas import (
    DocType,
    PaperRecord,
    SourceName,
    VersionRelation,
    VersionType,
)

AUTHOR_OVERLAP_THRESHOLD = 0.5
"""作者姓氏 Jaccard 重叠下限。低于此值一律不建族——这是唯一能否决的主判据。

取 0.5 而不是更高：作者列表会随版本扩张（会议版补贡献者），一条 3 人、一条 4 人时
重叠率天然是 0.67 而不是 1.0。再考虑 ``Li, Xiaoxi`` 被上游拆成两个作者这类噪声，
阈值定高会大量漏判真版本族。
"""

TITLE_KEYWORD_THRESHOLD = 0.3
"""标题关键词 Jaccard 下限。只作进门门槛，不单独成立。

低于此值说明两篇讲的根本不是一件事（同一作者的不同项目），哪怕作者全同也不建族。
"""

YEAR_GAP_LIMIT = 2
"""同族版本的最大年份差。预印本到正式发表通常 1~2 年，超过则更像续作。"""

VERSION_TYPE_PRIORITY: tuple[VersionType, ...] = (
    VersionType.JOURNAL,
    VersionType.CONFERENCE,
    VersionType.PREPRINT,
    VersionType.OTHER,
    VersionType.UNKNOWN,
)
"""权威版本优先级（高 → 低）。正式发表版优先于预印本。

期刊排在会议之前：期刊版常是会议版的扩写定稿。**引用数不参与**——预印本因为发布早
往往引用更多，但"传播广"不等于"版本权威"。
"""

_ARXIV_DOI_PREFIX = "10.48550/"
"""arXiv 自分配 DOI 的前缀。出现即说明这是预印本记录，比 ``doc_type`` 更硬。"""

_STOPWORDS = frozenset(
    {
        "a", "about", "above", "after", "again", "against", "all", "also", "an",
        "and", "any", "are", "as", "at", "be", "because", "been", "before",
        "being", "below", "between", "both", "but", "by", "can", "could", "did",
        "do", "does", "doing", "down", "during", "each", "few", "for", "from",
        "further", "had", "has", "have", "having", "he", "her", "here", "hers",
        "him", "his", "how", "if", "in", "into", "is", "it", "its", "itself",
        "just", "may", "might", "more", "most", "must", "no", "nor", "not",
        "now", "of", "off", "on", "once", "only", "or", "other", "our", "ours",
        "out", "over", "own", "same", "she", "should", "so", "some", "such",
        "than", "that", "the", "their", "theirs", "them", "then", "there",
        "these", "they", "this", "those", "through", "to", "too", "under",
        "until", "up", "very", "via", "was", "we", "were", "what", "when",
        "where", "which", "while", "who", "whom", "why", "will", "with",
        "would", "you", "your",
    }
)
"""标题相似度不计入的虚词。不剔除的话任何两篇英文论文都会因为 "for/of/the" 天然相似。"""

_ORGANIZATION_MARKERS = frozenset(
    {
        "academy", "association", "center", "centre", "college", "committee",
        "consortium", "corp", "corporation", "department", "editorial",
        "foundation", "inc", "institute", "institution", "journal",
        "laboratories", "laboratory", "labs", "ltd", "press", "proceedings",
        "publisher", "society", "symposium", "university", "workshop",
    }
)
"""出现在"作者"位置上但实际是机构/版权行的标记词。

真实案例：ACL Anthology 某条记录的作者首项是 ``Association for Computational
Linguistics 2025``。留着它会稀释作者重叠率，让本该同族的两条记录掉到阈值以下。
"""

_CONFERENCE_VENUE_WORDS = (
    "proceedings",
    "conference",
    "workshop",
    "symposium",
    "colloquium",
    "congress",
    "meeting",
)

_JOURNAL_VENUE_WORDS = (
    "journal",
    "transactions",
    "letters",
    "review",
    "surveys",
    "magazine",
    "annals",
    "bulletin",
)

_TOKEN_SPLIT = re.compile(r"[-_/]+")
_WORD = re.compile(r"[a-z][a-z0-9]{2,}")


@dataclass(frozen=True, slots=True)
class VersionGroup:
    """一个版本族：同一项工作在不同阶段的多个记录。

    ``members`` 保持输入相对顺序；``relations`` 与 ``members`` 一一对应，
    携带判定依据（``relation_evidence``）与置信度，答辩问"凭什么同族"时答案在这里。
    """

    group_id: str
    members: tuple[PaperRecord, ...]
    relations: tuple[VersionRelation, ...]

    @property
    def canonical(self) -> PaperRecord | None:
        """权威版本（全族引用时该引哪一篇）。"""
        for member, relation in zip(self.members, self.relations, strict=True):
            if relation.is_canonical:
                return member
        return None

    @property
    def downloadable(self) -> tuple[PaperRecord, ...]:
        """族内所有带开放链接的成员。

        ``canonical`` 是语义权威，``downloadable`` 是实际能下到全文的那些——
        两者可能不重合（期刊版封闭而预印本开放）。编排层据此决定"引哪篇、下哪篇"。
        """
        return tuple(member for member in self.members if member.oa_url)


def author_surnames(authors: Sequence[str]) -> frozenset[str]:
    """从作者列表提取规范化的姓氏集合。

    三种格式都要吃得下：``Given Family``（取最后一段）、``Family, Given``（取逗号前）、
    以及被上游拆碎的片段。机构名与版权行一律剔除。
    """
    surnames: set[str] = set()
    for raw in authors:
        text = " ".join(raw.split())
        if not text:
            continue
        if any(marker in text.casefold() for marker in _ORGANIZATION_MARKERS):
            continue
        if "," in text:
            head = text.split(",", 1)[0]
        else:
            head = text.split()[-1]
        surname = "".join(ch for ch in head.casefold() if ch.isalpha())
        if surname:
            surnames.add(surname)
    return frozenset(surnames)


def title_keywords(title: str) -> frozenset[str]:
    """标题的实词集合，用于相似度计算（虚词剔除、连字符拆分、纯数字剔除）。"""
    normalized = _TOKEN_SPLIT.sub(" ", (title or "").casefold())
    return frozenset(
        word for word in _WORD.findall(normalized) if word not in _STOPWORDS
    )


def version_type_of(paper: PaperRecord) -> VersionType:
    """判定一条记录本身的版本形态。

    证据强度从高到低：arXiv DOI → ``doc_type`` → 会议/期刊名 → arXiv ID → 来源。
    """
    if paper.doi and paper.doi.casefold().startswith(_ARXIV_DOI_PREFIX):
        return VersionType.PREPRINT
    if paper.doc_type is DocType.PREPRINT:
        return VersionType.PREPRINT
    if paper.doc_type is DocType.CONFERENCE_PAPER:
        return VersionType.CONFERENCE
    if paper.doc_type is DocType.JOURNAL_ARTICLE:
        return VersionType.JOURNAL
    if paper.doc_type is DocType.REVIEW:
        # 综述是正式发表的文章形态（多为期刊综述），不该被当成"未知"排到最末，
        # 否则选权威版本时会输给预印本。
        return VersionType.JOURNAL

    venue = (paper.venue or "").casefold()
    if any(word in venue for word in _CONFERENCE_VENUE_WORDS):
        return VersionType.CONFERENCE
    if any(word in venue for word in _JOURNAL_VENUE_WORDS):
        return VersionType.JOURNAL

    if paper.arxiv_id:
        return VersionType.PREPRINT
    if paper.sources and all(name is SourceName.ARXIV for name in paper.sources):
        return VersionType.PREPRINT
    return VersionType.UNKNOWN


def find_version_groups(papers: Sequence[PaperRecord]) -> list[VersionGroup]:
    """把论文列表切成版本族。**只返回成员数 ≥ 2 的族。**

    单篇不建族：``version_group_id`` 留空表示"没有兄弟版本"，比给每篇都编一个
    只含自己的族更有信息量。族间顺序按族内首个成员的输入顺序排列。
    """
    if len(papers) < 2:
        return []

    scores = _score_all_pairs(papers)
    clusters = _cluster(papers, scores)
    return [_build_group(papers, indices, scores) for indices in clusters]


# ---------------------------------------------------------------- 内部：打分


@dataclass(frozen=True, slots=True)
class _PairScore:
    """一对论文的匹配分数。``None`` 表示不满足建族条件（用不到本类型）。"""

    left: int
    right: int
    author_overlap: float
    title_overlap: float
    year_gap: int | None
    evidence: str
    confidence: float


def _jaccard(left: frozenset[str], right: frozenset[str]) -> float:
    if not left or not right:
        return 0.0
    return len(left & right) / len(left | right)


def _score_pair(papers: Sequence[PaperRecord], left: int, right: int) -> _PairScore | None:
    """判定两篇论文是否属于同一版本族。不满足任一条件即返回 ``None``。"""
    first, second = papers[left], papers[right]

    # 强键相同 → 这是"同一篇"没被 M4-1 合并掉，不是版本关系。静默跳过，
    # 交给上游去修，本层不越权替它合并。
    if first.doi and first.doi == second.doi:
        return None
    if first.arxiv_id and first.arxiv_id == second.arxiv_id:
        return None

    year_gap: int | None = None
    if first.year is not None and second.year is not None:
        year_gap = abs(first.year - second.year)
        if year_gap > YEAR_GAP_LIMIT:
            return None

    author_overlap = _jaccard(
        author_surnames(first.authors), author_surnames(second.authors)
    )
    if author_overlap < AUTHOR_OVERLAP_THRESHOLD:
        return None

    title_overlap = _jaccard(title_keywords(first.title), title_keywords(second.title))
    if title_overlap < TITLE_KEYWORD_THRESHOLD:
        return None

    if author_overlap >= 0.8 and title_overlap >= 0.6:
        evidence, confidence = "author_title_fuzzy", 0.9
    elif author_overlap >= 0.8:
        evidence, confidence = "author_dominant", 0.8
    else:
        evidence, confidence = "author_title_weak", 0.65

    return _PairScore(
        left=left,
        right=right,
        author_overlap=author_overlap,
        title_overlap=title_overlap,
        year_gap=year_gap,
        evidence=evidence,
        confidence=confidence,
    )


def _score_all_pairs(papers: Sequence[PaperRecord]) -> dict[tuple[int, int], _PairScore]:
    """预计算所有满足条件的对子，键为 ``(较小下标, 较大下标)``。"""
    scores: dict[tuple[int, int], _PairScore] = {}
    for left, right in combinations(range(len(papers)), 2):
        score = _score_pair(papers, left, right)
        if score is not None:
            scores[(left, right)] = score
    return scores


def _pair(
    scores: dict[tuple[int, int], _PairScore], left: int, right: int
) -> _PairScore | None:
    return scores.get((left, right) if left < right else (right, left))


# ---------------------------------------------------------------- 内部：聚类


def _cluster(
    papers: Sequence[PaperRecord], scores: dict[tuple[int, int], _PairScore]
) -> list[list[int]]:
    """按置信度降序贪心建族，每次挂靠/合并都要求与目标族**全部成员**逐对成立。

    这就是与朴素并查集的分界：并查集只要连通就合并，会把 A~B~C 的链条并成一团，
    哪怕 A 与 C 毫无关系。这里任何一次扩张都要过全量校验，代价是 O(n³) 最坏，
    但 n 是单轮检索量级（几十），完全够用。
    """
    ordered = sorted(
        scores.values(),
        key=lambda item: (
            -item.confidence,
            -item.author_overlap,
            -item.title_overlap,
            item.left,
            item.right,
        ),
    )

    clusters: list[list[int]] = []
    cluster_of: dict[int, int] = {}

    for score in ordered:
        left_cluster = cluster_of.get(score.left)
        right_cluster = cluster_of.get(score.right)

        if left_cluster is None and right_cluster is None:
            clusters.append([score.left, score.right])
            position = len(clusters) - 1
            cluster_of[score.left] = position
            cluster_of[score.right] = position
            continue

        if left_cluster is not None and right_cluster is None:
            if _compatible_with_cluster(scores, score.right, clusters[left_cluster]):
                clusters[left_cluster].append(score.right)
                cluster_of[score.right] = left_cluster
            continue

        if left_cluster is None and right_cluster is not None:
            if _compatible_with_cluster(scores, score.left, clusters[right_cluster]):
                clusters[right_cluster].append(score.left)
                cluster_of[score.left] = right_cluster
            continue

        if left_cluster == right_cluster:
            continue

        assert left_cluster is not None and right_cluster is not None
        if all(
            _pair(scores, a, b) is not None
            for a in clusters[left_cluster]
            for b in clusters[right_cluster]
        ):
            for member in clusters[left_cluster]:
                clusters[right_cluster].append(member)
                cluster_of[member] = right_cluster
            clusters[left_cluster] = []

    return [sorted(indices) for indices in clusters if len(indices) >= 2]


def _compatible_with_cluster(
    scores: dict[tuple[int, int], _PairScore], index: int, cluster: Sequence[int]
) -> bool:
    return all(_pair(scores, index, member) is not None for member in cluster)


# ---------------------------------------------------------------- 内部：组装


def _build_group(
    papers: Sequence[PaperRecord],
    indices: Sequence[int],
    scores: dict[tuple[int, int], _PairScore],
) -> VersionGroup:
    members = tuple(papers[index] for index in indices)
    # 用成员 ID 排序后派生，保证与输入顺序无关（反转输入也得到同一个族标识）。
    group_id = deterministic_id("vgr", *sorted(member.paper_id for member in members))
    canonical = _pick_canonical(members)

    relations = tuple(
        VersionRelation(
            group_id=group_id,
            paper_id=member.paper_id,
            version_type=version_type_of(member),
            version_label=member.venue,
            is_canonical=member.paper_id == canonical.paper_id,
            relation_evidence=_evidence_for(index, indices, scores),
            confidence=_confidence_for(index, indices, scores),
        )
        for index, member in zip(indices, members, strict=True)
    )
    return VersionGroup(group_id=group_id, members=members, relations=relations)


def _pick_canonical(members: Sequence[PaperRecord]) -> PaperRecord:
    """选权威版本：形态优先级 → 引用数多 → 年份晚 → ID 字典序（保证确定性）。

    引用数只是同形态内的次级排序，不跨形态比较——预印本引用更多也不会抢走会议版。
    """

    def sort_key(paper: PaperRecord) -> tuple[int, int, int, str]:
        priority = VERSION_TYPE_PRIORITY.index(version_type_of(paper))
        citations = -(paper.citation_count if paper.citation_count is not None else -1)
        year = -(paper.year or 0)
        return (priority, citations, year, paper.paper_id)

    return min(members, key=sort_key)


def _best_match(
    index: int, indices: Sequence[int], scores: dict[tuple[int, int], _PairScore]
) -> _PairScore | None:
    best: _PairScore | None = None
    for other in indices:
        if other == index:
            continue
        score = _pair(scores, index, other)
        if score is not None and (best is None or score.confidence > best.confidence):
            best = score
    return best


def _evidence_for(
    index: int, indices: Sequence[int], scores: dict[tuple[int, int], _PairScore]
) -> str:
    """该成员入族的依据。带上具体数值，便于复核与答辩解释。"""
    score = _best_match(index, indices, scores)
    if score is None:  # 理论上不会发生：能进族就有至少一个成立的对子
        return "cluster_member"
    gap = score.year_gap if score.year_gap is not None else "?"
    return (
        f"{score.evidence}:author={score.author_overlap:.2f},"
        f"title={score.title_overlap:.2f},year_gap={gap}"
    )


def _confidence_for(
    index: int, indices: Sequence[int], scores: dict[tuple[int, int], _PairScore]
) -> float:
    score = _best_match(index, indices, scores)
    return score.confidence if score is not None else 0.5


def representative_map(families: Sequence[VersionGroup]) -> dict[str, str]:
    """成员 ``paper_id`` → 该族代表 ``paper_id``。

    代表的选择规则在 ``_representative_paper_id``：权威版可下就下权威版；
    否则退到族内能下到全文的那篇（期刊版封闭、预印本开放是最常见的组合）；
    全族都下不到时仍留权威版当代表——返回空会让"这一族下不了"与"没有这一族"
    混为一谈，下游就没法报告原因了。
    """
    mapping: dict[str, str] = {}
    for family in families:
        chosen = _representative_paper_id(family)
        for member in family.members:
            mapping[member.paper_id] = chosen
    return mapping


def pick_one_per_family(results, families: Sequence[VersionGroup]) -> list:
    """同一项工作的多个版本只留一篇去下载，保持输入顺序。

    为什么必须去这一步：``merge_candidates`` 消除的是"同一篇论文的多源记录"，
    但预印本与它的会议版**是两条不同的记录**（DOI 不同、PDF 也不同）。都下都入库，
    同一项工作会在知识库里占多份、同一事实被算成多条证据——chunk 数量翻倍，
    chunk size 对照实验的指标直接失真。

    入参是 ``MergeResult`` 序列，这里只读 ``result.paper.paper_id``；
    不写死类型是为了让 ``dedup`` 不反向依赖合并模块。
    """
    representative = representative_map(families)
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


__all__ = [
    "AUTHOR_OVERLAP_THRESHOLD",
    "TITLE_KEYWORD_THRESHOLD",
    "VERSION_TYPE_PRIORITY",
    "YEAR_GAP_LIMIT",
    "VersionGroup",
    "author_surnames",
    "find_version_groups",
    "pick_one_per_family",
    "representative_map",
    "title_keywords",
    "version_type_of",
]
