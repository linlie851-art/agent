"""跨轮次身份对齐（M4-4）。

**为什么这一层必须存在。** M4-2 的 `paper_id` 由"本轮可得的最强键"派生
（DOI > arXiv ID > 标题+年份）。同一个强键源挂掉，下一轮就会派生出另一个 ID：

| 轮次 | 本轮输入 | 派生 ID |
| --- | --- | --- |
| 第一轮 | DOI（OpenAlex 正常返回） | `ppr_A` |
| 第二轮 | 只有 arXiv ID（Crossref 超时） | `ppr_B` |

纯函数无法记忆"上次用的是哪个 ID"——它只看本轮输入。记忆只能放在库里。
所以这一层做两支纯函数：

- ``resolve_identities``：本轮论文 + 库中已知身份 → 每篇该用哪个 ``paper_id``；
- ``resolve_version_groups``：版本族同理，族标识复用而不是重新派生。

两者都不碰 IO，存储实现在 ``storage/identity_store.py``。

**冲突不静默。** 如果本轮论文的 DOI 与 arXiv ID 分别命中库里两条不同记录，说明
库里已经存在两条本应合并的记录（历史上两轮拿到不同键造成）。此时取 DOI 那条
（出版方唯一分配，比 arXiv ID 权威），并把另一条放进 ``conflicts``，让落库层有机会合并，
而不是悄悄选一个了事。
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from paper_evidence_qa.dedup.versions import VersionGroup
from paper_evidence_qa.schemas import PaperRecord
from paper_evidence_qa.sources.normalize import normalize_arxiv_id, normalize_doi


@dataclass(frozen=True, slots=True)
class KnownIdentity:
    """库里已有的一条身份记录。只需参与匹配的字段，不复制整条 ``PaperRecord``。"""

    paper_id: str
    doi: str | None = None
    arxiv_id: str | None = None
    version_group_id: str | None = None


@dataclass(frozen=True, slots=True)
class IdentityResolution:
    """一条论文的身份裁决结果。"""

    local_paper_id: str
    """本轮由 M4-2 派生的 ID。"""

    paper_id: str
    """最终应使用的 ID：命中库记录则为库中 ID，否则等于 ``local_paper_id``。"""

    matched_by: str | None
    """命中依据，``"doi"`` / ``"arxiv_id"`` / ``None``（未命中）。"""

    conflicts: tuple[str, ...] = ()
    """同时命中的其他库内 ID。非空表示库里存在待合并的重复记录。"""


def resolve_identities(
    papers: Sequence[PaperRecord],
    known: Sequence[KnownIdentity],
) -> dict[str, IdentityResolution]:
    """为每篇论文决定最终 ``paper_id``。返回「本轮 ID → 裁决结果」。

    匹配只认强键（DOI、arXiv ID）。标题+年份不参与：它本来就不唯一，
    用它去库里找"可能是同一篇"的记录，等于把误合写进库。
    """
    doi_index: dict[str, str] = {}
    arxiv_index: dict[str, str] = {}
    for item in known:
        doi = normalize_doi(item.doi)
        if doi:
            doi_index.setdefault(doi, item.paper_id)
        arxiv_id = normalize_arxiv_id(item.arxiv_id)
        if arxiv_id:
            arxiv_index.setdefault(arxiv_id, item.paper_id)

    resolutions: dict[str, IdentityResolution] = {}
    for paper in papers:
        by_doi = doi_index.get(normalize_doi(paper.doi)) if paper.doi else None
        by_arxiv = arxiv_index.get(normalize_arxiv_id(paper.arxiv_id)) if paper.arxiv_id else None

        if by_doi and by_arxiv and by_doi != by_arxiv:
            chosen, matched_by, conflicts = by_doi, "doi", (by_arxiv,)
        elif by_doi:
            chosen, matched_by, conflicts = by_doi, "doi", ()
        elif by_arxiv:
            chosen, matched_by, conflicts = by_arxiv, "arxiv_id", ()
        else:
            chosen, matched_by, conflicts = paper.paper_id, None, ()

        resolutions[paper.paper_id] = IdentityResolution(
            local_paper_id=paper.paper_id,
            paper_id=chosen,
            matched_by=matched_by,
            conflicts=conflicts,
        )
    return resolutions


def resolve_version_groups(
    groups: Sequence[VersionGroup],
    known: Sequence[KnownIdentity],
    paper_id_map: Mapping[str, str],
) -> dict[str, str]:
    """为每个版本族决定最终 ``group_id``。返回「本轮族 ID → 最终族 ID」。

    规则：族内任一成员在库里已有族标识，整族沿用；多个成员分属不同族（历史分裂）
    时取字典序最小的那个——必须是确定性的，否则同一份数据跑两次得到不同族 ID，
    对照实验无法复现。

    ``paper_id_map`` 是本轮 ID → 最终 ID 的映射（``resolve_identities`` 的产物），
    因为查库得用最终 ID。
    """
    stored_group: dict[str, str] = {
        item.paper_id: item.version_group_id
        for item in known
        if item.version_group_id
    }

    resolved: dict[str, str] = {}
    for group in groups:
        candidates: set[str] = set()
        for member in group.members:
            final_id = paper_id_map.get(member.paper_id, member.paper_id)
            existing = stored_group.get(final_id)
            if existing:
                candidates.add(existing)
        resolved[group.group_id] = min(candidates) if candidates else group.group_id
    return resolved


__all__ = [
    "IdentityResolution",
    "KnownIdentity",
    "resolve_identities",
    "resolve_version_groups",
]
