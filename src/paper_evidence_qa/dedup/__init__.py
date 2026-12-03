"""去重与版本关系识别（M4）。

这个包回答两个不同的问题，不要混为一谈：

- **同一性**（``keys`` / ``merge``）：这两条记录是不是同一篇论文？是就合并成一条。
- **版本关系**（``versions``）：这两篇不同的论文是不是同一项工作的不同版本？
  （arXiv 预印本 → 会议版 → 期刊版）关系是"同族不同篇"，不合并记录，只建族。

把两者混在一起会导致两种典型错误：把预印本和期刊版合成一条（丢版本信息），
或者把同一篇论文的多源记录当成不同版本（证据重复计数）。

用法（M2 之后、M3 之前）：

>>> from paper_evidence_qa.dedup import merge_candidates
>>> for result in merge_candidates(outcome.candidates):
...     result.candidate        # 可直接传给 DownloadService.download_candidate()
...     result.decisions        # 每个字段"听谁的、为什么"的 trace
"""

from __future__ import annotations

from paper_evidence_qa.dedup.identity import (
    IdentityResolution,
    KnownIdentity,
    resolve_identities,
    resolve_version_groups,
)
from paper_evidence_qa.dedup.keys import group_candidates, identity_keys
from paper_evidence_qa.dedup.merge import (
    MergeDecision,
    MergeResult,
    merge_candidates,
    merge_group,
)
from paper_evidence_qa.dedup.versions import (
    VersionGroup,
    author_surnames,
    find_version_groups,
    pick_one_per_family,
    representative_map,
    title_keywords,
    version_type_of,
)

__all__ = [
    "IdentityResolution",
    "KnownIdentity",
    "MergeDecision",
    "MergeResult",
    "VersionGroup",
    "author_surnames",
    "find_version_groups",
    "group_candidates",
    "identity_keys",
    "merge_candidates",
    "merge_group",
    "pick_one_per_family",
    "representative_map",
    "resolve_identities",
    "resolve_version_groups",
    "title_keywords",
    "version_type_of",
]
