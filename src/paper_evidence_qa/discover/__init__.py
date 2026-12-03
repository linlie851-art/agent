"""论文发现与批量下载（主干 B）。

四个缺口对应四个模块：

- ``view``：候选视图——把"能不能下、为什么不能下"摆到台面上（B-1）
- ``select``：人选解析——人指定下哪几篇（B-2）
- ``batch``：批量下载——单篇失败不带走整批，逐篇结构化记账（B-3/B-4）
- ``cli``：串起来，并给出退出码
"""

from __future__ import annotations

from paper_evidence_qa.discover.batch import (
    BatchItem,
    BatchReport,
    ItemStatus,
    accumulate_files,
    attach_ingest,
    run_batch,
    summarize,
)
from paper_evidence_qa.discover.select import SelectionError, parse_selection
from paper_evidence_qa.discover.view import (
    BLOCKER_LABELS,
    BlockerCode,
    CandidateView,
    build_views,
    render_table,
    summarize_blockers,
)

__all__ = [
    "BLOCKER_LABELS",
    "BatchItem",
    "BatchReport",
    "BlockerCode",
    "CandidateView",
    "ItemStatus",
    "SelectionError",
    "accumulate_files",
    "attach_ingest",
    "build_views",
    "parse_selection",
    "render_table",
    "run_batch",
    "summarize",
    "summarize_blockers",
]
