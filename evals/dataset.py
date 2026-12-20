"""版本化的问题集（M11）。

四类问题对齐 doc/评估设计.md §3：
- answerable：本地库内有支撑证据
- needs_online：本地覆盖不足，需联网补充
- unanswerable：领域内确实无证据，正确行为是拒答
- multi_hop：需跨多篇文献综合

每题带 ``relevant_ids``（人工标注的相关文档/块 id）——这是检索指标的分母。
unanswerable 类没有相关文档，故允许为空；其余类必须有，否则 recall 无从算起。

数据不是代码的替代品：问题集要能存成 JSON、带版本 id，评估记录据此对齐。
"""

from __future__ import annotations

import json
from enum import Enum
from pathlib import Path
from typing import Any

from pydantic import Field, model_validator

from paper_evidence_qa.schemas import BaseSchema


class QuestionKind(str, Enum):
    ANSWERABLE = "answerable"
    NEEDS_ONLINE = "needs_online"
    UNANSWERABLE = "unanswerable"
    MULTI_HOP = "multi_hop"


class EvalCase(BaseSchema):
    case_id: str
    kind: QuestionKind
    question: str
    relevant_ids: list[str] = Field(default_factory=list)
    """人工标注的相关文档/块 id。检索评估的分母。"""
    note: str | None = None

    @model_validator(mode="after")
    def _check_relevant(self) -> "EvalCase":
        if self.kind is not QuestionKind.UNANSWERABLE and not self.relevant_ids:
            raise ValueError(
                f"{self.kind.value} 类问题必须标注 relevant_ids，否则无法计算召回指标"
            )
        return self


class EvalDataset(BaseSchema):
    dataset_id: str
    description: str | None = None
    cases: list[EvalCase]

    @model_validator(mode="after")
    def _check_unique(self) -> "EvalDataset":
        ids = [case.case_id for case in self.cases]
        if len(ids) != len(set(ids)):
            raise ValueError("case_id 不得重复")
        return self

    def kind_counts(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for case in self.cases:
            counts[case.kind.value] = counts.get(case.kind.value, 0) + 1
        return counts

    def to_json(self, path: Path | str) -> None:
        Path(path).write_text(
            json.dumps(self.model_dump(mode="json"), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    @classmethod
    def from_json(cls, path: Path | str) -> "EvalDataset":
        payload: dict[str, Any] = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.model_validate(payload)


__all__ = ["EvalCase", "EvalDataset", "QuestionKind"]
