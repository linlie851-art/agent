"""M11 问题集 schema 测试。

问题集必须版本化、可校验。四类问题各自带"相关文档 id"标注——检索评估的
分母就来自这里，没有标注就无法算 recall，只能凭感觉说"好像找对了"。
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from evals.dataset import EvalCase, EvalDataset, QuestionKind


def make_case(**kw) -> EvalCase:  # noqa: ANN003, ANN201
    base = dict(
        case_id="c001",
        kind=QuestionKind.ANSWERABLE,
        question="chunk size 如何影响检索质量",
        relevant_ids=["ppr_aaa", "ppr_bbb"],
    )
    base.update(kw)
    return EvalCase(**base)


class TestEvalCase:
    def test_related_ids_required_for_retrieval_kinds(self) -> None:
        """检索类问题必须有相关文档标注，否则 recall 无从算起。"""
        with pytest.raises(ValidationError):
            make_case(relevant_ids=[])

    def test_unanswerable_needs_no_relevant_ids(self) -> None:
        case = make_case(kind=QuestionKind.UNANSWERABLE, relevant_ids=[])
        assert case.relevant_ids == []

    def test_kinds(self) -> None:
        assert {k.value for k in QuestionKind} == {
            "answerable", "needs_online", "unanswerable", "multi_hop"
        }


class TestEvalDataset:
    def test_round_trip_json(self, tmp_path: Path) -> None:
        ds = EvalDataset(
            dataset_id="eval_v1",
            description="固定脱敏样例集",
            cases=[make_case(), make_case(case_id="c002", kind=QuestionKind.MULTI_HOP)],
        )
        path = tmp_path / "set.json"
        ds.to_json(path)
        loaded = EvalDataset.from_json(path)
        assert loaded.dataset_id == "eval_v1"
        assert len(loaded.cases) == 2

    def test_duplicate_case_id_rejected(self) -> None:
        with pytest.raises(ValidationError):
            EvalDataset(
                dataset_id="eval_v1",
                cases=[make_case(), make_case()],
            )

    def test_kind_counts(self) -> None:
        ds = EvalDataset(
            dataset_id="eval_v1",
            cases=[
                make_case(),
                make_case(case_id="c002", kind=QuestionKind.MULTI_HOP),
                make_case(case_id="c003", kind=QuestionKind.UNANSWERABLE, relevant_ids=[]),
            ],
        )
        counts = ds.kind_counts()
        assert counts["answerable"] == 1
        assert counts["multi_hop"] == 1
        assert counts["unanswerable"] == 1
