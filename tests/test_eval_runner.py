"""M11 评估执行器测试。

runner 不碰网络/模型/真实库——它只依赖一个"给问题返回排序 id"的协议。
真实检索器适配成这个协议即可；测试用假检索器，让评估流程本身可离线验证。
"""

from __future__ import annotations

import pytest

from evals.dataset import EvalCase, EvalDataset, QuestionKind
from evals.runner import (
    EvalReport,
    RetrievalProtocol,
    evaluate_retrieval,
    compare_chunk_sizes,
)


class FakeRetriever:
    """按查询返回 precomputed 的排序 id 列表。"""

    def __init__(self, table: dict[str, list[str]]) -> None:
        self._table = table

    def retrieve_ids(self, query: str, *, k: int) -> list[str]:
        return list(self._table.get(query, []))[:k]


def ds() -> EvalDataset:
    return EvalDataset(
        dataset_id="eval_v1",
        cases=[
            EvalCase(
                case_id="c1", kind=QuestionKind.ANSWERABLE,
                question="chunk size 影响", relevant_ids=["a", "b"],
            ),
            EvalCase(
                case_id="c2", kind=QuestionKind.MULTI_HOP,
                question="混合检索", relevant_ids=["c"],
            ),
            EvalCase(
                case_id="c3", kind=QuestionKind.UNANSWERABLE,
                question="领域外问题", relevant_ids=[],
            ),
        ],
    )


class TestEvaluateRetrieval:
    def test_produces_report_with_metrics(self) -> None:
        r = FakeRetriever({"chunk size 影响": ["a", "x", "b"], "混合检索": ["c"]})
        report = evaluate_retrieval(r, ds(), k=5)
        assert isinstance(report, EvalReport)
        assert "recall@5" in report.aggregate
        assert "ndcg@5" in report.aggregate
        assert len(report.per_case) == 3

    def test_unanswerable_cases_excluded_from_retrieval_metrics(self) -> None:
        """不可回答类没有相关文档，不应进入 recall 分母。"""
        r = FakeRetriever({"chunk size 影响": ["a", "b"], "混合检索": ["c"]})
        report = evaluate_retrieval(r, ds(), k=5)
        scored_ids = {row["case_id"] for row in report.per_case if row["scored"]}
        assert "c1" in scored_ids
        assert "c2" in scored_ids
        assert "c3" not in scored_ids

    def test_dataset_version_recorded(self) -> None:
        r = FakeRetriever({})
        report = evaluate_retrieval(r, ds(), k=5)
        assert report.dataset_id == "eval_v1"

    def test_k_must_be_positive(self) -> None:
        with pytest.raises(ValueError):
            evaluate_retrieval(FakeRetriever({}), ds(), k=0)


class TestCompareChunkSizes:
    def test_ranks_configs_by_recall(self) -> None:
        """对照实验：同一数据集跑两个 chunk size，按 recall@K 排序。"""
        def make_r(table: dict[str, list[str]]) -> RetrievalProtocol:
            return FakeRetriever(table)

        result = compare_chunk_sizes(
            {
                256: make_r({"chunk size 影响": ["a", "b"], "混合检索": ["c"]}),
                1200: make_r({"chunk size 影响": ["x", "a"], "混合检索": ["y"]}),
            },
            ds(),
            k=5,
        )
        assert result[0]["chunk_size"] == 256  # 256 召回更高，排前面
        assert result[0]["metrics"]["recall@5"] > result[1]["metrics"]["recall@5"]

    def test_empty_configs(self) -> None:
        assert compare_chunk_sizes({}, ds(), k=5) == []
