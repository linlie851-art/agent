"""M11 检索指标测试。

指标全是纯函数——给定"排序结果 + 相关集合"就能算，不依赖网络、模型或真实库。
这样它们能进回归集，也能在 chunk size 对照实验里反复调用。
"""

from __future__ import annotations

import pytest

from evals.metrics import (
    hit_rate_at_k,
    mean_reciprocal_rank,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    summarize_ranking,
)


class TestRecallAtK:
    def test_all_relevant_in_top_k(self) -> None:
        assert recall_at_k(["a", "b", "c", "d"], {"a", "b"}, k=4) == 1.0

    def test_partial(self) -> None:
        assert recall_at_k(["a", "x", "b", "y"], {"a", "b", "c"}, k=4) == pytest.approx(2 / 3)

    def test_beyond_k_not_counted(self) -> None:
        assert recall_at_k(["x", "y", "a"], {"a"}, k=2) == 0.0

    def test_no_relevant_is_zero(self) -> None:
        assert recall_at_k(["a", "b"], set(), k=5) == 0.0

    def test_k_must_be_positive(self) -> None:
        with pytest.raises(ValueError):
            recall_at_k(["a"], {"a"}, k=0)


class TestPrecisionAtK:
    def test_precision(self) -> None:
        assert precision_at_k(["a", "x", "b"], {"a", "b"}, k=3) == pytest.approx(2 / 3)

    def test_empty_ranking(self) -> None:
        assert precision_at_k([], {"a"}, k=3) == 0.0


class TestNdcgAtK:
    def test_perfect_ranking_is_one(self) -> None:
        assert ndcg_at_k(["a", "b", "c"], {"a", "b", "c"}, k=3) == pytest.approx(1.0)

    def test_relevant_buried_lower_is_less(self) -> None:
        perfect = ndcg_at_k(["a", "b", "x", "x"], {"a", "b"}, k=4)
        buried = ndcg_at_k(["x", "x", "a", "b"], {"a", "b"}, k=4)
        assert perfect > buried

    def test_no_relevant_is_zero(self) -> None:
        assert ndcg_at_k(["x", "y"], {"a"}, k=2) == 0.0


class TestMrrAndHitRate:
    def test_mrr_first_position(self) -> None:
        assert mean_reciprocal_rank(["a", "b"], {"a"}) == 1.0

    def test_mrr_second_position(self) -> None:
        assert mean_reciprocal_rank(["x", "a"], {"a"}) == 0.5

    def test_mrr_no_hit(self) -> None:
        assert mean_reciprocal_rank(["x", "y"], {"a"}) == 0.0

    def test_hit_rate(self) -> None:
        assert hit_rate_at_k(["x", "a"], {"a"}, k=2) == 1.0
        assert hit_rate_at_k(["x", "y"], {"a"}, k=2) == 0.0


class TestSummarize:
    def test_averages_across_queries(self) -> None:
        per_query = [
            (["a", "b"], {"a"}),
            (["x", "y", "b"], {"b"}),
        ]
        s = summarize_ranking(per_query, k=2)
        assert "recall@2" in s
        assert "ndcg@2" in s
        assert "mrr" in s
        assert 0.0 <= s["recall@2"] <= 1.0

    def test_empty_queries(self) -> None:
        s = summarize_ranking([], k=5)
        assert s["recall@5"] == 0.0
