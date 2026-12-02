"""M6-4 RRF 融合测试。

RRF（Reciprocal Rank Fusion）只做一件事：**把两路名次换算成分数再相加**。

为什么不能直接加分数——两路的分数不在同一个坐标系里：
余弦是 [0,1] 的相似度，BM25 是 [0,∞) 的词频统计（M6-3 实测同一条命中可以 > 1）。
直接相加等于让 BM25 单方面支配结果。RRF 只看名次：``Σ 1/(k + rank)``，
天然免疫量纲问题，且不需要标定任何归一化参数——这是它比"分数加权"更可靠的原因。

这里的测试全部围绕三件事：公式正确、顺序确定、缺路不崩。
"""

from __future__ import annotations

import pytest

from paper_evidence_qa.retrieval.fusion import DEFAULT_RRF_K, rrf_fuse
from paper_evidence_qa.retrieval.semantic import Hit


def _hit(chunk_id: str, rank: int, *, route: str, score: float = 1.0) -> Hit:
    numeric = int(chunk_id, 16) if all(c in "0123456789abcdef" for c in chunk_id) else 0
    return Hit(
        chunk_id=chunk_id,
        paper_id="ppr_0000000000000001",
        score=score,
        rank=rank,
        chunk_index=numeric,
        page_from=1,
        page_to=1,
        text=f"{chunk_id} 的正文",
        routes=(route,),
        route_ranks=((route, rank),),
    )


def _ranking(prefix: str, ids: list[str], *, score: float = 1.0) -> list[Hit]:
    return [_hit(cid, i + 1, route=prefix, score=score) for i, cid in enumerate(ids)]


class TestFormula:
    def test_single_route_score_is_reciprocal_rank(self) -> None:
        fused = rrf_fuse({"semantic": _ranking("semantic", ["a", "b"])}, k=60)

        assert fused[0].score == pytest.approx(1 / 61)
        assert fused[1].score == pytest.approx(1 / 62)

    def test_default_k_is_60(self) -> None:
        fused = rrf_fuse({"semantic": _ranking("semantic", ["a"])})
        assert DEFAULT_RRF_K == 60
        assert fused[0].score == pytest.approx(1 / 61)

    def test_doc_in_both_routes_sums_contributions(self) -> None:
        fused = rrf_fuse(
            {
                "semantic": _ranking("semantic", ["a", "b"]),
                "bm25": _ranking("bm25", ["a", "b"]),
            },
            k=60,
        )

        assert fused[0].chunk_id == "a"
        assert fused[0].score == pytest.approx(2 / 61)

    def test_agreement_across_routes_beats_single_route_top(self) -> None:
        # b 在语义路第 2、BM25 第 2；a 只在语义路第 1。RRF 要让"两路都认可"的上浮
        fused = rrf_fuse(
            {
                "semantic": _ranking("semantic", ["a", "b"]),
                "bm25": _ranking("bm25", ["c", "b"]),
            },
            k=60,
        )

        assert [h.chunk_id for h in fused] == ["b", "a", "c"]
        assert fused[0].score > fused[1].score

    def test_k_zero_uses_plain_reciprocal(self) -> None:
        fused = rrf_fuse({"semantic": _ranking("semantic", ["a", "b"])}, k=0)
        assert fused[0].score == pytest.approx(1.0)
        assert fused[1].score == pytest.approx(0.5)

    def test_negative_k_rejected(self) -> None:
        with pytest.raises(ValueError):
            rrf_fuse({"semantic": _ranking("semantic", ["a"])}, k=-1)

    def test_smaller_k_sharpens_top_rank_advantage(self) -> None:
        ranking = _ranking("semantic", ["a", "b"])
        tight = rrf_fuse({"semantic": ranking}, k=1)
        loose = rrf_fuse({"semantic": ranking}, k=60)
        assert (tight[0].score - tight[1].score) > (loose[0].score - loose[1].score)


class TestWeights:
    def test_weight_scales_contribution(self) -> None:
        fused = rrf_fuse(
            {
                "semantic": _ranking("semantic", ["a"]),
                "bm25": _ranking("bm25", ["b"]),
            },
            k=60,
            weights={"semantic": 2.0},
        )

        assert fused[0].chunk_id == "a"
        assert fused[0].score == pytest.approx(2 / 61)
        assert fused[1].score == pytest.approx(1 / 61)

    def test_unknown_weight_key_rejected(self) -> None:
        # 权重键写错（比如写成 "bm-25"）必须报错，静默忽略等于实验参数失效
        with pytest.raises(ValueError):
            rrf_fuse({"semantic": _ranking("semantic", ["a"])}, weights={"bm25": 2.0})

    def test_zero_weight_drops_route_only_hits(self) -> None:
        fused = rrf_fuse(
            {
                "semantic": _ranking("semantic", ["a"]),
                "bm25": _ranking("bm25", ["b"]),
            },
            weights={"bm25": 0.0},
        )

        assert [h.chunk_id for h in fused] == ["a"]


class TestContract:
    def test_empty_rankings_returns_empty(self) -> None:
        assert rrf_fuse({}) == []
        assert rrf_fuse({"semantic": [], "bm25": []}) == []

    def test_missing_route_does_not_crash(self) -> None:
        fused = rrf_fuse({"semantic": [], "bm25": _ranking("bm25", ["a"])})
        assert [h.chunk_id for h in fused] == ["a"]
        assert fused[0].routes == ("bm25",)

    def test_top_n_truncates_and_renumbers(self) -> None:
        fused = rrf_fuse(
            {"semantic": _ranking("semantic", ["a", "b", "c", "d"])}, top_n=2
        )

        assert [h.chunk_id for h in fused] == ["a", "b"]
        assert [h.rank for h in fused] == [1, 2]

    def test_routes_and_route_ranks_recorded(self) -> None:
        fused = rrf_fuse(
            {
                "semantic": _ranking("semantic", ["a", "b"]),
                "bm25": _ranking("bm25", ["b"]),
            }
        )

        by_id = {h.chunk_id: h for h in fused}
        assert by_id["a"].routes == ("semantic",)
        assert by_id["b"].routes == ("bm25", "semantic")
        assert dict(by_id["b"].route_ranks) == {"semantic": 2, "bm25": 1}

    def test_payload_comes_from_first_seen_route(self) -> None:
        fused = rrf_fuse({"bm25": _ranking("bm25", ["a"])})
        assert fused[0].text == "a 的正文"
        assert fused[0].paper_id == "ppr_0000000000000001"

    def test_duplicate_within_one_route_counted_once(self) -> None:
        duplicated = [_hit("a", 1, route="semantic"), _hit("a", 2, route="semantic")]

        fused = rrf_fuse({"semantic": duplicated}, k=60)

        assert len(fused) == 1
        assert fused[0].score == pytest.approx(1 / 61)

    def test_ties_broken_by_chunk_id(self) -> None:
        fused = rrf_fuse({"semantic": _ranking("semantic", ["c", "a", "b"])}, k=0)
        # k=0 时 rank 1/2/3 分数不同，构造同分：两路各给一个第 1
        tied = rrf_fuse(
            {
                "semantic": _ranking("semantic", ["c"]),
                "bm25": _ranking("bm25", ["a"]),
            },
            k=60,
        )
        assert [h.chunk_id for h in tied] == ["a", "c"]
        assert [h.chunk_id for h in fused] == ["c", "a", "b"]

    def test_repeated_calls_identical(self) -> None:
        rankings = {
            "semantic": _ranking("semantic", ["a", "b", "c"]),
            "bm25": _ranking("bm25", ["c", "a"]),
        }

        first = rrf_fuse(rankings, top_n=3)
        second = rrf_fuse(rankings, top_n=3)

        assert [(h.chunk_id, h.score) for h in first] == [
            (h.chunk_id, h.score) for h in second
        ]
