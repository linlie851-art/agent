"""检索评估指标（M11）。纯函数，不依赖网络、模型或真实库。

所有指标都接受两个东西：一个**有序的 id 列表**（检索结果，按相关度降序）和
一个**相关 id 集合**（人工标注的"哪些算对"）。只按 id 比较，不关心 id 具体是
chunk 还是 paper——同一组函数既能评 M6 的块召回，也能评 M2 的文献召回。

为什么自己写而不引库：这些公式就几行，引一个评估包要新增依赖、还要处理它对
id 类型的假设。自己写才能把"分母为 0 时算 0"这种口径固定下来，写进论文。
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from math import log2


def _check_k(k: int) -> None:
    if k < 1:
        raise ValueError(f"k 必须 ≥ 1，收到 {k}")


def recall_at_k(ranked: Sequence[str], relevant: set[str], k: int) -> float:
    """Top-K 里命中了多少比例的相关项。分母是相关项总数。"""
    _check_k(k)
    if not relevant:
        return 0.0
    top = set(ranked[:k])
    return len(top & relevant) / len(relevant)


def precision_at_k(ranked: Sequence[str], relevant: set[str], k: int) -> float:
    """Top-K 里有多少比例是相关的。分母是 K（不足 K 项时是实际返回数）。"""
    _check_k(k)
    if k == 0 or not ranked:
        return 0.0
    top = ranked[:k]
    return sum(1 for item in top if item in relevant) / len(top)


def ndcg_at_k(ranked: Sequence[str], relevant: set[str], k: int) -> float:
    """归一化折损累计增益。二值相关性：命中=1，否则=0。

    IDCG 用"最理想排序"（所有相关项排最前）算，因此满分恒为 1。
    """
    _check_k(k)
    if not relevant:
        return 0.0
    top = ranked[:k]
    dcg = sum(
        (1.0 / log2(position + 2))  # position 从 0 起，第 1 名 discount = log2(2)=1
        for position, item in enumerate(top)
        if item in relevant
    )
    ideal_hits = min(len(relevant), k)
    idcg = sum(1.0 / log2(position + 2) for position in range(ideal_hits))
    return dcg / idcg if idcg else 0.0


def reciprocal_rank(ranked: Sequence[str], relevant: set[str]) -> float:
    """第一个命中项的名次倒数；没命中为 0。"""
    for position, item in enumerate(ranked, start=1):
        if item in relevant:
            return 1.0 / position
    return 0.0


def mean_reciprocal_rank(ranked: Sequence[str], relevant: set[str]) -> float:
    """单个查询的 MRR 就是它的倒数排名。保留函数名为跟批量口径一致。"""
    return reciprocal_rank(ranked, relevant)


def hit_rate_at_k(ranked: Sequence[str], relevant: set[str], k: int) -> float:
    """Top-K 里是否至少命中一个相关项（命中=1，否则=0）。"""
    _check_k(k)
    return 1.0 if (set(ranked[:k]) & relevant) else 0.0


def summarize_ranking(
    queries: Iterable[tuple[Sequence[str], set[str]]], k: int
) -> dict[str, float]:
    """对一组 (排序结果, 相关集合) 求各指标均值。空集返回全 0。"""
    _check_k(k)
    pairs = list(queries)
    if not pairs:
        return {
            f"recall@{k}": 0.0,
            f"precision@{k}": 0.0,
            f"ndcg@{k}": 0.0,
            f"hit_rate@{k}": 0.0,
            "mrr": 0.0,
        }
    count = len(pairs)
    return {
        f"recall@{k}": sum(recall_at_k(r, rel, k) for r, rel in pairs) / count,
        f"precision@{k}": sum(precision_at_k(r, rel, k) for r, rel in pairs) / count,
        f"ndcg@{k}": sum(ndcg_at_k(r, rel, k) for r, rel in pairs) / count,
        f"hit_rate@{k}": sum(hit_rate_at_k(r, rel, k) for r, rel in pairs) / count,
        "mrr": sum(reciprocal_rank(r, rel) for r, rel in pairs) / count,
    }


__all__ = [
    "hit_rate_at_k",
    "mean_reciprocal_rank",
    "ndcg_at_k",
    "precision_at_k",
    "recall_at_k",
    "reciprocal_rank",
    "summarize_ranking",
]
