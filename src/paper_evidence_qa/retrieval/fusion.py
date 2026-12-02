"""RRF 融合（M6-4）：两路召回的名次合并。

**为什么不能直接加分数。** 两路的分数不在同一个坐标系里：余弦是 [0,1] 的相似度，
BM25 是无上界的词频统计（同一条命中可以到 3、5、12）。直接相加等于让 BM25
单方面支配结果，而且每换一次语料、这个失衡比例都会变。

RRF 只做一件事：``score(d) = Σ_routes w / (k + rank)``。它有三条恰好对本课题重要的性质：

1. **免疫量纲**：只看名次，不看你这一路打出来的分是多少；
2. **不需要标定**：没有归一化参数要调，``k=60`` 是文献默认值，换语料不用重调；
3. **奖励"两路都认可"**：一路第 1 + 另一路第 2（1/61 + 1/62）胜过单路第 1（1/61）——
   这正是混合检索想要的：语义和字面同时认为相关的块，比只有一路认为相关的更可信。

``weights`` 留给实验用（比如"语义 2 : 词法 1"），默认等权。
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace

from paper_evidence_qa.retrieval.semantic import Hit

DEFAULT_RRF_K = 60
"""平滑常数。越小越放大头部名次的优势；60 是 Cormack 等人的原始默认值。"""


def rrf_fuse(
    rankings: Mapping[str, Sequence[Hit]],
    *,
    k: int = DEFAULT_RRF_K,
    weights: Mapping[str, float] | None = None,
    top_n: int | None = None,
) -> list[Hit]:
    """把多路排名融合成一条。``rankings`` 的键是路名（``semantic`` / ``bm25``）。

    名次一律按**传入列表的先后**计算（``enumerate`` 从 1 开始），不读 ``Hit.rank``——
    调用方可能传进来一个已截断或已重排的列表，信字段不如信顺序。
    """
    if k < 0:
        raise ValueError("RRF 的 k 不能为负")
    if top_n is not None and top_n < 0:
        raise ValueError("top_n 不能为负")
    known = set(rankings)
    unknown = set(weights or {}) - known
    if unknown:
        raise ValueError(
            f"权重里出现了未知的召回路 {sorted(unknown)}，可选：{sorted(known)}"
            "——写错键名必须报错，静默忽略等于实验参数失效"
        )

    scores: dict[str, float] = {}
    payload: dict[str, Hit] = {}
    route_ranks: dict[str, dict[str, int]] = {}
    for route, hits in rankings.items():
        weight = float((weights or {}).get(route, 1.0))
        if weight < 0:
            raise ValueError(f"召回路 {route} 的权重不能为负")
        if weight == 0:
            # 权重 0 = 关掉这一路。不记录它的名次，否则 routes 里会留下一条
            # "参与了但一分没出"的痕迹，诊断时看不出到底谁在起作用。
            continue
        seen: set[str] = set()
        for position, hit in enumerate(hits, start=1):
            if hit.chunk_id in seen:  # 同一路里重复出现只算第一次
                continue
            seen.add(hit.chunk_id)
            payload.setdefault(hit.chunk_id, hit)
            route_ranks.setdefault(hit.chunk_id, {})[route] = position
            scores[hit.chunk_id] = scores.get(hit.chunk_id, 0.0) + weight / (
                k + position
            )

    ordered = sorted(scores.items(), key=lambda item: (-item[1], item[0]))
    ordered = [(chunk_id, score) for chunk_id, score in ordered if score > 0]
    if top_n is not None:
        ordered = ordered[:top_n]

    return [
        replace(
            payload[chunk_id],
            score=score,
            rank=rank,
            routes=tuple(sorted(route_ranks[chunk_id])),
            route_ranks=tuple(sorted(route_ranks[chunk_id].items())),
        )
        for rank, (chunk_id, score) in enumerate(ordered, start=1)
    ]


__all__ = ["DEFAULT_RRF_K", "rrf_fuse"]
