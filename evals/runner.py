"""评估执行器（M11）：检索评估 + chunk size 对照实验。

runner 只依赖一个极小的协议——"给查询，返回排序后的 id 列表"。真实检索器
（M6 Retriever）今天不直接满足它，写一层薄适配即可；测试用假检索器，让评估
流程本身零网络、零模型、可回归。

这层刻意不碰：模型调用、拒答判定、引用校验——那些属于"回答质量"，需要在
真实 DeepSeek 上跑，不能进日常回归。这里专注可复现的**检索排序**指标。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol

from evals.dataset import EvalDataset, QuestionKind
from evals.metrics import (
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
    summarize_ranking,
)


class RetrievalProtocol(Protocol):
    def retrieve_ids(self, query: str, *, k: int) -> list[str]:
        """返回按相关度降序排列的 id（chunk_id 或 paper_id）。"""
        ...


@dataclass
class EvalReport:
    dataset_id: str
    k: int
    aggregate: dict[str, float]
    per_case: list[dict[str, Any]] = field(default_factory=list)


def evaluate_retrieval(
    retriever: RetrievalProtocol, dataset: EvalDataset, *, k: int
) -> EvalReport:
    """对数据集里每一题跑检索，汇总排序指标。

    只评"有相关标注"的题（answerable / needs_online / multi_hop）；
    unanswerable 题没有分母，跳过检索指标，但在 per_case 里留一行说明。
    """
    if k < 1:
        raise ValueError(f"k 必须 ≥ 1，收到 {k}")

    scored_pairs: list[tuple[list[str], set[str]]] = []
    per_case: list[dict[str, Any]] = []
    for case in dataset.cases:
        if case.kind is QuestionKind.UNANSWERABLE or not case.relevant_ids:
            per_case.append(
                {"case_id": case.case_id, "question": case.question, "scored": False}
            )
            continue
        ranked = retriever.retrieve_ids(case.question, k=k)
        relevant = set(case.relevant_ids)
        scored_pairs.append((ranked, relevant))
        per_case.append(
            {
                "case_id": case.case_id,
                "question": case.question,
                "scored": True,
                "ranked": ranked,
                "relevant": sorted(relevant),
                "recall": recall_at_k(ranked, relevant, k),
                "precision": precision_at_k(ranked, relevant, k),
                "ndcg": ndcg_at_k(ranked, relevant, k),
                "mrr": reciprocal_rank(ranked, relevant),
            }
        )

    return EvalReport(
        dataset_id=dataset.dataset_id,
        k=k,
        aggregate=summarize_ranking(scored_pairs, k),
        per_case=per_case,
    )


def compare_chunk_sizes(
    retrievers: dict[int, RetrievalProtocol],
    dataset: EvalDataset,
    *,
    k: int,
) -> list[dict[str, Any]]:
    """chunk size 对照实验的编排：同一数据集、同一 K，跑多个配置并排序。

    每个配置是一个已绑定的检索器（绑定了那个 chunk size 对应的 kb_version）。
    返回按 ``recall@k`` 降序的列表——这是课题要回答的核心问题的直接产出：
    "哪个 chunk size 检索质量最好"。
    """
    rows: list[dict[str, Any]] = []
    for chunk_size, retriever in retrievers.items():
        report = evaluate_retrieval(retriever, dataset, k=k)
        rows.append(
            {
                "chunk_size": chunk_size,
                "dataset_id": report.dataset_id,
                "k": k,
                "metrics": report.aggregate,
            }
        )
    rows.sort(key=lambda row: row["metrics"][f"recall@{k}"], reverse=True)
    return rows


__all__ = [
    "EvalReport",
    "RetrievalProtocol",
    "compare_chunk_sizes",
    "evaluate_retrieval",
]
