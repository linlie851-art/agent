"""评估 CLI 的离线测试：不加载 BGE-M3、不联网。"""

from __future__ import annotations

from pathlib import Path

from evals.cli import run_evaluation
from evals.dataset import EvalDataset


class FakeRetriever:
    def retrieve_ids(self, query: str, *, k: int) -> list[str]:
        return ["a", "b"][:k]


def test_run_evaluation_end_to_end(tmp_path: Path) -> None:
    ds = EvalDataset.from_json(Path("fixtures/eval_set_v1.json"))
    result = run_evaluation(FakeRetriever(), ds, k=5)
    assert result["dataset_id"] == "eval_set_v1"
    assert "recall@5" in result["aggregate"]
    assert len(result["per_case"]) == len(ds.cases)


def test_example_dataset_loads() -> None:
    ds = EvalDataset.from_json(Path("fixtures/eval_set_v1.json"))
    assert ds.dataset_id == "eval_set_v1"
    assert ds.kind_counts()["unanswerable"] >= 1
