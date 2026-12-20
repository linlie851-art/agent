"""评估命令行（M11）。

用法：
    python -m evals.cli --dataset fixtures/eval_set_v1.json --kb-version kb_xxx --k 5
    python -m evals.cli --dataset ... --chunk-sizes 256,512,1200 --k 5   # 对照实验

只在真实库上跑检索排序指标，不调 LLM、不联网——评估流程本身可复现。
"回答质量"类指标（引用准确率、拒答准确率）需在生成模型上另做，不进这个命令。

依赖注入：``run_evaluation`` 接受一个 RetrievalProtocol，测试用假检索器，
CLI 用 RetrieverAdapter 包真实 M6 Retriever。这样评估逻辑与重模型解耦。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from evals.adapter import RetrieverAdapter
from evals.dataset import EvalDataset
from evals.runner import RetrievalProtocol, compare_chunk_sizes, evaluate_retrieval


def run_evaluation(
    retriever: RetrievalProtocol,
    dataset: EvalDataset,
    *,
    k: int = 5,
) -> dict[str, Any]:
    """跑一次检索评估，返回可直接落 JSON 的结构化结果。"""
    report = evaluate_retrieval(retriever, dataset, k=k)
    return {
        "dataset_id": report.dataset_id,
        "k": report.k,
        "aggregate": report.aggregate,
        "per_case": report.per_case,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="M11 检索评估（离线、不调模型）")
    parser.add_argument("--dataset", type=Path, default=Path("fixtures/eval_set_v1.json"))
    parser.add_argument("--db", type=Path, default=Path("data/kb.sqlite3"))
    parser.add_argument("--kb-version", default=None, help="默认取最新版")
    parser.add_argument("--mode", choices=("semantic", "hybrid"), default="hybrid")
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--chunk-sizes", default=None, help="逗号分隔，做对照实验")
    parser.add_argument(
        "--hyde", action="store_true",
        help="开启 HyDE 检索（每题多一次生成模型调用；需配置 DEEPSEEK_API_KEY）",
    )
    parser.add_argument("--out", type=Path, default=None, help="报告输出路径")
    args = parser.parse_args(argv)

    if not args.dataset.exists():
        print(f"找不到评估集：{args.dataset}", file=sys.stderr)
        return 2
    dataset = EvalDataset.from_json(args.dataset)

    # 对照实验：每个 chunk size 一个检索器（各自绑定自己的 kb_version）
    if args.chunk_sizes:
        from paper_evidence_qa.retrieval import BGEM3Embedder, Retriever
        from paper_evidence_qa.storage.identity_store import IdentityStore
        from paper_evidence_qa.storage.kb_store import KBStore
        from paper_evidence_qa.storage.vector_store import VectorStore

        sizes = [int(s.strip()) for s in args.chunk_sizes.split(",") if s.strip()]
        retrievers: dict[int, RetrievalProtocol] = {}
        with_emb = BGEM3Embedder()
        expander = _build_hyde_expander() if args.hyde else None
        for size in sizes:
            version = _version_for_chunk_size(args.db, size)
            if version is None:
                print(f"库里没有 chunk_size={size} 的版本，跳过", file=sys.stderr)
                continue
            retrievers[size] = RetrieverAdapter(
                Retriever(
                    KBStore(args.db), VectorStore(args.db), version,
                    embedder=with_emb, metadata_store=IdentityStore(args.db),
                    hyde=expander,
                ),
                mode=args.mode,
                use_hyde=args.hyde,
            )
        result: Any = compare_chunk_sizes(retrievers, dataset, k=args.k)
    else:
        result = run_evaluation(
            _build_retriever(args, dataset), dataset, k=args.k
        )

    output = json.dumps(result, ensure_ascii=False, indent=2)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(output, encoding="utf-8")
        print(f"评估报告已写入 {args.out}")
    else:
        print(output)
    return 0


def _build_retriever(args: argparse.Namespace, dataset: EvalDataset) -> RetrievalProtocol:
    from paper_evidence_qa.retrieval import BGEM3Embedder, Retriever
    from paper_evidence_qa.storage.identity_store import IdentityStore
    from paper_evidence_qa.storage.kb_store import KBStore
    from paper_evidence_qa.storage.vector_store import VectorStore

    store = KBStore(args.db)
    version = args.kb_version or (store.list_kb_versions() or [None])[-1]
    if version is None:
        raise ValueError("知识库为空，先入库")
    expander = _build_hyde_expander() if args.hyde else None
    return RetrieverAdapter(
        Retriever(
            store, VectorStore(args.db), version,
            embedder=BGEM3Embedder(), metadata_store=IdentityStore(args.db),
            hyde=expander,
        ),
        mode=args.mode,
        use_hyde=args.hyde,
    )


def _build_hyde_expander():  # noqa: ANN202
    """按需构造 HyDE 改写器；缺密钥时明确报错（不静默退回普通检索）。"""
    from paper_evidence_qa.generation import DeepSeekChat
    from paper_evidence_qa.retrieval.hyde import HyDEExpander

    return HyDEExpander(DeepSeekChat())


def _version_for_chunk_size(db: Path, chunk_size: int) -> str | None:
    import sqlite3

    conn = sqlite3.connect(str(db))
    try:
        row = conn.execute(
            "SELECT kb_version FROM kb_versions WHERE chunk_size = ? "
            "ORDER BY built_at DESC LIMIT 1",
            (chunk_size,),
        ).fetchone()
        return row[0] if row else None
    finally:
        conn.close()


if __name__ == "__main__":
    raise SystemExit(main())
