"""本地问答命令行（M8）。

对已经入库的知识库提问，输出带引用的回答。与 ``demo`` 的分工：

- ``demo``：联网全链路（M2 检索 → M4 去重 → M3 下载 → M5 入库 → M6 召回）
- ``ask``：**不联网**，只在现有库上跑 M6 召回 + M8 生成

分开是因为两件事的失败原因完全不同：``demo`` 失败多半是上游不可用，
``ask`` 失败则要么是库没有相关内容，要么是模型配置问题。混在一个命令里，
排查时第一件事就是猜是哪种。

用法：
    python -m paper_evidence_qa.ask "chunk size 如何影响检索质量" --mode hybrid
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import TYPE_CHECKING

from paper_evidence_qa.env import load_dotenv
from paper_evidence_qa.ids import deterministic_id

if TYPE_CHECKING:  # pragma: no cover - 仅类型检查用
    from paper_evidence_qa.retrieval.semantic import Hit
    from paper_evidence_qa.schemas import Evidence

DEFAULT_DB = Path("data/kb.sqlite3")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="本地知识库证据问答：召回 → 生成 → 校验引用 → 落库"
    )
    parser.add_argument("question", help="要问的问题")
    parser.add_argument("--db", type=Path, default=DEFAULT_DB, help="SQLite 路径")
    parser.add_argument(
        "--mode", choices=("semantic", "hybrid"), default="hybrid",
        help="召回模式：semantic=纯向量，hybrid=BGE-M3 + BM25 经 RRF 融合",
    )
    parser.add_argument("--k", type=int, default=8, help="召回条数，也是送进 prompt 的块数上限")
    parser.add_argument(
        "--max-chars", type=int, default=12000,
        help="证据区字符预算；超出的块从尾部丢弃，不截断单块",
    )
    parser.add_argument("--kb-version", default=None, help="指定知识库版本，默认取最新")
    parser.add_argument("--no-save", action="store_true", help="不把本次问答写入 answers 表")
    parser.add_argument("--show-evidence", action="store_true", help="额外打印证据原文片段")
    parser.add_argument(
        "--hyde", action="store_true",
        help="开启 HyDE：先用生成模型写一段假设性的论文段落，再用它做向量召回（多一次模型调用）",
    )
    args = parser.parse_args(argv)

    # 入口层才读 .env：核心模块仍只认环境变量，否则"密钥从哪来"不可解释。
    # 与 agent/cli.py 保持一致，否则两个命令一个能跑一个报缺密钥。
    load_dotenv()

    if not args.db.exists():
        print(f"找不到知识库：{args.db}\n先跑一次入库：python -m paper_evidence_qa.ingest.cli <pdf> --db {args.db}", file=sys.stderr)
        return 2

    from paper_evidence_qa.generation import DeepSeekChat
    from paper_evidence_qa.generation.service import AnswerGenerator
    from paper_evidence_qa.storage.answer_store import AnswerStore
    from paper_evidence_qa.storage.identity_store import IdentityStore
    from paper_evidence_qa.storage.kb_store import KBStore

    try:
        chat = DeepSeekChat()
    except ValueError as exc:
        print(f"[模型] {exc}", file=sys.stderr)
        return 2

    from paper_evidence_qa.retrieval import BGEM3Embedder, Retriever, index_chunks
    from paper_evidence_qa.storage.vector_store import VectorStore

    store, vector_store = KBStore(args.db), VectorStore(args.db)
    identity, answers = IdentityStore(args.db), AnswerStore(args.db)
    try:
        kb_version = args.kb_version or _latest_version(store)
        if kb_version is None:
            print("知识库还是空的，先入库几篇论文", file=sys.stderr)
            return 2

        _, chunks = store.load_kb(kb_version)
        embedder = BGEM3Embedder()
        report = index_chunks(vector_store, embedder, chunks, kb_store=store)
        if not report.is_noop:
            print(f"[向量] {kb_version} 新编码 {report.embedded} 块（模型 {report.model_name}）")

        from paper_evidence_qa.retrieval import HyDEExpander

        hypothesis: list[str] = []
        retriever = Retriever(
            store, vector_store, kb_version,
            embedder=embedder, metadata_store=identity,
            hyde=HyDEExpander(chat) if args.hyde else None,
        )
        if args.hyde:
            print("[HyDE] 用生成模型写假设段落 …")
        hits = retriever.retrieve(
            args.question,
            mode=args.mode,
            k=args.k,
            use_hyde=args.hyde,
            on_hypothesis=hypothesis.append,
        )
        if hypothesis:
            print(f"[HyDE] 假设段落：{hypothesis[0][:160]}")
        print(f"[召回] mode={args.mode} k={args.k} 命中 {len(hits)} 段 · 版本 {kb_version}")

        result = AnswerGenerator(chat, max_chars=args.max_chars).answer(
            args.question, hits
        )
        _print_result(result, show_evidence=args.show_evidence)

        if not args.no_save:
            answer_id = answers.save(result, kb_version=kb_version, mode=args.mode)
            print(f"[落库] {answer_id}")
        return 0
    finally:
        answers.close()
        identity.close()
        vector_store.close()
        store.close()
        chat.close()


def _latest_version(store) -> str | None:  # noqa: ANN001
    versions = store.list_kb_versions()
    return versions[-1] if versions else None


def _print_result(result, *, show_evidence: bool) -> None:
    answer = result.answer
    tokens = (
        f"输入 {result.prompt_tokens} / 输出 {result.completion_tokens} tokens"
        if result.prompt_tokens or result.completion_tokens
        else "未记录用量"
    )
    print(f"[模型] {result.model or '未调用'} · {tokens}")

    if answer.refused:
        print(f"\n[拒答] {answer.refusal_reason}")
        _print_diagnostics(result)
        return

    labels = _citation_labels(result)
    number_of = {evidence.evidence_id: number for number, (evidence, _) in labels.items()}

    print(f"\n[回答] {answer.summary}")
    for claim in answer.claims:
        marks = "".join(
            f"[{number_of[i]}]" for i in claim.evidence_ids if i in number_of
        )
        print(f"  · {claim.text} {marks}".rstrip())

    for conflict in answer.conflicts:
        refs = "".join(
            f"[{number_of[i]}]" for i in conflict.evidence_ids if i in number_of
        )
        print(f"  [冲突] {conflict.description} {refs}".rstrip())

    print("\n[引用]")
    for number, (evidence, hit) in labels.items():
        print(f"  [{number}] {hit.citation_label}")
        if show_evidence:
            snippet = " ".join(evidence.quote.split())[:120]
            print(f"       {snippet}")

    _print_diagnostics(result)


def _citation_labels(result) -> dict[int, tuple[Evidence, Hit]]:
    """编号 → (证据, 命中的块)。

    编号按 ``used_hits`` 的顺序给，也就是**模型看到的编号**。正文里的 ``[1]``
    与引用列表里的 ``[1]`` 因此指的是同一段，读者不会串号。
    """
    by_evidence = {item.evidence_id: item for item in result.evidence}
    labels: dict[int, tuple[Evidence, Hit]] = {}
    for number, hit in enumerate(result.used_hits, start=1):
        evidence = by_evidence.get(deterministic_id("evd", hit.chunk_id))
        if evidence is not None:
            labels[number] = (evidence, hit)
    return labels


def _print_diagnostics(result) -> None:
    diag = result.diagnostics
    parts: list[str] = []
    if diag.out_of_range:
        parts.append("越界编号 " + "、".join(str(n) for n in diag.out_of_range))
    if diag.dropped_claims:
        parts.append(f"丢弃无引用断言 {diag.dropped_claims} 条")
    if diag.skipped_items:
        parts.append(f"跳过结构损坏条目 {diag.skipped_items} 条")
    if diag.had_markdown_fence:
        parts.append("模型用了代码围栏")
    if diag.unused_hits:
        parts.append(f"{diag.unused_hits} 段召回未被引用")
    if parts:
        print("\n[诊断] " + "；".join(parts))


if __name__ == "__main__":
    raise SystemExit(main())
