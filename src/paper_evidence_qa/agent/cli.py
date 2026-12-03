"""Agent 命令行入口（M9-4）。

和 ``ask.py`` 的区别：``ask`` 是**一次**检索一次作答，用来验证 M8 的引用
质量；这里是**多轮**编排，用来验证"一次查不到会不会再查"。

打印分三段：每轮轨迹（查了什么、捞到几块、耗时）→ 每轮判断（够不够、
为什么）→ 最终答案与引用。顺序照时间走，出问题时能一眼看出断在哪一步。

退出码：``0`` 答出 / ``1`` 拒答或预算耗尽 / ``2`` 配置错误（缺库、缺密钥）。
把"没答出来"和"没跑起来"分开，跑批脚本才能区分该重试还是该修配置。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from paper_evidence_qa.env import DEFAULT_DOTENV, load_dotenv

DEFAULT_DB = Path("data/kb.sqlite3")

EXIT_ANSWERED = 0
EXIT_REFUSED = 1
EXIT_CONFIG = 2


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)

    # 入口层才读 .env：核心模块仍只认环境变量，否则"密钥从哪来"不可解释。
    load_dotenv(args.env_file)

    db_path = Path(args.db)
    if not db_path.is_file():
        print(f"[错误] 找不到知识库：{db_path}", file=sys.stderr)
        return EXIT_CONFIG

    from paper_evidence_qa.agent.graph import AgentRunner
    from paper_evidence_qa.agent.state import Budget, StopReason
    from paper_evidence_qa.generation.chat import DeepSeekChat
    from paper_evidence_qa.generation.service import AnswerGenerator
    from paper_evidence_qa.retrieval import BGEM3Embedder, Retriever
    from paper_evidence_qa.storage.identity_store import IdentityStore
    from paper_evidence_qa.storage.kb_store import KBStore
    from paper_evidence_qa.storage.run_store import RunStore
    from paper_evidence_qa.storage.vector_store import VectorStore

    kb = vec = ident = runs = chat = None
    outcome = None
    try:
        # 先构造客户端：缺密钥是最常见的配置错误，不该等 BGE-M3 加载完才报。
        chat = DeepSeekChat(model=args.model)
        kb = KBStore(db_path)
        vec = VectorStore(db_path)
        ident = IdentityStore(db_path)
        runs = RunStore(db_path)

        versions = kb.list_kb_versions()
        if not versions:
            print(f"[错误] 库里没有任何知识库版本：{db_path}", file=sys.stderr)
            return EXIT_CONFIG
        version = args.kb_version or versions[-1]

        retriever = Retriever(
            kb,
            vec,
            version,
            embedder=BGEM3Embedder(model_dir=args.model_dir),
            metadata_store=ident,
        )
        runner = AgentRunner(
            retriever,
            AnswerGenerator(chat),
            mode=args.mode,
            k=args.k,
            budget=Budget(
                max_rounds=args.max_rounds,
                max_tool_calls=args.max_tool_calls,
                max_tokens=args.max_tokens,
            ),
        )

        outcome = runner.run(args.question)
        _print_trace(outcome)

        if outcome.result is not None:
            from paper_evidence_qa.ask import _print_result

            print()
            _print_result(outcome.result, show_evidence=args.show_evidence)
        else:
            print("\n[结果] 预算在第一次作答前就耗尽了，没有任何回答。")

        if not args.no_save:
            run_id = runs.save(outcome, kb_version=version, mode=args.mode)
            print(f"\n[痕迹] {run_id} → {db_path}")
    except ValueError as exc:
        # 缺密钥、字段越界、版本写错——都是配置问题，不该显示成"没答上"。
        print(f"[错误] {exc}", file=sys.stderr)
        return EXIT_CONFIG
    except KeyError as exc:
        print(f"[错误] {exc}", file=sys.stderr)
        return EXIT_CONFIG
    finally:
        for closer in (ident, vec, kb, runs):
            if closer is not None:
                closer.close()
        if chat is not None:
            chat.close()

    if outcome is None:  # pragma: no cover - 异常路径已在上面返回
        return EXIT_REFUSED
    return EXIT_ANSWERED if outcome.stop_reason is StopReason.ANSWERED else EXIT_REFUSED


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m paper_evidence_qa.agent.cli",
        description="多轮证据问答：检索 → 作答 → 判断，不够就换查询再查一轮",
    )
    parser.add_argument("question", help="要问的问题")
    parser.add_argument("--db", type=Path, default=DEFAULT_DB, help="知识库文件")
    parser.add_argument(
        "--kb-version", default=None, help="知识库版本；默认取 built_at 最新的一版"
    )
    parser.add_argument(
        "--mode", choices=("semantic", "hybrid"), default="hybrid", help="召回模式"
    )
    parser.add_argument("--k", type=int, default=8, help="每轮取回几块")
    parser.add_argument("--max-rounds", type=int, default=3, help="最多几轮")
    parser.add_argument("--max-tool-calls", type=int, default=12, help="最多几次工具调用")
    parser.add_argument("--max-tokens", type=int, default=24_000, help="累计 token 上限")
    parser.add_argument("--model", default="deepseek-chat", help="生成模型名")
    parser.add_argument("--model-dir", default=None, help="BGE-M3 本地目录")
    parser.add_argument(
        "--env-file", default=DEFAULT_DOTENV, help="从这里读 DEEPSEEK_API_KEY（不覆盖已有环境变量）"
    )
    parser.add_argument(
        "--show-evidence", action="store_true", help="在引用下列出证据原文片段"
    )
    parser.add_argument("--no-save", action="store_true", help="不写 runs 表")
    return parser


def _print_trace(outcome) -> None:  # noqa: ANN001
    """逐轮打印。顺序照时间走，一出问题就能看出断在哪一步。"""
    state = outcome.state
    budget = state.budget
    print(
        f"[运行] 「{state.question}」  "
        f"预算 {budget.max_rounds} 轮 / {budget.max_tool_calls} 次调用 / "
        f"{budget.max_tokens} tokens"
    )

    round_index = 0
    for step in state.steps:
        if step.kind == "retrieve":
            round_index += 1
            note = "" if step.outcome == "ok" else "（无命中）"
            print(
                f"[轮 {round_index}] 检索 {step.detail} → 新增 {step.new_chunks} 块"
                f"{note}  {step.elapsed_ms}ms"
            )
        else:
            label = "回答" if step.outcome == "answered" else "拒答"
            print(
                f"[轮 {round_index}] 作答 → {label}  "
                f"{step.tokens} tokens  {step.elapsed_ms}ms"
            )

    for judgment in outcome.judgments:
        verdict = "充分" if judgment.is_sufficient else "不足"
        print(f"[判断] {verdict}：{judgment.reasons[0]}")

    print(
        f"[结束] {outcome.stop_reason.value}  "
        f"{state.rounds_started} 轮 / {state.tool_calls} 次调用 / "
        f"{state.tokens_used} tokens"
    )


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = ["EXIT_ANSWERED", "EXIT_CONFIG", "EXIT_REFUSED", "main"]
