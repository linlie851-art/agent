"""对话式入口：跟 Agent 说话，它自己决定调哪个工具。

与 ``discover`` / ``ask`` 的分工：

- ``discover``：人给参数，程序执行。要精确复现"上次下的那 20 篇"就用它。
- ``ask``：单次问答，不带工具。
- ``chat``：**用自然语言下指令**。它把"找几篇 chunk size 的论文，下第 3、7 篇，
  入库后告诉我它们怎么定义 chunk"这类多步任务，翻译成若干次工具调用。

命令行入口仍保留，是因为自动化（批量实验、CI）不能靠敲字。
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable, Sequence
from pathlib import Path

from paper_evidence_qa.agent.chat_loop import (
    MAX_STEPS,
    MAX_TOOL_CALLS,
    AgentTurn,
    ChatAgent,
    build_agent,
)
from paper_evidence_qa.agent.tools import Tool, ToolContext
from paper_evidence_qa.env import DEFAULT_DOTENV, load_dotenv
from paper_evidence_qa.generation.chat import ChatModel, ToolCall

DEFAULT_DB = Path("data/kb.sqlite3")
DEFAULT_SAVE_DIR = Path("data/files")
DEFAULT_MAILTO = "paper-evidence-qa@example.org"

EXIT_OK = 0
EXIT_INCOMPLETE = 1
EXIT_CONFIG = 2

HELP_TEXT = """可用命令：
  /status          库里有多少论文、多少块、当前版本（不联网，不花 token）
  /tools           这个 Agent 能调哪些工具、各收什么参数
  /trace on|off    每次工具调用是否打印出来（默认 on）
  /history         本次会话聊了几轮
  /reset           清空对话，忘掉上下文（库和文件不受影响）
  /confirm on|off  下载/入库前是否需要你点头（默认 off，直接执行）
  /help            显示这段帮助
  /exit            退出（Ctrl-D 也行）

直接输入中文就行，例如：
  找几篇讲 chunk size 对检索影响的论文
  下第 3 和第 7 篇，然后入库
  这两篇各自怎么定义 chunk 的？有冲突吗
"""


def main(
    argv: list[str] | None = None,
    *,
    chat: ChatModel | None = None,
    tools: Sequence[Tool] | None = None,
) -> int:
    """``chat`` / ``tools`` 只给测试注入假实现用，正常调用不传。"""
    args = _build_parser().parse_args(argv)
    load_dotenv(args.env_file)

    ctx = ToolContext(
        args.db,
        args.save_dir,
        mailto=args.mailto,
        mode=args.mode,
        k=args.k,
        attempts=args.attempts,
        notify=lambda message: print(f"  {message}", file=sys.stderr),
    )
    confirm = _default_confirm(args)
    try:
        agent = build_agent(
            ctx,
            chat=chat,
            tools=tools,
            max_steps=args.max_steps,
            max_tool_calls=args.max_tool_calls,
            confirm=confirm,
            trace=(lambda line: print(f"  {line}", file=sys.stderr)) if args.trace else None,
        )
    except ValueError as exc:
        # 没配密钥、模型名不对：这是配置问题，不该甩一个堆栈
        print(f"[错误] {exc}", file=sys.stderr)
        ctx.close()
        return EXIT_CONFIG

    state = {"confirm": confirm is not None, "trace": bool(args.trace)}
    try:
        if args.question:
            return _once(agent, " ".join(args.question), args=args)
        return _repl(agent, ctx, state=state)
    finally:
        ctx.close()


# ---------------------------------------------------------------- 单次问答


def _once(agent: ChatAgent, question: str, *, args: argparse.Namespace) -> int:
    turn = agent.say(question)
    if args.json:
        print(
            json.dumps(
                {
                    "reply": turn.reply,
                    "stopped": turn.stopped,
                    "ok": turn.ok,
                    "steps": [
                        {
                            "number": step.number,
                            "text": step.text,
                            "tools": [
                                {
                                    "name": item.name,
                                    "arguments": item.call.arguments,
                                    "ok": item.result.ok,
                                    "blocked": item.blocked,
                                    "content": item.result.content,
                                }
                                for item in step.executions
                            ],
                        }
                        for step in turn.steps
                    ],
                    "prompt_tokens": turn.prompt_tokens,
                    "completion_tokens": turn.completion_tokens,
                },
                ensure_ascii=False,
                indent=2,
            )
        )
    else:
        print(turn.reply)
        if turn.steps:
            print()
            print(_footnote(turn))
    return EXIT_OK if turn.ok else EXIT_INCOMPLETE


# ---------------------------------------------------------------- REPL


def _repl(agent: ChatAgent, ctx: ToolContext, *, state: dict) -> int:
    _banner(ctx, agent)
    while True:
        try:
            line = input("\n你 > ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return EXIT_OK

        if not line:
            continue
        if line.startswith("/"):
            command, _, rest = line.partition(" ")
            outcome = _command(command.lower(), rest.strip(), agent, ctx, state=state)
            if outcome == "exit":
                return EXIT_OK
            continue

        turn = agent.say(line)
        _show(agent, turn, trace=state["trace"])


def _show(agent: ChatAgent, turn: AgentTurn, *, trace: bool) -> None:
    print()
    print(turn.reply)
    if turn.steps and (trace or not turn.ok):
        print()
        print(_footnote(turn))


def _footnote(turn: AgentTurn) -> str:
    used = "、".join(
        f"{item.name}{'' if item.result.ok else '(失败)'}"
        for step in turn.steps
        for item in step.executions
    )
    return (
        f"—— {len(turn.steps)} 步 / {turn.tool_calls} 次工具调用（{used}）/"
        f" {turn.total_tokens} token"
        + (f" / {turn.stop_note}" if turn.stop_note else "")
    )


def _banner(ctx: ToolContext, agent: ChatAgent) -> None:
    print("科研文献搜集与证据问答 Agent")
    print(f"下载目录 {ctx.save_dir}   模型 {agent.model_name}")
    print(f"工具：{', '.join(agent.tool_names)}")
    print("  /help 看命令，/exit 退出")


def _command(name: str, rest: str, agent: ChatAgent, ctx: ToolContext, *, state: dict) -> str:
    if name in ("/exit", "/quit", "/q"):
        return "exit"
    if name == "/help":
        print(HELP_TEXT)
        return ""
    if name == "/status":
        _print_status(ctx)
        return ""
    if name == "/tools":
        _print_tools(agent)
        return ""
    if name == "/history":
        talks = sum(1 for item in agent.messages if item.role == "user")
        print(f"本次会话 {talks} 轮对话，{len(agent.messages)} 条消息")
        return ""
    if name == "/reset":
        agent.reset()
        print("对话已清空（库和已下载的文件不受影响）")
        return ""
    if name == "/trace":
        state["trace"] = _on_off(rest, current=state["trace"], label="工具轨迹", command="/trace")
        return ""
    if name == "/confirm":
        state["confirm"] = _on_off(
            rest, current=state["confirm"], label="写操作确认", command="/confirm"
        )
        agent.set_confirm(None if not state["confirm"] else _make_confirm(False))
        return ""
    print(f"不认识的命令 {name}，/help 看列表")
    return ""


def _on_off(text: str, *, current: bool, label: str, command: str) -> bool:
    value = text.strip().lower()
    if value in ("on", "1", "true", "开"):
        print(f"{label}：开")
        return True
    if value in ("off", "0", "false", "关"):
        print(f"{label}：关")
        return False
    print(f"{label}当前是 {'开' if current else '关'}（用 {command} on 或 {command} off 切换）")
    return current


def _print_status(ctx: ToolContext) -> None:
    """直接读库，不走工具：``/status`` 不该花 token，也不该让模型参与。"""
    version = ctx.latest_version()
    papers = ctx.kb.list_papers()
    files = ctx.identity.load_files()
    if version is None:
        print("知识库是空的：还没有入库任何论文")
        print(f"已登记 PDF {len(files)} 个（下载过但还没入库）")
        return
    _, chunks = ctx.kb.load_kb(version)
    print(f"版本 {version}：{len(papers)} 篇 / {len(chunks)} 块，已登记 PDF {len(files)} 个")


def _print_tools(agent: ChatAgent) -> None:
    specs = agent.specs()
    if not specs:
        print("这个 Agent 没有可调用的工具")
        return
    for spec in specs:
        properties = spec.parameters.get("properties", {})
        required = set(spec.parameters.get("required", []))
        params = "、".join(
            f"{name}{'*' if name in required else ''}" for name in properties
        ) or "无参数"
        print(f"  {spec.name}({params})")
        print(f"      {spec.description.splitlines()[0]}")
    print("  （* = 必填）")


# ---------------------------------------------------------------- 确认门


def _default_confirm(args: argparse.Namespace) -> Callable[[ToolCall], bool] | None:
    """默认不设确认门，写操作直接执行。

    2026-12-04 按用户要求改：连续下第二、第三篇时逐次 y/N 只是打断，
    而"下哪几篇"在上一步的输出里已经写明。想恢复逐次确认就用 ``--confirm``，
    REPL 里也能用 ``/confirm on`` 临时打开。

    ``--yes`` 保留且优先级最高：显式声明"绝不询问"，旧脚本不会因为
    这次默认值变更而多出一句提问。
    """
    if args.yes:
        return None
    if args.confirm or args.assume_no:
        return _make_confirm(args.assume_no)
    return None


def _make_confirm(assume_no: bool) -> Callable[[ToolCall], bool]:
    """下载/入库前问一句。

    ``assume_no`` 用于非交互场景（管道、定时任务）：读不到人话时按"不许"处理。
    反过来（默认放行）会让一次误触发花掉十几分钟编码，或者把 20 篇论文写进磁盘。
    """

    def ask(call: ToolCall) -> bool:
        arguments = json.dumps(call.arguments, ensure_ascii=False)
        prompt = f"  即将执行 {call.name} {arguments}，确认？[y/N] "
        if assume_no:
            print(prompt + "（非交互模式，默认不执行）", file=sys.stderr)
            return False
        try:
            answer = input(prompt).strip().lower()
        except (EOFError, KeyboardInterrupt):
            print(file=sys.stderr)
            return False
        return answer in ("y", "yes", "是", "好")

    return ask


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m paper_evidence_qa.chat",
        description="与 Agent 对话：用自然语言下达「找论文 → 下载 → 入库 → 提问」的多步任务",
        epilog="不给问题就进入交互模式（REPL）。例：python -m paper_evidence_qa.chat "
        "\"找几篇讲 chunk size 对检索影响的论文\"",
    )
    parser.add_argument(
        "question", nargs="*", help="一次性提问；省略则进入交互模式",
    )
    parser.add_argument("--db", type=Path, default=DEFAULT_DB, help="知识库路径")
    parser.add_argument("--save-dir", type=Path, default=DEFAULT_SAVE_DIR, help="PDF 保存目录")
    parser.add_argument("--mailto", default=DEFAULT_MAILTO, help="礼貌代理邮箱（上游限流用）")
    parser.add_argument(
        "--mode", choices=("hybrid", "semantic", "bm25"), default="hybrid",
        help="ask_library 的召回方式",
    )
    parser.add_argument("--k", type=int, default=10, help="ask_library 默认召回段数")
    parser.add_argument("--attempts", type=int, default=2, help="单篇下载重试次数")
    parser.add_argument(
        "--max-steps", type=int, default=MAX_STEPS,
        help=f"一轮对话最多几次模型请求（默认 {MAX_STEPS}）",
    )
    parser.add_argument(
        "--max-tool-calls", type=int, default=MAX_TOOL_CALLS,
        help=f"一轮对话最多几次工具调用（默认 {MAX_TOOL_CALLS}）",
    )
    parser.add_argument(
        "--confirm", action="store_true",
        help="下载/入库前逐次确认（默认不问，直接执行）",
    )
    parser.add_argument(
        "--yes", action="store_true",
        help="不逐次确认（默认已是如此；保留此参数以兼容旧命令）",
    )
    parser.add_argument(
        "--assume-no", action="store_true",
        help="配合 --confirm 用于非交互环境：读不到人话时按拒绝处理",
    )
    parser.add_argument("--trace", action="store_true", help="打印每次工具调用与返回")
    parser.add_argument("--json", action="store_true", help="单次问答时输出 JSON")
    parser.add_argument("--env-file", default=DEFAULT_DOTENV, help="从这里读环境变量")
    return parser


__all__ = ["EXIT_CONFIG", "EXIT_INCOMPLETE", "EXIT_OK", "main"]
