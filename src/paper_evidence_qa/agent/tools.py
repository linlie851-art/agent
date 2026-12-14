"""工具注册表：把已有能力包成模型可以自己调用的动作。

## 为什么工具层不直接调命令行

命令行的参数是人设计的（``--pick`` ``--title`` ``--ingest-only``），而模型只会
说"我要检索什么、我要下第几篇"。中间必须有一层把**语义参数**翻成**调用**。
这一层如果让模型直接传 ``paper_id`` 或文件路径，它一定会编——编出来的 ID 长得
和真的一样，下载失败时看起来像网络问题。所以红线是：

    模型只给语义（检索词、序号、标题片段），标识（paper_id / URL / 路径）
    一律由代码从**它自己上一轮拿到的结果**里查出。

## 工具返回值是 prompt 的一部分

实测（2026-12-03）：检索工具只返回 ``{"candidates": 20, "downloadable": 11}`` 时，
模型回了一句"工具没给我标题和年份，我没法列清单"，然后又要再调一次。
返回得太省 = 多烧一轮 token。所以每个工具的 ``content`` 都按"模型看完能直接
做下一步决定"来写，而不是按"人能看懂"。
"""

from __future__ import annotations

import json
import re
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from paper_evidence_qa.discover.batch import BatchReport, ItemStatus, run_batch
from paper_evidence_qa.discover.select import SelectionError, parse_selection
from paper_evidence_qa.discover.view import BLOCKER_LABELS, summarize_blockers
from paper_evidence_qa.discover.service import (
    USER_AGENT,
    DiscoveryRun,
    ingest_registered,
    run_discovery,
)
from paper_evidence_qa.generation.chat import ToolCall, ToolSpec

MAX_DOWNLOAD_PER_CALL = 10
"""单次下载上限。模型容易"把能下的全下了"，而 20 篇要编码 15 分钟。
超过就让它分批，比事后解释为什么卡住容易得多。"""

MAX_SEARCH_LIMIT = 50

SECONDS_PER_CHUNK = 0.8
"""单块编码耗时（RTX 4060 8GB / BGE-M3 / batch_size=8 实测 0.79 秒）。

只用来给用户一个真实预期。写常数确实不优雅，但"这台机器上的实测值"恰是这里
唯一有用的信息——换成"取决于硬件"等于什么都没说，用户还是不知道该等还是该杀进程。
"""


def encode_notice(*, pending: int, total: int) -> str:
    """第一次提问要补建向量时，提前告诉用户要等多久。

    不给这句话的后果是实测过的：光标停在加载条后面十几分钟，看起来跟卡死一样。
    另外必须说明"期间没有输出"——否则用户无从区分"在干活"和"进程挂了"。
    """
    seconds = pending * SECONDS_PER_CHUNK
    cost = f"约 {seconds:.0f} 秒" if seconds < 60 else f"约 {seconds / 60:.0f} 分钟"
    return (
        f"[向量] 本版本 {total} 块里有 {pending} 块还没有向量，要编码 {cost}"
        f"（每块约 {SECONDS_PER_CHUNK} 秒，期间没有输出，别关窗口）…"
    )


class ToolArgumentError(ValueError):
    """模型给的参数不合法。会被 ``ToolRegistry.execute`` 转成一句回灌给模型的话。"""


@dataclass(frozen=True)
class ToolResult:
    """一次工具执行的结果。

    ``content`` 是**给模型看的**文本，``data`` 是给代码用的结构化结果。
    两者不合并：把 JSON 直接丢给模型会浪费 token，把自然语言留给代码又没法用。
    """

    ok: bool
    content: str
    data: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def failure(cls, message: str, **data: Any) -> "ToolResult":
        return cls(False, message, data)


@dataclass(frozen=True)
class Tool:
    """一个有行为的工具：``ToolSpec`` 是它的说明书，``handler`` 是它的手。"""

    name: str
    description: str
    parameters: dict[str, Any]
    handler: Callable[..., ToolResult]

    def to_spec(self) -> ToolSpec:
        return ToolSpec(self.name, self.description, self.parameters)


class ToolRegistry:
    """工具集合 + 统一的调用入口。

    所有可能出错的地方都在 ``execute`` 收口：名字不认识、参数不是合法 JSON、
    handler 自己抛异常——一律变成 ``ToolResult`` 回灌给模型。**绝不让异常穿过
    这一层**：一个工具的 bug 不该让整轮对话崩掉，模型通常能看懂错误并换个做法。
    """

    def __init__(self, tools: Sequence[Tool]) -> None:
        self._tools = {tool.name: tool for tool in tools}

    def specs(self) -> list[ToolSpec]:
        return [tool.to_spec() for tool in self._tools.values()]

    @property
    def names(self) -> list[str]:
        return list(self._tools)

    def execute(self, call: ToolCall) -> ToolResult:
        if call.parse_error:
            return ToolResult.failure(
                f"调用 {call.name} 的参数不合法：{call.parse_error}。"
                f"原始参数：{call.raw_arguments[:200]}",
                tool=call.name,
            )

        tool = self._tools.get(call.name)
        if tool is None:
            return ToolResult.failure(
                f"没有名为 {call.name} 的工具。可用的是：{', '.join(self._tools)}",
                tool=call.name,
            )

        try:
            # handler 普遍用 **kwargs 接收参数，拼错的参数名会被静默吞掉——
            # 于是模型收到"缺少必填 query"，而它明明是写成了 querry。
            # 在进 handler 之前先把名字对上，报错才指得准。
            allowed = set(tool.parameters.get("properties", {}))
            unknown = sorted(set(call.arguments) - allowed)
            if unknown:
                return ToolResult.failure(
                    f"{call.name} 不认识参数 {unknown}。可用参数：{sorted(allowed)}"
                    + (f"（必填：{tool.parameters['required']}）" if tool.parameters.get("required") else ""),
                    tool=call.name,
                )
            return tool.handler(**call.arguments)
        except ToolArgumentError as exc:
            return ToolResult.failure(f"{call.name} 参数有误：{exc}", tool=call.name)
        except TypeError as exc:
            # 模型给了 schema 里没有的参数名，或漏了必填项
            return ToolResult.failure(
                f"{call.name} 的参数对不上：{exc}。"
                f"该工具接受：{sorted(tool.parameters.get('properties', {}))}",
                tool=call.name,
            )
        except Exception as exc:  # noqa: BLE001 — 工具边界，单点故障不得扩散
            return ToolResult.failure(
                f"{call.name} 执行失败：{type(exc).__name__}: {exc}", tool=call.name
            )


# ---------------------------------------------------------------- 参数解析


def _text(
    arguments: dict[str, Any],
    name: str,
    *,
    required: bool = True,
    default: str | None = None,
    max_chars: int = 400,
) -> str | None:
    value = arguments.get(name, default)
    if value is None or (isinstance(value, str) and not value.strip()):
        if required:
            raise ToolArgumentError(f"缺少必填参数 {name}")
        return default
    if not isinstance(value, str):
        value = str(value)
    text = value.strip()
    if len(text) > max_chars:
        raise ToolArgumentError(f"{name} 过长（{len(text)} 字符），请精简到 {max_chars} 以内")
    return text


def _integer(
    arguments: dict[str, Any],
    name: str,
    *,
    default: int,
    minimum: int,
    maximum: int,
) -> int:
    """把模型给的数字收敛成合法整数。

    模型经常把 ``20`` 写成 ``"20"`` 或 ``20.0``；直接 ``int()`` 会在字符串上报错，
    而这类"格式差异"不该算用户的错，能理解就理解。``True`` 例外——它会被
    ``int()`` 悄悄变成 1，必须挡掉。
    """
    raw = arguments.get(name, default)
    if isinstance(raw, bool):
        raise ToolArgumentError(f"{name} 应为整数，收到布尔值 {raw}")
    try:
        number = int(float(str(raw).strip()))
    except (TypeError, ValueError) as exc:
        raise ToolArgumentError(f"{name} 应为整数，收到 {raw!r}") from exc
    if number < minimum or number > maximum:
        raise ToolArgumentError(f"{name} 应在 {minimum}~{maximum} 之间，收到 {number}")
    return number


def _indices(arguments: dict[str, Any], *, count: int) -> list[int]:
    """解析序号。接受 ``[3, 5]``、``["3", "5"]``、``"3,5"``、``"3-5"`` 四种写法。"""
    raw = arguments.get("indices")
    if raw is None:
        raise ToolArgumentError("缺少 indices：要下载第几篇，如 [3, 5] 或 \"3,5\"")

    if isinstance(raw, str):
        try:
            return list(parse_selection(raw, count=count))
        except SelectionError as exc:
            raise ToolArgumentError(str(exc)) from exc

    if isinstance(raw, (list, tuple)):
        numbers: list[int] = []
        for item in raw:
            if isinstance(item, bool):
                raise ToolArgumentError(f"序号不能是布尔值：{item!r}")
            try:
                numbers.append(int(float(str(item).strip())))
            except (TypeError, ValueError) as exc:
                raise ToolArgumentError(f"序号应为整数，收到 {item!r}") from exc
        if not numbers:
            raise ToolArgumentError("indices 为空，不知道要下哪几篇")
        bad = [n for n in numbers if n < 1 or n > count]
        if bad:
            raise ToolArgumentError(
                f"序号超出范围：{bad}（本次检索共 {count} 篇，编号 1~{count}）"
            )
        # 去重保序：同一篇重复给不该下两遍
        seen: set[int] = set()
        ordered = [n for n in numbers if not (n in seen or seen.add(n))]
        return ordered

    raise ToolArgumentError(f"indices 应为数组或字符串，收到 {type(raw).__name__}")


# ---------------------------------------------------------------- 运行上下文


class ToolContext:
    """工具执行期间共享的状态：库路径、上一轮检索快照、惰性打开的重资源。

    检索快照是**关键不变式**：``download_papers`` 的序号只能指向最近一次
    ``search_papers`` 的结果。序号是"这一次列表里的位置"，不是论文的标识——
    上一次运行的第 4 篇，这一次可能是另一篇论文（引用数大量并列会让排序漂）。
    快照没变，序号就稳定；快照一换，旧序号必须作废。
    """

    def __init__(
        self,
        db: str | Path,
        save_dir: str | Path = Path("data/files"),
        *,
        mailto: str | None = None,
        chunk_size: int = 1200,
        chunk_overlap: int = 150,
        mode: str = "hybrid",
        k: int = 10,
        attempts: int = 2,
        timeout: float = 60.0,
        notify: Callable[[str], None] | None = None,
    ) -> None:
        self.db = str(db)
        self.save_dir = Path(save_dir)
        self.mailto = mailto
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.mode = mode
        self.k = k
        self.attempts = attempts
        self.timeout = timeout
        self._notify = notify or (lambda message: print(message, file=sys.stderr))

        self.last_run: DiscoveryRun | None = None
        self.last_report: BatchReport | None = None
        self.downloaded_indices: set[int] = set()

        self._identity: Any = None
        self._kb: Any = None
        self._answers: Any = None
        self._vector: Any = None
        self._embedder: Any = None
        self._retriever: Any = None
        self._generator: Any = None
        self._chat: Any = None

    # ---------- 惰性资源 ----------

    def notify(self, message: str) -> None:
        self._notify(message)

    @property
    def identity(self) -> Any:
        if self._identity is None:
            from paper_evidence_qa.storage.identity_store import IdentityStore

            self._identity = IdentityStore(self.db)
        return self._identity

    @property
    def kb(self) -> Any:
        if self._kb is None:
            from paper_evidence_qa.storage.kb_store import KBStore

            self._kb = KBStore(self.db)
        return self._kb

    def latest_version(self) -> str | None:
        versions = self.kb.list_kb_versions()
        return versions[-1] if versions else None

    def close(self) -> None:
        for name in ("_answers", "_vector", "_kb", "_identity"):
            item = getattr(self, name)
            if item is not None:
                try:
                    item.close()
                except Exception:  # noqa: BLE001 — 关闭失败不该掩盖真正的错误
                    pass
                setattr(self, name, None)
        if self._chat is not None:
            try:
                self._chat.close()
            except Exception:  # noqa: BLE001
                pass
            self._chat = None


# ---------------------------------------------------------------- 五个工具


MAX_STATUS_TITLES = 100
"""一次 ``library_status`` 最多列多少篇标题。

上限存在的唯一理由是防极端情况把 prompt 撑爆，不是"少列几篇更好"。
实测 20 篇全列约 1.6k 字符，完全付得起——2026-12-03 曾硬编码 15 条，
结果用户说"全部列出来"时模型答"我拿不到剩下 5 篇的名字，也不能自己编"。
**工具返回值是模型关于库的唯一事实来源，这里截断等于把请求判死。**
超过上限时必须给出 ``offset`` 续看的方式，不能只留一句"…另有 N 篇"。
"""


def _status(ctx: ToolContext, *, offset: int = 0) -> ToolResult:
    version = ctx.latest_version()
    if version is None:
        return ToolResult(
            True,
            "本地知识库还是空的：没有入库任何论文。可以先用 search_papers 找论文，"
            "再 download_papers 下载，最后 ingest_papers 入库。",
            {"papers": 0, "chunks": 0, "kb_version": None},
        )

    papers = ctx.kb.list_papers()
    _, chunks = ctx.kb.load_kb(version)
    files = len(ctx.identity.load_files())
    # 标题在身份表里，不在 papers 表——papers 只记哈希/页数/块数。
    # 不 join 的话清单会长这样："ppr_09c2ef55257d6200"，模型没法转述给人。
    meta = ctx.identity.load_metadata([row["paper_id"] for row in papers])

    total = len(papers)
    if offset < 0:
        raise ToolArgumentError("offset 不能为负")
    if total == 0:
        return ToolResult(
            True,
            f"当前版本 {version} 里没有论文（0 块）。先 search_papers 找论文入库。",
            {"papers": 0, "chunks": 0, "kb_version": version},
        )
    if offset >= total:
        return ToolResult.failure(
            f"offset={offset} 超出范围：库里共 {total} 篇，最大 offset 是 {total - 1}。"
        )

    window = papers[offset : offset + MAX_STATUS_TITLES]
    lines = []
    for row in window:
        info = meta.get(row["paper_id"])
        name = (info.title if info and info.title else None) or row["paper_id"]
        year = f" ({info.year})" if info and info.year else ""
        lines.append(f"  - {name}{year}")

    stop = offset + len(window)
    span = f"第 {offset + 1}-{stop} 篇，共 {total} 篇"
    tail = ""
    if stop < total:
        tail = (
            f"\n  还有 {total - stop} 篇没列出来：再调一次 library_status 传 "
            f"offset={stop} 就能看到。不要对用户说'拿不到'。"
        )

    content = (
        f"本地知识库：{total} 篇论文，{len(chunks)} 块，"
        f"当前版本 {version}，已登记 PDF {files} 个。\n"
        f"论文清单（{span}）：\n"
        + "\n".join(lines)
        + tail
    )
    return ToolResult(
        True,
        content,
        {
            "papers": total,
            "chunks": len(chunks),
            "kb_version": version,
            "files": files,
            "offset": offset,
            "returned": len(window),
        },
    )


def _reindex(run: DiscoveryRun, *, include_blocked: bool) -> DiscoveryRun:
    """压成"可下载候选、编号从 1 连续"的展示快照。

    为什么重编号必须在工具层做，而不是让模型在回答里重排：编号是下载句柄。
    用户看到"第 2 篇"，下一轮模型就传 ``indices=[2]``，而 ``download_papers``
    认的是快照里的编号——如果工具给的是 1、4、5、6，模型转述成 1、2、3、4，
    那"第 2 篇"就会下到原来第 4 篇。这类错误在日志里长得像"用户自己选错了"。

    ``kept`` 必须跟着 views 一起过滤并保持同序：``candidates_by_index`` 是按
    ``zip(views, kept)`` 取原始候选的。只改 views 会让编号指向别人的 PDF。
    """
    if len(run.kept) != len(run.views):
        # 正常路径下 views 由 kept 生成，两者等长。不等长只出现在手工拼装的
        # 测试快照里；此时不保留候选数据，让下载明确失败，而不是错位下错文件。
        visible = [v for v in run.views if include_blocked or v.can_download]
        return replace(
            run,
            views=[replace(view, index=n) for n, view in enumerate(visible, start=1)],
            kept=[],
        )

    pairs = [
        (view, kept)
        for view, kept in zip(run.views, run.kept)
        if include_blocked or view.can_download
    ]
    views = [
        replace(view, index=number) for number, (view, _) in enumerate(pairs, start=1)
    ]
    return replace(run, views=views, kept=[kept for _, kept in pairs])


def _blocked_note(run: DiscoveryRun) -> str:
    """不可下载的原因分布，一行说完。默认表格只列可下载的，但"为什么下不了"
    是用户最常追问的一句——不给分布，模型只能说"工具没给"。"""
    counts = summarize_blockers(run.views)
    if not counts:
        return ""
    total = sum(count for _, count in counts)
    parts = "、".join(
        f"{BLOCKER_LABELS.get(code, code.value)} {count}" for code, count in counts
    )
    return f"另有 {total} 篇不可下载：{parts}。"


def _search(ctx: ToolContext, **arguments: Any) -> ToolResult:
    query = _text(arguments, "query")
    limit = _integer(arguments, "limit", default=20, minimum=1, maximum=MAX_SEARCH_LIMIT)
    oa_only = bool(arguments.get("oa_only", False))
    include_blocked = bool(arguments.get("include_blocked", False))

    ctx.notify(f"[检索] 「{query}」…")
    run = run_discovery(
        query,
        db=ctx.db,
        limit=limit,
        sort="cited",
        oa_only=oa_only,
        mailto=ctx.mailto,
        # 复用已打开的连接：检索要读"库里有哪些论文"来标 in_library，
        # 另开一条连接读到的是另一个快照，刚入库的论文可能被当成"不在库"
        identity=ctx.identity,
        kb=ctx.kb,
    )

    if not run.views:
        warnings = "；".join(run.warnings) if run.warnings else "上游没返回候选"
        return ToolResult.failure(
            f"检索「{query}」没有结果：{warnings}。换更具体的英文术语再试。",
            query=query,
        )

    shown = _reindex(run, include_blocked=include_blocked)
    ctx.last_run = shown  # 新快照 → 上一轮的序号立即作废

    head = (
        f"候选 {run.candidate_count} 条 → 去重 {len(run.merged)} 篇"
        f"（身份复用 {run.reused} 篇）→ 版本族 {len(run.families)} 个 → "
    )
    # 用"共 N 篇，其中 M 篇可下载"而不是光说"可下载 M 篇"：只说后半句，
    # 用户会以为这次检索只找到 M 篇（实测有人以为检索坏了）。
    total = len(run.views)
    if include_blocked:
        head += f"展示 {len(shown.views)} 篇（含不可下载）"
    elif len(shown.views) == total:
        head += f"共 {total} 篇，全部可下载"
    else:
        head += f"共 {total} 篇，其中 {len(shown.views)} 篇可下载"
    lines = [head, ""]

    if not shown.views:
        # 一篇都下不了：仍要给出原因分布，否则模型只能回一句"没有结果"
        lines.append("本次候选里没有可下载的论文。")
        note = _blocked_note(run)
        if note:
            lines.append(note)
        lines.append(
            "可以换检索词，或调 search_papers 并传 include_blocked=true 看全部候选和各自原因。"
        )
        return ToolResult(
            True,
            "\n".join(lines),
            {
                "query": query,
                "candidates": run.candidate_count,
                "shown": 0,
                "downloadable": [],
                "in_library": [],
                "views": [],
            },
        )

    # 不可下载的分布放在表格**之前**：它解释的是"为什么只有这么几篇"，
    # 放在后面读起来像脚注，模型往往顺手略过，用户就以为检索坏了。
    if not include_blocked:
        note = _blocked_note(run)
        if note:
            lines.append(note)

    if include_blocked:
        lines.append("编号 | 年 | 引用 | 能否下载 | 标题")
    else:
        lines.append("编号 | 年 | 引用 | 标题")
    for view in shown.views:
        citations = view.citation_count if view.citation_count is not None else "?"
        cells = [f"{view.index:>3}", str(view.year or "?"), str(citations)]
        if include_blocked:
            reason = _blocker_label(view)
            if view.blocker_detail:
                # 只说"许可证不在允许清单"不够：模型会回一句"工具没给具体是哪条"。
                reason += f"（{_short(view.blocker_detail, 26)}）"
            cells.append(reason)
        cells.append(_short(view.title, 80))
        lines.append(" | ".join(cells))

    if not include_blocked and _blocked_note(run):
        lines.append("")
        lines.append(
            "要看被挡下的那些的标题和各自原因，调 search_papers 并传 include_blocked=true。"
        )

    lines.append("")
    lines.append(
        "这张表请原样贴给用户：不要加粗、不要改写成 - 列表、不要重排或重新编号。"
        "编号只对本次检索有效，换一次检索就重新编号；要下载就调 download_papers 传这里的编号。"
    )

    return ToolResult(
        True,
        "\n".join(lines),
        {
            "query": query,
            "candidates": run.candidate_count,
            "shown": len(shown.views),
            "downloadable": [v.index for v in shown.views if v.can_download],
            "in_library": [v.index for v in shown.views if v.in_library],
            "views": [
                {
                    "index": v.index,
                    "title": v.title,
                    "year": v.year,
                    "citations": v.citation_count,
                    "can_download": v.can_download,
                    "blocker": v.blocker.value if v.blocker else None,
                    "blocker_label": _blocker_label(v),
                    "blocker_detail": v.blocker_detail,
                    "in_library": v.in_library,
                }
                for v in shown.views
            ],
        },
    )


def _download(ctx: ToolContext, **arguments: Any) -> ToolResult:
    run = ctx.last_run
    if run is None or not run.views:
        return ToolResult.failure(
            "还没有可用的检索结果。先调 search_papers 拿到候选列表，再用这里的编号下载。"
        )

    selected = _indices(arguments, count=len(run.views))
    if len(selected) > MAX_DOWNLOAD_PER_CALL:
        return ToolResult.failure(
            f"一次最多下 {MAX_DOWNLOAD_PER_CALL} 篇，你给了 {len(selected)} 篇。"
            f"分批传，比如先下前 {MAX_DOWNLOAD_PER_CALL} 篇。",
            requested=selected,
        )

    blocked = [n for n in selected if not run.views[n - 1].can_download]
    allowed = [n for n in selected if run.views[n - 1].can_download]
    if not allowed:
        reasons = "；".join(
            f"{n}: {_blocker_label(run.views[n - 1])}" for n in blocked
        )
        return ToolResult.failure(f"选中的都下不了——{reasons}")

    import httpx

    from paper_evidence_qa.download.service import DownloadService

    ctx.notify(f"[下载] 第 {','.join(str(n) for n in allowed)} 篇…")
    ctx.save_dir.mkdir(parents=True, exist_ok=True)
    with httpx.Client(
        timeout=ctx.timeout, follow_redirects=True, headers={"User-Agent": USER_AGENT}
    ) as http:
        report = run_batch(
            run.views,
            allowed,
            candidates=run.candidates_by_index,
            downloader=DownloadService(http=http, save_dir=ctx.save_dir),
            save_dir=ctx.save_dir,
            attempts=ctx.attempts,
        )
    ctx.last_report = report

    # 登记文件 → 论文：不登记的话入库会按文件哈希另算 paper_id，同一篇变两条记录
    for item in report.downloaded:
        if item.file_path is not None and item.sha256:
            ctx.identity.save_file(item.paper_id, sha256=item.sha256, local_path=item.file_path)
            ctx.downloaded_indices.add(item.index)

    lines = []
    for item in report.items:
        if item.status is ItemStatus.DOWNLOADED:
            size = f"{item.size_bytes / 1024:.0f} KB" if item.size_bytes else "大小未知"
            lines.append(f"  {item.index:>3}. 成功 {size}  {item.title[:64]}")
        else:
            label = item.reason_label or item.status.value
            detail = f"（{item.detail}）" if item.detail else ""
            lines.append(f"  {item.index:>3}. 失败 {label}{detail}  {item.title[:48]}")

    head = f"下载 {len(allowed)} 篇：成功 {len(report.downloaded)} 篇"
    if blocked:
        head += f"；跳过 {len(blocked)} 篇下不了的（{','.join(str(n) for n in blocked)}）"
    tail = (
        "\n下一步：调 ingest_papers 把已下载的 PDF 解析入库。"
        if report.downloaded
        else "\n没有下载成功的文件，检查网络后可以重试同一批编号。"
    )
    return ToolResult(
        True,
        head + "\n" + "\n".join(lines) + tail,
        {
            "requested": selected,
            "downloaded": [item.index for item in report.downloaded],
            "failed": [
                {"index": item.index, "reason": item.reason_label, "detail": item.detail}
                for item in report.items
                if item.status is not ItemStatus.DOWNLOADED
            ],
        },
    )


_JOURNAL_HEADER = re.compile(r"第\s*\d+\s*卷|Vol\.?\s*\d+\s*,?\s*No\.?\s*\d+")


def _looks_like_journal_header(title: str) -> bool:
    """判断这个标题其实是期刊页眉。

    中文期刊 PDF 的 ``/Title`` 经常是整页页眉，实测某篇刮出
    "智能城市应用·2025 第8卷 第4期"——含卷期号、不含论文名。
    这种假标题写进去比空着更坏：按它搜能搜到，搜到了又对不上内容，
    同一个期刊的几篇还会互相混淆。
    """
    return bool(_JOURNAL_HEADER.search(title))


def _candidate_titles(report: Any) -> dict[str, str]:
    """本次检索候选的「paper_id → 标题」。

    候选标题比 PDF 元数据可靠得多：中文期刊 PDF 的 ``/Title`` 常常是页眉
    （实测某篇刮出"智能城市应用·2025 第8卷 第4期"），拿它当标题比没有更难查。
    """
    if report is None:
        return {}
    titles: dict[str, str] = {}
    for item in getattr(report, "items", ()):
        paper_id = getattr(item, "paper_id", None)
        title = (getattr(item, "title", "") or "").strip()
        if paper_id and title:
            titles[paper_id] = title
    return titles


def _backfill_identities(ctx: ToolContext, outcome: Any) -> int:
    """给刚入库的论文补标题，返回补了几篇。

    入库只产出 ``chunks``，标题住在 ``paper_identities`` 里。少这一步，
    这篇论文会"有正文、能检索、但按标题点不到"——``ask_library(paper=…)``
    直接答"库里没有这篇"（实测 2026-12-03，因此误判成入库失败）。

    标题来源按可靠度排序：本次候选 > PDF 元数据。已有标题一律不覆盖，
    否则整批重入库时，PDF 里的页眉会把之前取对的标题洗掉。
    """
    result = getattr(outcome, "result", None)
    papers = list(getattr(result, "papers", ()) if result is not None else ())
    if not papers:
        return 0

    from paper_evidence_qa.ingest.metadata import extract_metadata

    candidates = _candidate_titles(ctx.last_report)
    known = ctx.identity.load_metadata([paper.paper_id for paper in papers])
    filled = 0
    for paper in papers:
        existing = known.get(paper.paper_id)
        if existing is not None and existing.title:
            continue

        title = candidates.get(paper.paper_id)
        authors: Sequence[str] = ()
        year = doi = arxiv_id = None
        if not title:
            try:
                meta = extract_metadata(paper.source_path)
            except Exception:  # 刮元数据失败不该让已经成功的入库跟着报错
                continue
            title, authors, year = meta.title, meta.authors, meta.year
            doi, arxiv_id = meta.doi, meta.arxiv_id
            if title and _looks_like_journal_header(title):
                title = None  # 页眉不是标题；宁可空着，也不要造一个查得到但不对的
        if not title and not authors and year is None:
            continue

        ctx.identity.save_metadata(
            paper.paper_id,
            title=title,
            authors=authors,
            year=year,
            doi=doi,
            arxiv_id=arxiv_id,
        )
        filled += 1
    return filled


def _ingest(ctx: ToolContext, **arguments: Any) -> ToolResult:
    chunk_size = _integer(
        arguments, "chunk_size", default=ctx.chunk_size, minimum=100, maximum=8000
    )
    chunk_overlap = _integer(
        arguments, "chunk_overlap", default=ctx.chunk_overlap, minimum=0, maximum=2000
    )
    if chunk_overlap >= chunk_size:
        raise ToolArgumentError(
            f"chunk_overlap({chunk_overlap}) 必须小于 chunk_size({chunk_size})，否则相邻块完全重叠"
        )

    downloaded = []
    if ctx.last_report is not None:
        downloaded = [
            (item.file_path, item.paper_id)
            for item in ctx.last_report.downloaded
            if item.file_path is not None
        ]

    ctx.notify(f"[入库] 累积建版（分块 {chunk_size}/{chunk_overlap}）…")
    outcome = ingest_registered(
        ctx.db,
        ctx.save_dir,
        ctx.identity,
        downloaded=downloaded,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    if outcome.version is None:
        return ToolResult.failure(
            "没有可入库的文件：先 download_papers 下几篇，或确认 data/files 里还有已登记的 PDF。"
        )

    ctx.notify(f"[入库] 新版本 {outcome.version}：{outcome.papers} 篇 / {outcome.chunks} 块")
    titles_filled = _backfill_identities(ctx, outcome)
    lines = [
        f"入库完成：{outcome.papers} 篇 / {outcome.chunks} 块，新版本 {outcome.version}。",
        f"（累积建版：本批下载 {len(downloaded)} 篇 + save_dir 里已登记的其余 PDF 一起重解析）",
    ]
    if outcome.missing:
        lines.append(
            f"注意：{len(outcome.missing)} 篇的 PDF 已不在原路径，本版不包含它们。"
        )
    lines.append(
        "下一步：ask_library 可以直接提问，但**新版本第一次检索要先给全部块编码，"
        f"{outcome.chunks} 块大约需要 {max(1, round(outcome.chunks * 0.8 / 60))} 分钟**，"
        "期间没有输出，不是卡死。"
    )
    return ToolResult(
        True,
        "\n".join(lines),
        {
            "kb_version": outcome.version,
            "papers": outcome.papers,
            "chunks": outcome.chunks,
            "files": outcome.files,
            "missing": list(outcome.missing),
            "titles_filled": titles_filled,
        },
    )


def _match_papers(ctx: ToolContext, needle: str) -> list[tuple[str, str]]:
    """按标题片段在库里找论文，返回 ``[(paper_id, title)]``。

    只做子串匹配，不做模糊或语义匹配：标题记错时宁可让模型问清楚，也不要
    挑一个"最像的"——那会拿另一篇论文的全文去回答，而且整个过程看起来完全正常。
    """
    text = " ".join(needle.split()).lower()
    if not text:
        return []
    ids = [row["paper_id"] for row in ctx.kb.list_papers()]
    metadata = ctx.identity.load_metadata(ids)
    matches: list[tuple[str, str]] = []
    for paper_id in ids:
        info = metadata.get(paper_id)
        title = (info.title if info is not None and info.title else "") or ""
        if title and text in title.lower():
            matches.append((paper_id, title))
    return matches


def _known_titles(ctx: ToolContext, limit: int = 8) -> str:
    ids = [row["paper_id"] for row in ctx.kb.list_papers()]
    metadata = ctx.identity.load_metadata(ids)
    titles = [info.title for info in metadata.values() if info.title][:limit]
    return "；".join(title[:44] for title in titles) if titles else "（库里没有带标题的论文）"


def _ask(ctx: ToolContext, **arguments: Any) -> ToolResult:
    question = _text(arguments, "question", max_chars=1000)
    k = _integer(arguments, "k", default=ctx.k, minimum=1, maximum=30)
    mode = str(arguments.get("mode") or ctx.mode).strip().lower()
    if mode not in {"hybrid", "semantic", "bm25"}:
        raise ToolArgumentError(f"mode 只能是 hybrid/semantic/bm25，收到 {mode!r}")

    version = ctx.latest_version()
    if version is None:
        return ToolResult.failure("知识库是空的，没有可检索的内容。先找论文、下载、入库。")

    paper = _text(arguments, "paper", required=False, max_chars=200)
    paper_id: str | None = None
    paper_title: str | None = None
    if paper:
        matches = _match_papers(ctx, paper)
        if not matches:
            return ToolResult.failure(
                f"库里没有标题含「{paper}」的论文。现有的是：{_known_titles(ctx)}。"
                "用更短的标题片段重试，或先 library_status 看清单。"
            )
        if len(matches) > 1:
            listed = "；".join(title[:44] for _, title in matches[:6])
            return ToolResult.failure(
                f"「{paper}」匹配到 {len(matches)} 篇：{listed}。说得更具体一点。"
            )
        paper_id, paper_title = matches[0]

    from paper_evidence_qa.generation import DeepSeekChat
    from paper_evidence_qa.generation.service import AnswerGenerator
    from paper_evidence_qa.retrieval import BGEM3Embedder, Retriever, index_chunks
    from paper_evidence_qa.storage.vector_store import VectorStore

    if ctx._chat is None:
        ctx._chat = DeepSeekChat()
    if ctx._embedder is None:
        ctx.notify("[模型] 加载 BGE-M3（首次约 10 秒）…")
        ctx._embedder = BGEM3Embedder()
    if ctx._vector is None:
        ctx._vector = VectorStore(ctx.db)

    _, chunks = ctx.kb.load_kb(version)
    # 先算清"要补多少块"再动手：这一步是毫秒级的读，而后面那次 encode 是十几分钟。
    # 不先算，用户就只能盯着一个不动的光标猜还在不在跑（2026-12-03 实测就是这样）。
    pending = ctx._vector.pending_chunk_ids(
        version, [chunk.chunk_id for chunk in chunks], model_name=ctx._embedder.model_name
    )
    if pending:
        ctx.notify(encode_notice(pending=len(pending), total=len(chunks)))
    started = time.perf_counter()
    report = index_chunks(ctx._vector, ctx._embedder, chunks, kb_store=ctx.kb)
    if not report.is_noop:
        ctx.notify(
            f"[向量] 编码完成：{report.embedded} 块，用时 {time.perf_counter() - started:.0f} 秒"
        )

    if ctx._retriever is None or getattr(ctx._retriever, "kb_version", None) != version:
        ctx._retriever = Retriever(
            ctx.kb,
            ctx._vector,
            version,
            embedder=ctx._embedder,
            metadata_store=ctx.identity,
        )

    if paper_id is not None:
        # 先在全库排序、再按论文过滤 = 在这篇论文内部排序。余弦与 BM25 都是
        # 逐块独立打分，名次只看分数、不看论文归属，所以"全库前 N 名里属于它的
        # 那些，顺序就是篇内顺序"。反过来只取 k 条再过滤会漏：它的块可能整体
        # 排在别人后面，过滤完一条不剩，看起来像"这篇里没有相关内容"。
        paper_total = sum(1 for chunk in chunks if chunk.paper_id == paper_id)
        if paper_total == 0:
            return ToolResult.failure(
                f"《{paper_title}》在当前版本 {version} 里没有分块，可能入库没成功。"
            )
        # 库大了这里要换成底层按 paper 掩码检索；924 块全量排序是毫秒级，先这样。
        ranked = ctx._retriever.retrieve(question, mode=mode, k=len(chunks))
        hits = [hit for hit in ranked if hit.paper_id == paper_id][:k]
        scope = f"单篇《{paper_title}》{paper_total} 块中的 {len(hits)} 块"
    else:
        hits = ctx._retriever.retrieve(question, mode=mode, k=k)
        scope = f"全库 {len(hits)} 块"

    if not hits:
        if paper_id is not None:
            return ToolResult(
                True,
                f"《{paper_title}》里没有召回到与这个问题相关的段落。"
                "换个说法，或者问整篇的主题、方法、结论。",
                {
                    "refused": True,
                    "reason": "empty_recall",
                    "hits": 0,
                    "paper_id": paper_id,
                },
            )
        return ToolResult(
            True,
            "本地库里没有召回到任何相关段落，无法作答。"
            "可以换个说法，或者先检索并下载相关论文入库。",
            {"refused": True, "reason": "empty_recall", "hits": 0},
        )

    if ctx._generator is None:
        ctx._generator = AnswerGenerator(ctx._chat)
    result = ctx._generator.answer(question, hits)

    if result.answer.refused:
        return ToolResult(
            True,
            f"模型拒答：{result.answer.refusal_reason}。"
            f"（召回到 {len(hits)} 段，但证据不足以支撑回答）",
            {"refused": True, "reason": result.answer.refusal_reason, "hits": len(hits)},
        )

    labels = _citation_labels(result)
    number_of = {evidence.evidence_id: number for number, (evidence, _) in labels.items()}

    lines = [f"回答（{mode}, {scope}, 版本 {version}）：", result.answer.summary or ""]
    for claim in result.answer.claims:
        marks = "".join(f"[{number_of[i]}]" for i in claim.evidence_ids if i in number_of)
        lines.append(f"· {claim.text} {marks}".rstrip())

    lines.append("引用：")
    for number, (evidence, hit) in labels.items():
        quote = " ".join(evidence.quote.split())[:280]
        lines.append(f"  [{number}] {hit.citation_label}")
        lines.append(f"      「{quote}」")

    return ToolResult(
        True,
        "\n".join(lines),
        {
            "refused": False,
            "hits": len(hits),
            "paper_id": paper_id,
            "paper_title": paper_title,
            "scope": scope,
            "claims": len(result.answer.claims),
            "evidence": len(labels),
            "model": result.model,
            "prompt_tokens": result.prompt_tokens,
            "completion_tokens": result.completion_tokens,
        },
    )


def _short(text: str, limit: int) -> str:
    """压成一行并截断。表格里塞多行会把列宽彻底打乱。"""
    flat = " ".join(text.split())
    return flat if len(flat) <= limit else flat[: limit - 1] + "…"


def _blocker_label(view: Any) -> str:
    """阻断原因的人话。模型要能读懂"为什么下不了"，才说得清该不该换策略。"""
    from paper_evidence_qa.discover.view import BLOCKER_LABELS

    if view.blocker is None:
        return "可下"
    return BLOCKER_LABELS.get(view.blocker, view.blocker.value)


def _citation_labels(result: Any) -> dict[int, tuple[Any, Any]]:
    """编号 → (证据, 命中的块)。

    编号必须与**模型看到的编号**一致，也就是 ``used_hits`` 的顺序——正文里的
    ``[1]`` 和引用列表里的 ``[1]`` 因此指同一段。照 claims 出现顺序数会串号：
    断言可以反复引同一段，也可能只引第 3 段不引前两段。
    """
    from paper_evidence_qa.ids import deterministic_id

    by_evidence = {item.evidence_id: item for item in result.evidence}
    labels: dict[int, tuple[Any, Any]] = {}
    for number, hit in enumerate(result.used_hits, start=1):
        evidence = by_evidence.get(deterministic_id("evd", hit.chunk_id))
        if evidence is not None:
            labels[number] = (evidence, hit)
    return labels


# ---------------------------------------------------------------- 组装


SYSTEM_PROMPT = """你是「科研文献搜集与证据问答」助手，通过调用工具完成用户的任务。

你的工具：
- search_papers：在线检索论文候选，返回带编号的列表和"能否下载"及原因
- download_papers：按编号下载（编号只对最近一次检索有效，一次最多 10 篇）
- ingest_papers：把已下载的 PDF 解析入库，产生新的知识库版本
- ask_library：在本地知识库上带引用地回答研究问题；传 paper=标题片段就只查那一篇
- library_status：查看库里有多少论文

工作原则：
1. **先看再动**。用户说"帮我找论文"，就先 search_papers，然后把返回的候选表**原样贴出来**，
   不要不问就下载。不要加粗、不要改写成 - 列表、不要重排或重新编号——编号是下载句柄，
   改一位就会下错论文。表后面最多补一两句你自己的判断（哪篇值得看、为什么）。
2. **不要在文字里再问一遍"要不要下"**。download_papers / ingest_papers 在命令行里
   会自己弹确认（用户按 y/n），你再问一次只会让对话卡在原地。用户说了"下"就调工具。
3. **不要编造**。论文标题、编号、数字都只能来自工具返回值。工具没给的，就说没有。
4. **cite 来自 ask_library**。回答研究问题时用它，并保留 [n] 编号引用；
   它说拒答就是证据不足，不要自己补答案。
5. **别自己预测耗时**。只有工具返回里明确写了"要编码 N 块、约几分钟"，才把这句话转告用户；
   工具没提就说明向量已就绪，不要说"要等十几分钟"。
6. **问某一篇论文**（"这篇主要研究什么""发现了什么成果""它的局限是什么"）时，
   ask_library 传 paper=标题片段、k=15~20：整篇总结要覆盖引言和结论，k=10 通常只拿到方法段。
   标题记不准就问用户，不要挑一个看起来像的。
7. **检索词照用户的语言给，不要自动翻译**。用户说"搜强化学习的论文"就传「强化学习」，
   不要说成 reinforcement learning——那样返回的全是英文文献，中文期刊一篇都进不来，
   而用户没准要的就是中文。要英文文献时用户会自己说 English / 英文 / 顶会。

8. 用中文回答，简洁直接。候选表之外的说明控制在两句内。用户问"某篇为什么下不了"时，
   再调 search_papers 并传 include_blocked=true，别靠猜。

9. **结果少要解释原因**。可下载篇数远少于候选总数时（比如 69 篇只剩 2 篇），
   先用一句话说清"为什么只剩这些"（许可未知 / 无开放获取链接 / 同族重复），
   再给候选。只说"搜到 2 篇"会让用户以为检索坏了。
"""


def build_tools(ctx: ToolContext) -> list[Tool]:
    """组装五个工具。工具名的排序固定，便于 prompt 缓存命中。"""

    def make(handler: Callable[..., ToolResult]) -> Callable[..., ToolResult]:
        return handler

    return [
        Tool(
            name="library_status",
            description=(
                "查看本地知识库：有多少篇论文、多少块、当前版本号、已登记 PDF 数，"
                "并**列出论文标题**（一次最多 100 篇）。不联网。"
                "用户要看全部文献时就调这个；超过 100 篇时按返回里的 offset 再调一次拿剩下的。"
            ),
            parameters={
                "type": "object",
                "properties": {
                    "offset": {
                        "type": "integer",
                        "description": (
                            "从第几篇开始列（0 起，默认 0）。"
                            "上一次返回里说'还有 N 篇没列出来'时，传它给的 offset 继续看。"
                        ),
                    }
                },
                "required": [],
            },
            handler=lambda **kw: _status(ctx, **kw),
        ),
        Tool(
            name="search_papers",
            description=(
                "在线检索学术论文候选（arXiv/OpenAlex/Crossref/Semantic Scholar）。"
                "默认只返回**可下载**的候选，编号从 1 连续编号，列出年份、引用数、标题。"
                "可以原样贴给用户。不下载任何文件。编号只对本次检索有效。"
            ),
            parameters={
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": (
                            "检索词，**用用户提问的语言**，不要擅自翻译。用户说「强化学习」"
                            "就传「强化学习」，说 reinforcement learning 就传英文。"
                            "上游 OpenAlex/Crossref 的中文期刊记录足以支撑中文检索，"
                            "擅自译成英文会把中文文献整体丢掉。"
                        ),
                    },
                    "limit": {
                        "type": "integer",
                        "description": f"返回多少条候选，1~{MAX_SEARCH_LIMIT}，默认 20",
                    },
                    "oa_only": {
                        "type": "boolean",
                        "description": "只保留开放获取的候选，默认 false",
                    },
                    "include_blocked": {
                        "type": "boolean",
                        "description": (
                            "默认 false：只列可下载的。"
                            "用户问'为什么某篇下不了'时传 true，才会列出不可下载的及其具体原因。"
                        ),
                    },
                },
                "required": ["query"],
            },
            handler=make(lambda **kw: _search(ctx, **kw)),
        ),
        Tool(
            name="download_papers",
            description=(
                "按编号下载最近一次 search_papers 结果里的论文 PDF。"
                f"一次最多 {MAX_DOWNLOAD_PER_CALL} 篇。只有 can_download 为真的能下，"
                "其余会被跳过并给出原因。"
            ),
            parameters={
                "type": "object",
                "properties": {
                    "indices": {
                        "type": "array",
                        "items": {"type": "integer"},
                        "description": "要下载的编号，如 [3, 5]。必须是最近一次检索结果里的编号",
                    }
                },
                "required": ["indices"],
            },
            handler=make(lambda **kw: _download(ctx, **kw)),
        ),
        Tool(
            name="ingest_papers",
            description=(
                "把已下载的 PDF 解析、分块并写入知识库，产生一个新版本。"
                "会连带把 data/files 里所有已登记的 PDF 一起重解析（累积建版）。"
                "换分块大小做对照实验时改 chunk_size。"
            ),
            parameters={
                "type": "object",
                "properties": {
                    "chunk_size": {
                        "type": "integer",
                        "description": "每块字符数，默认 1200。常用 600/1200/2400",
                    },
                    "chunk_overlap": {
                        "type": "integer",
                        "description": "相邻块重叠字符数，默认 150，须小于 chunk_size",
                    },
                },
                "required": [],
            },
            handler=make(lambda **kw: _ingest(ctx, **kw)),
        ),
        Tool(
            name="ask_library",
            description=(
                "在本地知识库上回答研究问题，返回带 [n] 编号的引用。"
                "传 paper 就只在这一篇论文里找证据（问单篇的主题/方法/结论时用）。"
                "证据不足时会拒答——这是正确行为，不要据此自己编答案。"
            ),
            parameters={
                "type": "object",
                "properties": {
                    "question": {"type": "string", "description": "要问的问题"},
                    "paper": {
                        "type": "string",
                        "description": (
                            "只想问某一篇时传它的标题片段，如 'Lost in the Middle'。"
                            "不传就是全库检索。标题记不准就问用户，不要猜。"
                        ),
                    },
                    "k": {
                        "type": "integer",
                        "description": (
                            "召回多少段作证据，默认 10，1~30。"
                            "问单篇的'主要研究什么/有什么成果'这类整篇问题时给 15~20"
                        ),
                    },
                    "mode": {
                        "type": "string",
                        "enum": ["hybrid", "semantic", "bm25"],
                        "description": "召回方式，默认 hybrid（向量+关键词融合）",
                    },
                },
                "required": ["question"],
            },
            handler=make(lambda **kw: _ask(ctx, **kw)),
        ),
    ]


__all__ = [
    "MAX_DOWNLOAD_PER_CALL",
    "SYSTEM_PROMPT",
    "Tool",
    "ToolArgumentError",
    "ToolContext",
    "ToolRegistry",
    "ToolResult",
    "build_tools",
]
