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

MAX_COMPARE_PAPERS = 6
"""一次对比最多几篇论文。每篇 × 每个字段都是一次独立的单篇问答（各一次 DeepSeek 调用），
5 篇 × 3 字段 = 15 次；上限挡的是"把 20 篇全丢进来"这种会把一轮对话拖垮的请求。"""

MAX_COMPARE_FIELDS = 6

DEFAULT_COMPARE_FIELDS: tuple[str, ...] = ("方法", "数据集", "主要结果")
"""用户没说要比哪几项时用的默认字段组。"""

def encode_notice(*, pending: int, total: int) -> str:
    """编码前告诉用户：真正要编码几块、旧块已复用、进度实时可追踪。

    2026-12-19 起因：启用 GPU 后 BGE-M3 单块编码从 0.8 秒降到约 0.003 秒
    （实测 64 块 0.22 秒），同一份代码在 CPU/GPU 上差两个数量级。写死"每块 N 秒、
    约 M 分钟"必然在部分设备上骗人，还会把复用后被跳过的旧块也算进等待时间。
    于是改成只陈述可验证的事实（块数、复用、进度），时间交给实时进度通道。
    """
    return (
        f"[向量] 本版本 {total} 块，其中 {pending} 块待编码（其余旧块已跨版本复用），"
        "正在编码，进度实时可见…"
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
        use_hyde: bool | None = None,
    ) -> None:
        from paper_evidence_qa.retrieval.hyde import hyde_default_from_env

        self.db = str(db)
        self.save_dir = Path(save_dir)
        self.mailto = mailto
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.mode = mode
        self.k = k
        self.attempts = attempts
        self.timeout = timeout
        # 默认值可来自环境变量 PAPER_QA_HYDE；显式传参优先。非法环境值在构造时就报错
        self.use_hyde = hyde_default_from_env() if use_hyde is None else use_hyde
        self._notify = notify or (lambda message: print(message, file=sys.stderr))

        self.last_run: DiscoveryRun | None = None
        self.last_report: BatchReport | None = None
        self.downloaded_indices: set[int] = set()

        # 本轮请求的检索范围（由界面/接口显式设置，不由模型自行判断）：
        # - scope_category：用户选了已有类别（界面 chip 或 ask_library 的 collection 参数）；
        # - scope_custom：用户输入的自定义词，经 CategoryStore 解析成已有类别或临时范围；
        # - 两者都为 None 表示全库。
        self.scope_category: str | None = None
        self.scope_custom: str | None = None

        self._identity: Any = None
        self._kb: Any = None
        self._retrieval_store: Any = None
        self._answers: Any = None
        self._vector: Any = None
        self._embedder: Any = None
        self._retriever: Any = None
        self._generator: Any = None
        self._chat: Any = None
        self._hyde: Any = None
        self._categories: Any = None

    # ---------- 惰性资源 ----------

    def notify(self, message: str) -> None:
        self._notify(message)

    def set_scope(
        self,
        *,
        category: str | None = None,
        custom: str | None = None,
    ) -> None:
        """设置本轮检索范围。每次请求都要调用（都为 None 即重置为全库）。

        不在这里验证类别是否存在：验证放在 ``_ask`` 里，这样无效类别会以
        “明确失败并列出可选类别”的工具结果回给模型，而不是让 HTTP 请求报错。
        """
        self.scope_category = (category or "").strip() or None
        self.scope_custom = (custom or "").strip() or None

    @property
    def categories(self) -> Any:
        if self._categories is None:
            from paper_evidence_qa.storage.category_store import CategoryStore

            self._categories = CategoryStore(self.db)
        return self._categories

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

    @property
    def retrieval_store(self) -> Any:
        if self._retrieval_store is None:
            from paper_evidence_qa.storage.retrieval_store import RetrievalStore

            self._retrieval_store = RetrievalStore(self.db)
        return self._retrieval_store

    def latest_version(self) -> str | None:
        versions = self.kb.list_kb_versions()
        return versions[-1] if versions else None

    def close(self) -> None:
        for name in ("_answers", "_vector", "_kb", "_identity", "_retrieval_store", "_categories"):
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


# ---------------------------------------------------------------- 工具实现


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

    category_store = getattr(ctx, "categories", None)
    categories = category_store.list_categories() if category_store is not None else []
    category_line = ""
    if categories:
        category_line = "\n库内类别（检索范围）：" + "、".join(
            f"{item.label}（{item.paper_count} 篇）" for item in categories
        )

    content = (
        f"本地知识库：{total} 篇论文，{len(chunks)} 块，"
        f"当前版本 {version}，已登记 PDF {files} 个。\n"
        f"论文清单（{span}）：\n"
        + "\n".join(lines)
        + category_line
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
            "categories": [item.to_dict() for item in categories],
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


PREVIEW_ABSTRACT_CHARS = 1500
"""结构化预览里摘要的截断长度。界面预览用，够看懂是什么论文即可，避免把整页结果撑爆。"""


def _paper_links(
    *, pdf_url: str | None, doi: str | None, arxiv_id: str | None
) -> list[dict[str, str]]:
    """给界面生成可点击的文献链接（原文 PDF / DOI / arXiv）。只收 http(s) 链接。"""
    links: list[dict[str, str]] = []

    def add(label: str, url: str | None) -> None:
        if not url or not url.lower().startswith(("http://", "https://")):
            return
        if any(existing["url"] == url for existing in links):
            return
        links.append({"label": label, "url": url})

    add("原文 PDF", pdf_url)
    add("DOI", f"https://doi.org/{doi}" if doi else None)
    add("arXiv", f"https://arxiv.org/abs/{arxiv_id}" if arxiv_id else None)
    return links


def _paper_preview(view: Any, kept: Any) -> dict[str, Any]:
    """一条检索结果的结构化预览（界面卡片 + 预览弹窗的数据来源）。

    ``doi``/``arxiv_id`` 不在 ``CandidateView`` 里，要从对齐的 ``kept``（MergeResult）
    取；``_reindex`` 在 kept 与 views 不等长时会清空 kept——此时只是没有 DOI 链接，
    不能因此报错。
    """
    paper = getattr(kept, "paper", None)
    doi = getattr(paper, "doi", None)
    arxiv_id = getattr(paper, "arxiv_id", None)
    return {
        "index": view.index,
        "title": view.title,
        "year": view.year,
        "citations": view.citation_count,
        "can_download": view.can_download,
        "blocker": view.blocker.value if view.blocker else None,
        "blocker_label": _blocker_label(view),
        "blocker_detail": view.blocker_detail,
        "in_library": view.in_library,
        "venue": view.venue,
        "first_author": view.first_author,
        "author_count": view.author_count,
        "oa_status": view.oa_status,
        "license": view.license,
        "pdf_url": view.pdf_url,
        "doi": doi,
        "abstract": _short(view.abstract, PREVIEW_ABSTRACT_CHARS) if view.abstract else None,
        "links": _paper_links(pdf_url=view.pdf_url, doi=doi, arxiv_id=arxiv_id),
    }


def _search(ctx: ToolContext, **arguments: Any) -> ToolResult:
    query = _text(arguments, "query")
    # 默认只取开放获取 + 放宽候选数：中文查询里大量期刊没有 OA 链接，
    # 默认 oa_only=False 时「神经网络」40 篇候选只剩 4 篇可下载。让上游只返回
    # 有开放链接的、并多取候选，实测可下载 4 → 18。显式传值仍可覆盖这两个默认。
    limit = _integer(arguments, "limit", default=40, minimum=1, maximum=MAX_SEARCH_LIMIT)
    oa_only = bool(arguments.get("oa_only", True))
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
        # 列表要直接贴给人看："可下载"必须真的点得动，否则会出现
        # "标了可下载、下载却 404/403"。预检只读文件头，不落盘。
        check_links=True,
        # M10：每源一条检索记录落库，供复现与 M11 评估回溯。
        record_store=ctx.retrieval_store,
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

    # 结构化结果带上每条论文的预览信息与可点击链接（界面卡片/预览弹窗直接消费）。
    # 与 shown.views 一一对齐；kept 只在错位兜底时为空，此时 _paper_preview 退化为无 DOI。
    previews = [
        _paper_preview(view, shown.kept[pos] if pos < len(shown.kept) else None)
        for pos, view in enumerate(shown.views)
    ]

    return ToolResult(
        True,
        "\n".join(lines),
        {
            "query": query,
            "candidates": run.candidate_count,
            "shown": len(shown.views),
            "downloadable": [v.index for v in shown.views if v.can_download],
            "in_library": [v.index for v in shown.views if v.in_library],
            "views": previews,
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
        "下一步：ask_library 可以直接提问。首次检索会自动补齐新版本向量——"
        "旧块向量跨版本复用，只编码本次新增的块（GPU 加速下通常几秒），进度实时可见。"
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


def _ask(
    ctx: ToolContext,
    *,
    resolved_paper: tuple[str, str] | None = None,
    **arguments: Any,
) -> ToolResult:
    """在本地库上回答一个问题，附带 ``[n]`` 引用。

    ``resolved_paper`` 是供 ``_compare`` 复用的**内部参数**（paper_id, title）：
    标题解析已由调用方用 ``_match_papers`` 做完并消歧，这里不再二次匹配。
    ``ToolRegistry.execute`` 只放行 schema 里声明的参数名，模型传不进来。
    """
    question = _text(arguments, "question", max_chars=1000)
    k = _integer(arguments, "k", default=ctx.k, minimum=1, maximum=30)
    mode = str(arguments.get("mode") or ctx.mode).strip().lower()
    if mode not in {"hybrid", "semantic", "bm25"}:
        raise ToolArgumentError(f"mode 只能是 hybrid/semantic/bm25，收到 {mode!r}")
    raw_hyde = arguments.get("use_hyde", ctx.use_hyde)
    if not isinstance(raw_hyde, bool):
        raise ToolArgumentError(f"use_hyde 必须是 true/false，收到 {raw_hyde!r}")
    use_hyde = raw_hyde

    version = ctx.latest_version()
    if version is None:
        return ToolResult.failure("知识库是空的，没有可检索的内容。先找论文、下载、入库。")

    raw_collection = arguments.get("collection")
    if raw_collection is not None and not isinstance(raw_collection, str):
        raise ToolArgumentError(
            f"collection 必须是类别名字符串，收到 {type(raw_collection).__name__}"
        )
    requested = (raw_collection or "").strip() or None

    scope_kind: str | None = None
    scope_label: str | None = None
    scope_ids: tuple[str, ...] | None = None

    def _apply_category(category_label: str) -> ToolResult | None:
        """把 scope_* 设成该类别；类别不存在/为空时返回明确的失败结果。"""
        nonlocal scope_kind, scope_label, scope_ids
        category = ctx.categories.get_category(category_label)
        if category is None:
            known = "、".join(item.label for item in ctx.categories.list_categories())
            return ToolResult.failure(
                f"没有类别「{category_label}」。可选类别：{known or '（无）'}。"
                "不确定就问用户，不要猜，也不要自己造类别名。"
            )
        ids = tuple(ctx.categories.paper_ids_in(category.label))
        if not ids:
            return ToolResult(
                True,
                f"类别「{category.label}」下暂无文献，无法检索。换一个类别，或选「全部」。",
                {
                    "refused": True,
                    "reason": "empty_category",
                    "hits": 0,
                    "collection": {"kind": "category", "label": category.label, "papers": 0},
                },
            )
        scope_kind, scope_label, scope_ids = "category", category.label, ids
        return None

    # 范围的优先级：界面/请求显式选的 > 模型传来的 collection 参数。
    # 模型不能把用户已经选好的类别换掉——判错时用户看到的是"选了 A 却答了 B"。
    if ctx.scope_category:
        blocked = _apply_category(ctx.scope_category)
        if blocked is not None:
            return blocked
    elif ctx.scope_custom:
        resolution = ctx.categories.resolve(ctx.scope_custom)
        if resolution.kind == "category":
            blocked = _apply_category(resolution.category or ctx.scope_custom)
            if blocked is not None:
                return blocked
        elif resolution.kind == "keyword":
            matched_all = ctx.categories.find_papers(resolution.text)
            scope_kind = "custom"
            scope_label = f"自定义「{resolution.text}」"
            scope_ids = tuple(item.paper_id for item in matched_all)
        else:
            return ToolResult(
                True,
                f"自定义范围「{resolution.text}」在库里没有匹配的文献，无法检索。"
                "请换个词，或选择已有类别/全部。",
                {"refused": True, "reason": "empty_custom_scope", "hits": 0},
            )

    if requested is not None:
        if scope_kind is None:
            blocked = _apply_category(requested)
            if blocked is not None:
                return blocked
        else:
            extra = ctx.categories.get_category(requested)
            if extra is None or scope_kind != "category" or extra.label != scope_label:
                return ToolResult.failure(
                    f"用户已在界面选定检索范围「{scope_label}」，不能改成 collection=「{requested}」。"
                    "请直接在已选范围内回答；用户想换类别时请他在界面上点选。"
                )

    collection_trace = (
        {"kind": scope_kind, "label": scope_label, "papers": len(scope_ids)}
        if scope_ids is not None
        else None
    )

    paper = _text(arguments, "paper", required=False, max_chars=200)
    paper_id: str | None = None
    paper_title: str | None = None
    if resolved_paper is not None:
        # compare_papers 已经完成标题解析与消歧，直接用它的结论
        paper_id, paper_title = resolved_paper
        if scope_ids is not None and paper_id not in scope_ids:
            return ToolResult.failure(
                f"《{paper_title}》不在当前检索范围「{scope_label}」内。"
                "换一个类别/范围，或在界面上选「全部」再问。"
            )
    elif paper:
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
        if scope_ids is not None and paper_id not in scope_ids:
            return ToolResult.failure(
                f"《{paper_title}》不在当前检索范围「{scope_label}」内。"
                "换一个类别/范围，或在界面上选「全部」再问。"
            )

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
    # 进度提示交给 index_chunks 内部、跨版本复用之后触发——报的是真正要编码的块数。
    # 复用前用 pending_chunk_ids 估会把整版误报为待编码（2026-12-19 的 1504 块事件）。
    def _on_index(pending: int, total: int) -> None:
        ctx.notify(encode_notice(pending=pending, total=total))

    started = time.perf_counter()
    report = index_chunks(
        ctx._vector, ctx._embedder, chunks, kb_store=ctx.kb, notify=_on_index
    )
    if not report.is_noop:
        ctx.notify(
            f"[向量] 编码完成：{report.embedded} 块，用时 {time.perf_counter() - started:.0f} 秒"
        )

    if ctx._hyde is None:
        from paper_evidence_qa.retrieval.hyde import HyDEExpander

        # 这里只构造改写器，不调模型；真正调用发生在 retrieve(use_hyde=True)
        ctx._hyde = HyDEExpander(ctx._chat)
    if ctx._retriever is None or getattr(ctx._retriever, "kb_version", None) != version:
        ctx._retriever = Retriever(
            ctx.kb,
            ctx._vector,
            version,
            embedder=ctx._embedder,
            metadata_store=ctx.identity,
            hyde=ctx._hyde,
        )

    hypothesis: list[str] = []

    def _on_hypothesis(text: str) -> None:
        hypothesis.append(text)
        snippet = text if len(text) <= 80 else text[:80] + "…"
        ctx.notify(f"[HyDE] 假设段落：{snippet}")

    if use_hyde:
        ctx.notify("[HyDE] 用生成模型写假设段落…")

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
        ranked = ctx._retriever.retrieve(
            question,
            mode=mode,
            k=len(chunks),
            use_hyde=use_hyde,
            on_hypothesis=_on_hypothesis,
        )
        hits = [hit for hit in ranked if hit.paper_id == paper_id][:k]
        scope = f"单篇《{paper_title}》{paper_total} 块中的 {len(hits)} 块"
    else:
        retrieve_kwargs: dict[str, Any] = {
            "mode": mode,
            "k": k,
            "use_hyde": use_hyde,
            "on_hypothesis": _on_hypothesis,
        }
        if scope_ids is not None:
            retrieve_kwargs["paper_scope"] = scope_ids
        hits = ctx._retriever.retrieve(question, **retrieve_kwargs)
        scope = (
            f"{scope_label}（{len(scope_ids)} 篇）中 {len(hits)} 块"
            if scope_ids is not None
            else f"全库 {len(hits)} 块"
        )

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
        if scope_ids is not None:
            return ToolResult(
                True,
                f"在检索范围「{scope_label}」内没有召回到相关段落，无法作答。"
                "可以换个说法，切换到「全部」或其他类别再试。",
                {
                    "refused": True,
                    "reason": "empty_recall",
                    "hits": 0,
                    "collection": collection_trace,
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

    # 结构化留痕：每条断言引了哪几段证据、摘录是什么。
    # compare_papers 靠它把"每格 = 一条 Claim"拼成表格，不必再从正文文本里反解。
    claim_items: list[dict[str, Any]] = []
    for claim in result.answer.claims:
        cited_numbers: list[int] = []
        for evidence_id in claim.evidence_ids:
            number = number_of.get(evidence_id)
            if number is not None and number not in cited_numbers:
                cited_numbers.append(number)
        claim_items.append(
            {
                "text": claim.text,
                "evidence_ids": list(claim.evidence_ids),
                "citations": [
                    {
                        "number": number,
                        "evidence_id": labels[number][0].evidence_id,
                        "chunk_id": getattr(labels[number][1], "chunk_id", None),
                        "citation_label": labels[number][1].citation_label,
                        "quote": labels[number][0].quote,
                        "page_from": getattr(labels[number][1], "page_from", None),
                        "page_to": getattr(labels[number][1], "page_to", None),
                    }
                    for number in cited_numbers
                ],
            }
        )

    lines = [
        f"回答（{mode}{'，HyDE' if hypothesis else ''}, {scope}, 版本 {version}）：",
        result.answer.summary or "",
    ]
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
            "claim_items": claim_items,
            "model": result.model,
            "prompt_tokens": result.prompt_tokens,
            "completion_tokens": result.completion_tokens,
            "hyde": hypothesis[0] if hypothesis else None,
            "collection": collection_trace,
        },
    )


def _table_cell(text: str) -> str:
    """压成 Markdown 表格里安全的一格：单行、不含竖线（否则列会错位）。"""
    return " ".join(text.split()).replace("|", "／")


def _clip(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _unanswered_reason(data: dict[str, Any]) -> str:
    """把 ``_ask`` 的拒答原因翻成表格下方给人看的一句话。"""
    reason = str(data.get("reason") or "").strip()
    if reason == "empty_recall":
        return "未在该论文中召回到相关段落"
    if reason:
        return f"证据不足：{_clip(reason, 80)}"
    return "证据不足"


def _compare(ctx: ToolContext, **arguments: Any) -> ToolResult:
    """多篇论文横向对比表（只读）。

    不重写任何检索/生成逻辑：对**每篇论文的每个字段**各复用一次 ``_ask`` 的
    单篇限定问答（``resolved_paper`` 已解析好，不再重做标题匹配），把返回的
    ``claim_items`` 填进同一行。硬约束：

    - 每格 = 一条 ``Claim``（该字段问答里第一条带可定位引用的断言），``evidence_ids`` 非空；
    - 无引用 / 拒答的格子写 ``—`` 并记原因，绝不拿别的论文内容填；
    - 引用编号全表统一（同一证据块被多格引用只占一个号），清单里是原文逐字摘录。
    """
    raw_papers = arguments.get("papers")
    if raw_papers is None:
        raise ToolArgumentError(
            '缺少 papers：要对比的论文标题片段数组，如 '
            '["Lost in the Middle", "Dense X Retrieval"]'
        )
    if not isinstance(raw_papers, (list, tuple)):
        raise ToolArgumentError(
            'papers 应为标题片段数组，如 ["标题A", "标题B"]，'
            f"收到 {type(raw_papers).__name__}"
        )
    papers: list[str] = []
    for item in raw_papers:
        if not isinstance(item, str) or not item.strip():
            raise ToolArgumentError("papers 里每一项都必须是非空的标题片段字符串")
        text = " ".join(item.split())
        if len(text) > 200:
            raise ToolArgumentError(
                f"papers 里的标题片段过长（{len(text)} 字符），请精简到 200 以内"
            )
        papers.append(text)
    if not papers:
        raise ToolArgumentError("papers 为空，至少给 1 篇论文的标题片段")
    if len(papers) > MAX_COMPARE_PAPERS:
        raise ToolArgumentError(
            f"一次最多对比 {MAX_COMPARE_PAPERS} 篇，收到 {len(papers)} 篇；请分批对比"
        )

    raw_fields = arguments.get("fields")
    fields: list[str] = []
    if raw_fields is None:
        fields = list(DEFAULT_COMPARE_FIELDS)
    else:
        if not isinstance(raw_fields, (list, tuple)):
            raise ToolArgumentError(
                'fields 应为字段名数组，如 ["方法", "数据集", "主要结果"]'
            )
        for item in raw_fields:
            if not isinstance(item, str) or not item.strip():
                raise ToolArgumentError("fields 里每一项都必须是非空字符串")
            name = " ".join(item.split())
            if len(name) > 20:
                raise ToolArgumentError(f"字段名过长（{len(name)} 字符），请控制在 20 字以内")
            if name not in fields:
                fields.append(name)
        if not fields:
            raise ToolArgumentError("fields 为空；不指定字段就不要传 fields")
        if len(fields) > MAX_COMPARE_FIELDS:
            raise ToolArgumentError(
                f"一次最多对比 {MAX_COMPARE_FIELDS} 个字段，收到 {len(fields)} 个"
            )

    k = _integer(arguments, "k", default=ctx.k, minimum=1, maximum=30)
    mode = str(arguments.get("mode") or ctx.mode).strip().lower()
    if mode not in {"hybrid", "semantic", "bm25"}:
        raise ToolArgumentError(f"mode 只能是 hybrid/semantic/bm25，收到 {mode!r}")

    version = ctx.latest_version()
    if version is None:
        return ToolResult.failure(
            "知识库是空的，没有可对比的论文。先 search_papers 找论文、下载、入库。"
        )

    # 标题片段 → 唯一 paper_id：由代码查库（红线：模型只能给语义片段，不给 ID）
    resolved: list[tuple[str, str]] = []
    seen_ids: set[str] = set()
    for needle in papers:
        matches = _match_papers(ctx, needle)
        if not matches:
            return ToolResult.failure(
                f"库里没有标题含「{needle}」的论文。现有的是：{_known_titles(ctx)}。"
                "用更短的标题片段重试，或先 library_status 看清单。"
            )
        if len(matches) > 1:
            listed = "；".join(title[:44] for _, title in matches[:6])
            return ToolResult.failure(
                f"「{needle}」匹配到 {len(matches)} 篇：{listed}。说得更具体一点（多给几个词）。"
            )
        pid, title = matches[0]
        if pid in seen_ids:
            raise ToolArgumentError(f"论文《{title}》在 papers 里出现了两次，删掉重复项")
        seen_ids.add(pid)
        resolved.append((pid, title))

    citations: list[dict[str, Any]] = []
    citation_numbers: dict[str, int] = {}
    cells: list[dict[str, Any]] = []
    unanswered: list[dict[str, Any]] = []
    table_rows: list[tuple[str, list[str]]] = []

    for pid, title in resolved:
        row_texts: list[str] = []
        for name in fields:
            result = _ask(
                ctx,
                question=f"这篇论文的{name}是什么？",
                k=k,
                mode=mode,
                resolved_paper=(pid, title),
            )
            if not result.ok:
                # 范围外 / 该篇无分块等硬失败：整轮失败并回传原因，不编空格子
                return result

            reason: str | None = None
            selected: tuple[str, list[int], list[str]] | None = None
            if result.data.get("refused"):
                reason = _unanswered_reason(result.data)
            else:
                # 一格 = 一条 Claim：取该字段问答里第一条带可定位引用的断言。
                # 不把整段回答的 5~9 条断言全塞进格子——实测那样表格会宽成一堵墙，
                # 而且一格多断言会让"这格到底出自哪句话"变得说不清。
                for item in result.data.get("claim_items") or []:
                    text = str(item.get("text") or "").strip()
                    cites = [
                        cit
                        for cit in (item.get("citations") or [])
                        if cit.get("evidence_id")
                    ]
                    if not text or not cites:
                        continue
                    nums: list[int] = []
                    for cit in cites:
                        evidence_id = cit["evidence_id"]
                        number = citation_numbers.get(evidence_id)
                        if number is None:
                            number = len(citations) + 1
                            citation_numbers[evidence_id] = number
                            citations.append(
                                {
                                    "number": number,
                                    "evidence_id": evidence_id,
                                    "paper_id": pid,
                                    "paper_title": title,
                                    "chunk_id": cit.get("chunk_id"),
                                    "citation_label": cit.get("citation_label") or title,
                                    "quote": cit.get("quote") or "",
                                    "page_from": cit.get("page_from"),
                                    "page_to": cit.get("page_to"),
                                }
                            )
                        if number not in nums:
                            nums.append(number)
                    if nums:
                        selected = (text, nums, list(item.get("evidence_ids") or []))
                        break
                if selected is None:
                    reason = "证据不足：没有可定位引用的断言"

            claim_records: list[dict[str, Any]] = []
            if selected is not None:
                text, nums, evidence_ids = selected
                marks = "".join(f"[{n}]" for n in nums)
                cell_text = _clip(_table_cell(text), 120) + marks
                cell_numbers = nums
                claim_records = [
                    {"text": text, "evidence_ids": evidence_ids, "citations": nums}
                ]
            else:
                cell_text = "—"
                cell_numbers = []
                reason = reason or "证据不足"
                unanswered.append(
                    {
                        "paper_id": pid,
                        "paper_title": title,
                        "field": name,
                        "reason": reason,
                    }
                )
            row_texts.append(cell_text)
            cells.append(
                {
                    "paper_id": pid,
                    "paper_title": title,
                    "field": name,
                    "text": cell_text,
                    "citations": cell_numbers,
                    "claims": claim_records,
                    "reason": reason,
                }
            )
        table_rows.append((title, row_texts))

    lines = [
        f"论文对比表（{len(resolved)} 篇 × {len(fields)} 个字段，版本 {version}）：",
        "| 论文 | " + " | ".join(_table_cell(name) for name in fields) + " |",
        "| --- | " + " | ".join("---" for _ in fields) + " |",
    ]
    for row_title, row_texts in table_rows:
        lines.append(f"| {_table_cell(_clip(row_title, 56))} | " + " | ".join(row_texts) + " |")

    lines.append("")
    lines.append("引用清单：")
    for item in citations:
        excerpt = _clip(_table_cell(item["quote"]), 200)
        lines.append(f"  [{item['number']}] {item['citation_label']}「{excerpt}」")

    if unanswered:
        lines.append("")
        lines.append("未答出的格子（表内记为 —，原因如下）：")
        for item in unanswered:
            lines.append(f"  - 《{_clip(item['paper_title'], 50)}》· {item['field']}：{item['reason']}")

    return ToolResult(
        True,
        "\n".join(lines),
        {
            "kb_version": version,
            "papers": [{"paper_id": pid, "title": title} for pid, title in resolved],
            "fields": fields,
            "table": {
                "columns": ["论文", *fields],
                "rows": [[row_title, *row_texts] for row_title, row_texts in table_rows],
            },
            "cells": cells,
            "citations": citations,
            "unanswered": unanswered,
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
- ask_library：在本地知识库上带引用地回答研究问题；传 paper=标题片段就只查那一篇；
  传 collection=类别名就只在该类别内查（类别清单以 library_status 返回为准）
- compare_papers：给多篇论文做横向对比表（同样的字段、每格带 [n] 引用、表下有原文摘录）
- library_status：查看库里有多少论文、有哪些检索类别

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
   先用一句话说清"为什么只剩这些"（许可未知 / 无开放获取链接 / 链接打不开 / 同族重复），
   再给候选。只说"搜到 2 篇"会让用户以为检索坏了。

10. **检索范围（类别）**。用户在界面上选好的类别或自定义范围由系统自动生效，
   工具返回里会写「范围：…」——按那个范围答，不要再用 collection 改它。
   只有用户口头说"只看 X 类"时才传 collection=X，且 X 必须是 library_status 列出的
   已有类别名；没有这个类别就如实说没有，不要自己造类别名。

11. **多篇横向对比用 compare_papers**。用户想把几篇论文按同样的几项（方法/数据集/
   主要结果等）放在一张表里比，或说"这几篇各自用了什么方法"时，调 compare_papers：
   papers 传能唯一定位的标题片段，fields 照用户说的字段（没说就用默认字段组）。
   把返回的 Markdown 表原样贴出，保留引用清单和"—"的原因：不要自己补空格子，
   不要把 — 改成猜测内容，不要删掉 [n]。
"""


def build_tools(ctx: ToolContext) -> list[Tool]:
    """组装工具。工具名的排序固定，便于 prompt 缓存命中。"""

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
                "默认只返回**可下载**的候选（合规通过，且检索时逐个探测过链接能打开；"
                "打不开的归入不可下载原因「链接打不开」），编号从 1 连续编号，列出年份、引用数、标题。"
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
                        "description": f"返回多少条候选，1~{MAX_SEARCH_LIMIT}，默认 40",
                    },
                    "oa_only": {
                        "type": "boolean",
                        "description": "只保留开放获取的候选，默认 true（中文查询大量期刊无 OA 链接，放开只会得到一堆下不了的）",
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
                "传 paper 就只在这一篇论文里找证据（问单篇的主题/方法/结论时用）；"
                "传 collection=类别名就只在该类别内检索。"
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
                    "collection": {
                        "type": "string",
                        "description": (
                            "只在这个类别内检索，传 library_status 返回的类别显示名"
                            "（如 'RAG 与长上下文'、'自动驾驶'）。不传：沿用界面已选范围或全库。"
                            "不要传不存在的类别名；不确定有哪些类别就先调 library_status。"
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
                    "use_hyde": {
                        "type": "boolean",
                        "description": (
                            "是否开启 HyDE：先让模型写一段假设性的论文段落，再用它做向量召回。"
                            "问题口语化、很短，或与论文用语差距大时设为 true 往往能召回更相关的段落；"
                            "默认关闭（也可由环境变量 PAPER_QA_HYDE 设默认值）"
                        ),
                    },
                },
                "required": ["question"],
            },
            handler=make(lambda **kw: _ask(ctx, **kw)),
        ),
        Tool(
            name="compare_papers",
            description=(
                "给几篇论文做横向对比表：对每篇论文用同一组字段（如方法/数据集/主要结果）"
                "各做一次限定在该篇内的带引用问答，输出 Markdown 表格，每格带 [n] 引用，"
                "表下附引用清单（原文逐字摘录 + 页码）。某篇答不出的格子记 — 并注明原因。"
                "只读，不联网、不下载。返回的表格可原样贴给用户。"
            ),
            parameters={
                "type": "object",
                "properties": {
                    "papers": {
                        "type": "array",
                        "items": {"type": "string"},
                        "minItems": 1,
                        "maxItems": MAX_COMPARE_PAPERS,
                        "description": (
                            f"要对比的论文标题片段数组（1~{MAX_COMPARE_PAPERS} 篇），"
                            "如 ['Lost in the Middle', 'Dense X Retrieval']。"
                            "标题记不准先 library_status 看清单，或问用户，不要猜。"
                        ),
                    },
                    "fields": {
                        "type": "array",
                        "items": {"type": "string"},
                        "minItems": 1,
                        "maxItems": MAX_COMPARE_FIELDS,
                        "description": (
                            f"要对比的字段名数组（1~{MAX_COMPARE_FIELDS} 个），"
                            "如 ['方法', '数据集', '主要结果']。"
                            "不传就用默认字段组（方法/数据集/主要结果）。"
                        ),
                    },
                    "k": {
                        "type": "integer",
                        "description": "每个字段召回多少段作证据，默认同 ask_library，1~30",
                    },
                    "mode": {
                        "type": "string",
                        "enum": ["hybrid", "semantic", "bm25"],
                        "description": "召回方式，默认 hybrid（向量+关键词融合）",
                    },
                },
                "required": ["papers"],
            },
            handler=make(lambda **kw: _compare(ctx, **kw)),
        ),
    ]


__all__ = [
    "DEFAULT_COMPARE_FIELDS",
    "MAX_COMPARE_FIELDS",
    "MAX_COMPARE_PAPERS",
    "MAX_DOWNLOAD_PER_CALL",
    "SYSTEM_PROMPT",
    "Tool",
    "ToolArgumentError",
    "ToolContext",
    "ToolRegistry",
    "ToolResult",
    "build_tools",
]
