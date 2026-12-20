"""FastAPI 应用（REST 契约 + 单页界面）。

契约基础路径 ``/api/v1/paper-qa-tasks``（见 AGENTS.md / doc/接口与字段.md）。
这一层刻意做薄：每个请求构造一个 ToolRegistry（内含一个 ToolContext），调用
``execute`` 后把 ``ToolResult`` 原样转成 JSON。检索、下载、生成、留痕的全部
逻辑都在既有工具里，REST 不重写一行——保证"HTTP 调到的"和"对话里调到的"
是同一套行为。

## 会话（session_id）为什么必须存在

``download_papers`` 的编号指向 ``ctx.last_run``——那是最近一次 ``search_papers``
留在**内存**里的候选快照。若每个 HTTP 请求都新建 ctx，检索和下载之间快照就断了，
下载必然报"还没有可用的检索结果"。所以界面请求带 ``session_id``，服务端用
``SessionStore`` 让同一会话复用同一 ctx；不传时保持旧的每请求新建行为（向后兼容）。

## 有界与释放

会话是有界的 LRU（``MAX_SESSIONS``）。超出时淘汰最久未用的 registry，调用其
``close()`` 释放 DB 连接与已加载的模型。界面关闭标签页时应主动调 DELETE 清理。

## 为什么任务同步执行

工具都是同步的、带最大预算与轮次。异步任务队列会引入无界状态，破坏可复现。
同步执行 + 明确返回，符合"确定性规则由代码执行"的约束。
"""

from __future__ import annotations

import threading
from collections import OrderedDict
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any, Callable

from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from paper_evidence_qa.agent.followups import FollowUpError
from paper_evidence_qa.api.progress import (
    ProgressStore,
    current_progress,
    emit,
)
from paper_evidence_qa.generation.chat import ToolCall

MAX_SESSIONS = 32
"""单进程最多保留多少个会话上下文。超出时淘汰最久未用的，释放其连接与模型。"""


class SessionStore:
    """session_id → registry 的有界 LRU。

    同一 session 复用同一 registry（也就复用同一 ctx），检索→下载→入库→问答
    才能串成一条链。不同 session 各用各的，互不串号。线程安全：FastAPI 的
    sync 端点跑在线程池里，多个请求会并发访问。
    """

    def __init__(self, factory: Callable[[], Any], max_sessions: int = MAX_SESSIONS) -> None:
        self._factory = factory
        self._max = max_sessions
        self._sessions: OrderedDict[str, Any] = OrderedDict()
        self._lock = threading.Lock()

    def get(self, session_id: str) -> Any:  # noqa: ANN401
        with self._lock:
            if session_id in self._sessions:
                self._sessions.move_to_end(session_id)
                return self._sessions[session_id]
            registry = self._factory()
            self._sessions[session_id] = registry
            while len(self._sessions) > self._max:
                _, oldest = self._sessions.popitem(last=False)
                self._close(oldest)
            return registry

    def peek(self, session_id: str) -> Any | None:  # noqa: ANN401
        """只查不建：不存在返回 ``None``。追问建议这类可选增强不该因为查询而新建 agent。"""
        with self._lock:
            return self._sessions.get(session_id)

    def close(self, session_id: str) -> bool:
        with self._lock:
            registry = self._sessions.pop(session_id, None)
        if registry is None:
            return False
        self._close(registry)
        return True

    @staticmethod
    def _close(registry: Any) -> None:  # noqa: ANN401
        closer = getattr(registry, "close", None)
        if closer is not None:
            closer()


class TaskRequest(BaseModel):
    tool: str = Field(min_length=1, description="工具名，见 /api/v1/paper-qa-tasks/tools")
    arguments: dict[str, Any] = Field(default_factory=dict)
    request_id: str | None = None
    session_id: str | None = Field(
        default=None,
        description=(
            "会话 id。带它则同一会话复用同一上下文——检索的编号只有在这种会话里"
            "才能用于下载。不传则每请求新建（无状态，但下载会失败）。"
        ),
    )


class TaskResponse(BaseModel):
    ok: bool
    content: str
    data: dict[str, Any] = Field(default_factory=dict)
    tool: str


class ChatRequest(BaseModel):
    message: str = Field(min_length=0, description="用户这句话；空白视为业务失败")
    session_id: str | None = Field(
        default=None,
        description="对话会话 id。带它则复用同一 ChatAgent（含对话记忆），支持多轮指代。",
    )
    collection: str | None = Field(
        default=None,
        description="界面选中的类别显示名（如「RAG 与长上下文」）。与 custom_scope 互斥；都为 None 表示全库。",
    )
    custom_scope: str | None = Field(
        default=None,
        description="用户自定义检索词（由 /categories/resolve 判定为 keyword 后传入，仅本次生效）。",
    )


class CategoryRef(BaseModel):
    label: str
    paper_count: int = 0


class CategoryInfo(CategoryRef):
    aliases: list[str] = Field(default_factory=list)
    source: str = "seed"


class CategoryListResponse(BaseModel):
    categories: list[CategoryInfo] = Field(default_factory=list)


class CategoryResolveRequest(BaseModel):
    text: str = Field(min_length=1, max_length=40, description="用户输入的自定义类别词")


class MatchedPaperInfo(BaseModel):
    paper_id: str
    title: str | None = None
    year: int | None = None
    matched_chunks: int = 0


class CategoryResolveResponse(BaseModel):
    kind: str = "none"
    text: str = ""
    category: CategoryRef | None = None
    matched_papers: list[MatchedPaperInfo] = Field(default_factory=list)
    matched_count: int = 0
    message: str = ""


class CategoryCreateRequest(BaseModel):
    label: str = Field(min_length=1, max_length=100, description="新类别的显示名（1–20 字，超长由 CategoryStore 返回明确失败）")
    paper_ids: list[str] = Field(min_length=1, description="归入该类别的论文；至少 1 篇")
    aliases: list[str] = Field(default_factory=list)


class CategoryCreateResponse(BaseModel):
    ok: bool
    message: str
    category: CategoryRef | None = None


class PaperLink(BaseModel):
    """文献卡片上的一个可点击链接（原文 PDF / DOI / arXiv）。"""

    label: str
    url: str


class PaperPreview(BaseModel):
    """检索结果里一篇论文的预览数据（界面卡片与预览弹窗使用）。"""

    index: int
    title: str
    year: int | None = None
    venue: str | None = None
    first_author: str | None = None
    author_count: int = 0
    citation_count: int | None = None
    abstract: str | None = None
    doi: str | None = None
    in_library: bool = False
    can_download: bool = True
    links: list[PaperLink] = Field(default_factory=list)


class ChatResponse(BaseModel):
    ok: bool
    reply: str
    tool: str = "chat"
    steps: list[dict[str, Any]] = Field(default_factory=list)
    stop_note: str = ""
    papers: list[PaperPreview] = Field(default_factory=list)


class FollowUpRequest(BaseModel):
    session_id: str = Field(min_length=1, description="刚结束一轮对话的会话 id")


class FollowUpResponse(BaseModel):
    """追问建议（灵感，不是证据）。失败时 ``ok=false`` + ``message``，建议为空列表。"""

    ok: bool = True
    suggestions: list[str] = Field(default_factory=list)
    message: str = ""


class ProgressResponse(BaseModel):
    """GET /chat/progress 的快照。字段与 ProgressState.snapshot() 对齐。"""

    phase: str = "idle"
    detail: str = ""
    events: list[str] = Field(default_factory=list)
    done: bool = False
    updated_at: float = 0.0


def _papers_from_turn(turn: Any) -> list[PaperPreview]:  # noqa: ANN401
    """取本轮对话最后一次成功的 ``search_papers`` 结果，转成界面用的文献预览。

    一次对话可能检索多次（如中文查询失败后换英文再搜），用户看到的是**最后一份**
    编号表；卡片必须与它对得上，所以取最后一份而非拼接。没有检索的对话返回空列表。
    """
    papers: list[PaperPreview] = []
    for step in turn.steps:
        for item in step.executions:
            if item.name != "search_papers" or not item.result.ok:
                continue
            views = item.result.data.get("views") or []
            parsed: list[PaperPreview] = []
            for v in views:
                if not isinstance(v, dict):
                    continue
                links = [
                    PaperLink(label=str(link.get("label", "")), url=str(link.get("url", "")))
                    for link in (v.get("links") or [])
                    if isinstance(link, dict) and link.get("url")
                ]
                parsed.append(
                    PaperPreview(
                        index=int(v.get("index", 0)),
                        title=str(v.get("title", "")),
                        year=v.get("year"),
                        venue=v.get("venue"),
                        first_author=v.get("first_author"),
                        author_count=v.get("author_count") or 0,
                        citation_count=v.get("citations"),
                        abstract=v.get("abstract"),
                        doi=v.get("doi"),
                        in_library=bool(v.get("in_library")),
                        can_download=bool(v.get("can_download", True)),
                        links=links,
                    )
                )
            if parsed:
                papers = parsed
    return papers


def _serialize_turn(turn: Any) -> ChatResponse:  # noqa: ANN401
    """把 AgentTurn 手动摊成 JSON——它嵌套 dataclass，不能直接 asdict。"""
    steps: list[dict[str, Any]] = []
    for step in turn.steps:
        tools = []
        for item in step.executions:
            tools.append(
                {
                    "name": item.name,
                    "ok": item.result.ok,
                    "content": item.result.content[:300],
                }
            )
        steps.append({"number": step.number, "text": step.text, "tools": tools})
    return ChatResponse(
        ok=turn.ok,
        reply=turn.reply,
        steps=steps,
        stop_note=getattr(turn, "stop_note", ""),
        papers=_papers_from_turn(turn),
    )


def create_app(
    registry_factory: Callable[[], Any] | None = None,
    *,
    agent_factory: Callable[[], Any] | None = None,
    category_factory: Callable[[], Any] | None = None,
    max_sessions: int = MAX_SESSIONS,
    progress_store: ProgressStore | None = None,
) -> FastAPI:
    """构造应用。两个 factory 都可注入替身：

    - ``registry_factory``：每会话一个 ToolRegistry（工具直调端点用）。
    - ``agent_factory``：每会话一个 ChatAgent（对话端点用，含对话记忆）。

    默认工厂延迟到请求时导入，避免 import 本模块就触发重依赖（DeepSeek / BGE-M3）。
    两者都挂 ``close`` 指向 ctx.close，供会话淘汰/关闭时释放资源。
    """
    app = FastAPI(title="科研文献搜集与证据问答 Agent", version="0.1.0")
    base = "/api/v1/paper-qa-tasks"

    def default_factory() -> Any:  # noqa: ANN401
        from paper_evidence_qa.agent.tools import ToolContext, ToolRegistry, build_tools

        ctx = ToolContext(db="data/kb.sqlite3")
        registry = ToolRegistry(build_tools(ctx))
        registry.close = ctx.close  # type: ignore[attr-defined]
        return registry

    def default_agent_factory() -> Any:  # noqa: ANN401
        from paper_evidence_qa.agent.chat_loop import build_agent
        from paper_evidence_qa.agent.tools import ToolContext
        from paper_evidence_qa.env import load_dotenv

        load_dotenv()  # 读 .env 的 DEEPSEEK_API_KEY；入口才读，核心库只读环境变量
        # notify/trace 都接到 emit：它运行时读 ContextVar，拿当前 chat 会话的缓冲。
        # 工厂本身无 session 参数，靠 ContextVar 区分会话——这样所有会话共用一套工厂代码。
        ctx = ToolContext(db="data/kb.sqlite3", notify=emit)
        agent = build_agent(ctx, trace=emit)
        agent.close = ctx.close  # type: ignore[attr-defined]
        return agent

    def default_category_factory() -> Any:  # noqa: ANN401
        from paper_evidence_qa.storage.category_store import CategoryStore

        return CategoryStore("data/kb.sqlite3")

    factory = registry_factory or default_factory
    agent_maker = agent_factory or default_agent_factory
    category_maker = category_factory or default_category_factory
    sessions = SessionStore(factory, max_sessions=max_sessions)
    agent_sessions = SessionStore(agent_maker, max_sessions=max_sessions)
    progress = progress_store or ProgressStore(max_sessions=max_sessions)
    ui_path = Path(__file__).resolve().parent / "static" / "index.html"

    @app.get("/", include_in_schema=False)
    def index() -> FileResponse:
        """单页界面。零外部依赖，断网可用。"""
        return FileResponse(ui_path, media_type="text/html; charset=utf-8")

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get(f"{base}/tools")
    def list_tools() -> dict[str, Any]:
        registry = factory()
        specs = registry.specs()
        return {
            "tools": list(registry.names),
            "specs": [asdict(spec) if is_dataclass(spec) else spec for spec in specs],
        }

    @app.post(base, response_model=TaskResponse)
    def execute_task(req: TaskRequest) -> TaskResponse:
        registry = sessions.get(req.session_id) if req.session_id else factory()
        call = ToolCall(
            id=req.request_id or "rest",
            name=req.tool,
            arguments=req.arguments,
        )
        result = registry.execute(call)
        return TaskResponse(
            ok=result.ok,
            content=result.content,
            data=result.data,
            tool=req.tool,
        )

    @app.post(f"{base}/chat", response_model=ChatResponse)
    def chat(req: ChatRequest) -> ChatResponse:
        """对话式端点：发一句话，Agent 自己决定调工具，返回综合回答。

        这是界面实际使用的端点。带 session_id 时复用同一 ChatAgent（含对话记忆），
        空消息是业务失败（ok=false），不抛 HTTP 错误。模型/配置异常向上抛，不伪装成
        拒答——与 chat_loop 的冻结决策一致。
        """
        message = req.message.strip()
        if not message:
            return ChatResponse(ok=False, reply="消息不能为空")
        collection = (req.collection or "").strip() or None
        custom_scope = (req.custom_scope or "").strip() or None
        if collection and custom_scope:
            return ChatResponse(
                ok=False, reply="检索范围只能选一种：已有类别或自定义词，不能同时传"
            )
        agent = agent_sessions.get(req.session_id) if req.session_id else agent_maker()

        # 每轮都设置（都为 None 即重置为全库）；范围是请求级约束，不靠模型记忆。
        scope_setter = getattr(agent, "set_scope", None)
        if callable(scope_setter):
            scope_setter(category=collection, custom=custom_scope)

        # 无 session 时不建进度缓冲（无状态调用）= emit 空操作，行为向后兼容。
        if req.session_id:
            state = progress.get_or_create(req.session_id)
            # 同一会话的下一轮对话：清空上一轮的轨迹与完成态，从头记录。
            state.events.clear()
            state.done = False
            state.phase = "thinking"
            state.detail = ""
            token = current_progress.set(state)
        else:
            token = None
        try:
            turn = agent.say(message)
        finally:
            if req.session_id:
                progress.finish(req.session_id)
                current_progress.reset(token)  # type: ignore[arg-type]
        return _serialize_turn(turn)

    # ------------------------------------------------------------ 检索范围（类别）

    @app.get(f"{base}/categories", response_model=CategoryListResponse)
    def list_categories() -> CategoryListResponse:
        """界面类别 chips 的数据源：只返回至少有一篇论文的类别。"""
        store = category_maker()
        try:
            items = store.list_categories()
            return CategoryListResponse(
                categories=[
                    CategoryInfo(
                        label=item.label,
                        paper_count=item.paper_count,
                        aliases=list(item.aliases),
                        source=item.source,
                    )
                    for item in items
                ]
            )
        finally:
            store.close()

    @app.post(f"{base}/categories/resolve", response_model=CategoryResolveResponse)
    def resolve_category(req: CategoryResolveRequest) -> CategoryResolveResponse:
        """解析自定义词：已有类别 / 匹配到若干论文 / 无命中。

        三种结果都返回 200，由 ``kind`` 区分——前端据此展示"直接用已有类别"、
        "临时检索或存为新类别"或"没有匹配，请改词"。
        """
        store = category_maker()
        try:
            try:
                resolution = store.resolve(req.text)
            except ValueError as exc:
                return CategoryResolveResponse(
                    kind="none", text=req.text, message=str(exc)
                )
            if resolution.kind == "category":
                message = (
                    f"命中已有类别「{resolution.category}」"
                    f"（{resolution.category_paper_count} 篇）"
                )
            elif resolution.kind == "keyword":
                message = f"标题或正文含「{resolution.text}」的论文 {resolution.matched_count} 篇"
            else:
                message = "库里没有匹配的文献；换个词试试，或选择已有类别。"
            payload = resolution.to_dict()
            return CategoryResolveResponse(
                kind=payload["kind"],
                text=payload["text"],
                category=(
                    CategoryRef(**payload["category"])
                    if payload["category"] is not None
                    else None
                ),
                matched_papers=[MatchedPaperInfo(**item) for item in payload["matched_papers"]],
                matched_count=payload["matched_count"],
                message=message,
            )
        finally:
            store.close()

    @app.post(f"{base}/categories", response_model=CategoryCreateResponse)
    def create_category(req: CategoryCreateRequest) -> CategoryCreateResponse:
        """用户新建类别：必须绑定至少 1 篇论文；同名/同义/别名冲突会明确失败。"""
        store = category_maker()
        try:
            try:
                created = store.create_category(
                    req.label, req.paper_ids, aliases=req.aliases
                )
            except ValueError as exc:
                return CategoryCreateResponse(ok=False, message=str(exc))
            return CategoryCreateResponse(
                ok=True,
                message=f"已新建类别「{created.label}」，归入 {created.paper_count} 篇论文",
                category=CategoryRef(label=created.label, paper_count=created.paper_count),
            )
        finally:
            store.close()

    @app.get(f"{base}/chat/progress", response_model=ProgressResponse)
    def chat_progress(session_id: str) -> ProgressResponse:
        """只读进度快照。前端轮询用它把"思考中…"换成真实阶段。

        未建立的 session 返回空快照（phase=idle、done=false），不是 404——
        界面可能在 chat 请求真正开始轮询前就先问一次。
        """
        state = progress.get(session_id)
        if state is None:
            return ProgressResponse()
        return ProgressResponse(**state.snapshot())

    @app.post(f"{base}/chat/followups", response_model=FollowUpResponse)
    def chat_followups(req: FollowUpRequest) -> FollowUpResponse:
        """为刚结束的一轮对话生成追问建议（独立一次模型调用）。

        单独成端点而不是并进 ``/chat``：回答先显示，建议晚 1~3 秒补上，不拖慢主回答；
        模型失败/输出不合格只让建议返回 ``ok=false`` + 原因，不影响已给出的回答。
        只认已存在的会话（``peek``）——没有对话记录时不新建 agent。
        """
        agent = agent_sessions.peek(req.session_id)
        if agent is None:
            return FollowUpResponse(
                ok=False, message="该会话还没有对话记录，先说一句话再请求追问建议"
            )
        suggester = getattr(agent, "suggest_followups", None)
        if not callable(suggester):
            return FollowUpResponse(ok=False, message="当前 Agent 不支持追问建议")
        try:
            items = suggester()
        except FollowUpError as exc:
            return FollowUpResponse(ok=False, message=str(exc))
        if not items:
            return FollowUpResponse(ok=False, message="还没有可追问的回答")
        return FollowUpResponse(ok=True, suggestions=list(items))

    @app.delete(f"{base}/sessions/{{session_id}}")
    def close_session(session_id: str) -> dict[str, bool]:
        """界面关闭/重置时主动释放该会话的连接与模型（三个 store 都清）。"""
        a = agent_sessions.close(session_id)
        r = sessions.close(session_id)
        progress.close(session_id)
        return {"closed": a or r}

    return app


# ASGI 入口：uvicorn paper_evidence_qa.api.app:app
app = create_app()

__all__ = [
    "CategoryCreateRequest",
    "CategoryCreateResponse",
    "CategoryInfo",
    "CategoryListResponse",
    "CategoryRef",
    "CategoryResolveRequest",
    "CategoryResolveResponse",
    "ChatRequest",
    "ChatResponse",
    "FollowUpRequest",
    "FollowUpResponse",
    "MatchedPaperInfo",
    "SessionStore",
    "TaskRequest",
    "TaskResponse",
    "app",
    "create_app",
]
