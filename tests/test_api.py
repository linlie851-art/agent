"""REST 层测试（M10 收尾）。

用 FastAPI TestClient + 注入的假 ToolContext，不联网、不加载模型、不碰真实库。
验证：工具清单可查、未知工具返回明确失败、工具参数透传、结果结构稳定。
"""

from __future__ import annotations

import pytest

fastapi = pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from paper_evidence_qa.agent.tools import Tool, ToolRegistry, ToolResult  # noqa: E402
from paper_evidence_qa.generation.chat import ToolCall  # noqa: E402
from paper_evidence_qa.api.app import create_app  # noqa: E402


class FakeRegistry:
    """替身：记录被执行的 ToolCall，返回固定结果。"""

    def __init__(self) -> None:
        self.calls: list[ToolCall] = []

    def specs(self):  # noqa: ANN201
        return [
            Tool(
                "library_status", "状态", {"type": "object", "properties": {}},
                lambda **kw: ToolResult(True, ""),
            ).to_spec()
        ]

    @property
    def names(self) -> list[str]:
        return ["library_status"]

    def execute(self, call: ToolCall) -> ToolResult:
        self.calls.append(call)
        if call.name not in self.names:
            return ToolResult.failure(f"没有名为 {call.name} 的工具", tool=call.name)
        return ToolResult(True, "4 篇论文", {"papers": 4})


@pytest.fixture
def client() -> tuple[TestClient, FakeRegistry]:
    registry = FakeRegistry()
    app = create_app(lambda: registry)
    return TestClient(app), registry


def test_list_tools(client) -> None:  # noqa: ANN001
    c, _ = client
    resp = c.get("/api/v1/paper-qa-tasks/tools")
    assert resp.status_code == 200
    names = resp.json()["tools"]
    assert "library_status" in names


def test_execute_tool(client) -> None:  # noqa: ANN001
    c, reg = client
    resp = c.post(
        "/api/v1/paper-qa-tasks",
        json={"tool": "library_status", "arguments": {"offset": 0}},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["ok"] is True
    assert body["data"]["papers"] == 4
    assert reg.calls[0].name == "library_status"
    assert reg.calls[0].arguments == {"offset": 0}


def test_unknown_tool_returns_failure(client) -> None:  # noqa: ANN001
    c, _ = client
    resp = c.post(
        "/api/v1/paper-qa-tasks",
        json={"tool": "no_such_tool", "arguments": {}},
    )
    assert resp.status_code == 200  # 工具失败是业务失败，不是 HTTP 错误
    assert resp.json()["ok"] is False
    assert "没有名为" in resp.json()["content"]


def test_missing_arguments_defaults_to_empty(client) -> None:  # noqa: ANN001
    """无参工具不传 arguments 也能调——arguments 默认空 dict。"""
    c, reg = client
    resp = c.post("/api/v1/paper-qa-tasks", json={"tool": "library_status"})
    assert resp.status_code == 200
    assert reg.calls[0].arguments == {}


def test_missing_tool_returns_422(client) -> None:  # noqa: ANN001
    """tool 是必填字段，缺失由请求 schema 拦截。"""
    c, _ = client
    resp = c.post("/api/v1/paper-qa-tasks", json={"arguments": {}})
    assert resp.status_code == 422


def test_health(client) -> None:  # noqa: ANN001
    c, _ = client
    assert c.get("/health").json() == {"status": "ok"}


# ---------------------------------------------------------------- 界面（W8）


def test_index_serves_ui(client) -> None:  # noqa: ANN001
    """GET / 返回对话式单页界面，且零外部依赖（不引用 CDN）。"""
    c, _ = client
    resp = c.get("/")
    assert resp.status_code == 200
    assert "text/html" in resp.headers["content-type"]
    body = resp.text
    assert "PaperRAG" in body
    assert "Ask a question" in body  # 底部输入框
    assert "New Chat" in body  # 左侧会话列表
    assert "cdn" not in body.lower()  # 断网也能用


def test_session_reuses_registry() -> None:
    """同一 session_id 的多次请求复用同一 registry——检索→下载链成立的前提。

    界面里 search_papers 把候选快照留在 ctx.last_run，download_papers 按编号下载。
    若每次请求新建 ctx，下载必失败。所以带 session_id 时必须复用。
    """
    made: list[FakeRegistry] = []

    def factory() -> FakeRegistry:
        reg = FakeRegistry()
        made.append(reg)
        return reg

    app = create_app(factory)
    c = TestClient(app)
    c.post(
        "/api/v1/paper-qa-tasks",
        json={"tool": "library_status", "session_id": "s1"},
    )
    c.post(
        "/api/v1/paper-qa-tasks",
        json={"tool": "library_status", "session_id": "s1"},
    )
    assert len(made) == 1  # 只造了一次


def test_no_session_creates_fresh_registry() -> None:
    """不传 session_id 时保持旧行为：每请求新建（向后兼容）。"""
    made: list[FakeRegistry] = []

    def factory() -> FakeRegistry:
        reg = FakeRegistry()
        made.append(reg)
        return reg

    c = TestClient(create_app(factory))
    c.post("/api/v1/paper-qa-tasks", json={"tool": "library_status"})
    c.post("/api/v1/paper-qa-tasks", json={"tool": "library_status"})
    assert len(made) == 2


def test_different_sessions_isolated() -> None:
    """不同 session_id 各用各的 registry，互不串号。"""
    made: list[FakeRegistry] = []

    def factory() -> FakeRegistry:
        reg = FakeRegistry()
        made.append(reg)
        return reg

    c = TestClient(create_app(factory))
    c.post("/api/v1/paper-qa-tasks", json={"tool": "library_status", "session_id": "a"})
    c.post("/api/v1/paper-qa-tasks", json={"tool": "library_status", "session_id": "b"})
    assert made[0] is not made[1]


def test_close_session() -> None:
    """关闭会话后，再用同一 id 请求会新建，旧 registry 的 close 被调用。"""
    made: list[FakeRegistry] = []

    def factory() -> FakeRegistry:
        reg = FakeRegistry()
        reg.closed = False  # type: ignore[attr-defined]

        def _close() -> None:
            reg.closed = True  # type: ignore[attr-defined]

        reg.close = _close  # type: ignore[attr-defined]
        made.append(reg)
        return reg

    c = TestClient(create_app(factory))
    c.post("/api/v1/paper-qa-tasks", json={"tool": "library_status", "session_id": "s"})
    resp = c.delete("/api/v1/paper-qa-tasks/sessions/s")
    assert resp.status_code == 200
    assert made[0].closed is True  # type: ignore[attr-defined]
    c.post("/api/v1/paper-qa-tasks", json={"tool": "library_status", "session_id": "s"})
    assert len(made) == 2


# ---------------------------------------------------------------- 对话式 Agent（截图形态）


class FakeAgent:
    """替身：记录说过的话，返回固定回答；带 close 供会话释放。"""

    def __init__(self) -> None:
        self.said: list[str] = []
        self.closed = False

    def say(self, text: str):  # noqa: ANN201
        from paper_evidence_qa.agent.chat_loop import AgentTurn

        self.said.append(text)
        return AgentTurn(reply="综合回答：" + text, ok=True, stopped="final")

    def close(self) -> None:
        self.closed = True


def test_chat_endpoint(client) -> None:  # noqa: ANN001
    """POST /chat：发一句话，返回 reply + ok，同会话复用同一 agent（记忆）。"""
    made: list[FakeAgent] = []

    def agent_factory() -> FakeAgent:
        a = FakeAgent()
        made.append(a)
        return a

    app = create_app(lambda: FakeRegistry(), agent_factory=agent_factory)
    c = TestClient(app)
    resp = c.post(
        "/api/v1/paper-qa-tasks/chat",
        json={"message": "对比三种方法", "session_id": "conv-1"},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["ok"] is True
    assert body["reply"] == "综合回答：对比三种方法"
    assert body["tool"] == "chat"
    assert made[0].said == ["对比三种方法"]

    # 同一会话再说一句：复用同一 agent（否则多轮指代失效）
    c.post(
        "/api/v1/paper-qa-tasks/chat",
        json={"message": "那第二种呢", "session_id": "conv-1"},
    )
    assert len(made) == 1
    assert made[0].said == ["对比三种方法", "那第二种呢"]


def test_chat_empty_message_returns_failure(client) -> None:  # noqa: ANN001
    """空消息是业务失败，不是 HTTP 错误。"""
    app = create_app(lambda: FakeRegistry(), agent_factory=FakeAgent)
    c = TestClient(app)
    resp = c.post(
        "/api/v1/paper-qa-tasks/chat",
        json={"message": "   ", "session_id": "c"},
    )
    assert resp.status_code == 200
    assert resp.json()["ok"] is False


def test_chat_without_session_is_stateless(client) -> None:  # noqa: ANN001
    """不传 session_id 时每次新建 agent（向后兼容无状态调用）。"""
    made: list[FakeAgent] = []

    def agent_factory() -> FakeAgent:
        a = FakeAgent()
        made.append(a)
        return a

    c = TestClient(create_app(lambda: FakeRegistry(), agent_factory=agent_factory))
    c.post("/api/v1/paper-qa-tasks/chat", json={"message": "a"})
    c.post("/api/v1/paper-qa-tasks/chat", json={"message": "b"})
    assert len(made) == 2


def test_chat_response_carries_papers_from_last_search() -> None:
    """界面文献预览/链接：ChatResponse.papers 取本轮最后一次成功的 search_papers。"""
    from paper_evidence_qa.agent.chat_loop import AgentStep, AgentTurn, ToolExecution

    def view(index: int, title: str) -> dict:
        return {
            "index": index,
            "title": title,
            "year": 2024,
            "citations": 7,
            "can_download": True,
            "in_library": False,
            "venue": "NeurIPS",
            "first_author": "Alice",
            "author_count": 2,
            "pdf_url": "https://example.org/p.pdf",
            "doi": "10.1/x",
            "abstract": "abstract text",
            "links": [
                {"label": "原文 PDF", "url": "https://example.org/p.pdf"},
                {"label": "DOI", "url": "https://doi.org/10.1/x"},
            ],
        }

    class SearchAgent:
        def say(self, text: str):  # noqa: ANN201
            first = ToolExecution(
                ToolCall("c1", "search_papers", {}),
                ToolResult(True, "old", {"views": [view(1, "旧结果")]}),
            )
            second = ToolExecution(
                ToolCall("c2", "search_papers", {}),
                ToolResult(True, "new", {"views": [view(1, "新结果")]}),
            )
            return AgentTurn(
                reply="找到了",
                steps=[
                    AgentStep(number=1, executions=[first]),
                    AgentStep(number=2, executions=[second]),
                ],
            )

        def close(self) -> None:
            pass

    c = TestClient(create_app(lambda: FakeRegistry(), agent_factory=SearchAgent))
    resp = c.post(
        "/api/v1/paper-qa-tasks/chat", json={"message": "查论文", "session_id": "s1"}
    )
    assert resp.status_code == 200
    papers = resp.json()["papers"]
    assert [p["title"] for p in papers] == ["新结果"], "多轮检索应取最后一次成功结果"
    paper = papers[0]
    assert paper["venue"] == "NeurIPS"
    assert paper["first_author"] == "Alice"
    assert paper["abstract"] == "abstract text"
    assert paper["doi"] == "10.1/x"
    assert [link["url"] for link in paper["links"]] == [
        "https://example.org/p.pdf",
        "https://doi.org/10.1/x",
    ]


def test_ui_papers_have_preview_and_links() -> None:
    """检索结果卡片：每篇论文有「预览」弹窗与可点击外链，且结果随回答保存。"""
    from pathlib import Path

    html = (
        Path(__file__).resolve().parents[1]
        / "src/paper_evidence_qa/api/static/index.html"
    ).read_text(encoding="utf-8")
    assert "function makePapers" in html and "function openPreview" in html
    assert 'id="mask"' in html and 'id="modal"' in html
    assert 'target="_blank"' in html and 'rel="noopener noreferrer"' in html
    assert "reply.papers=body.papers" in html
    assert "safeUrl" in html and "https?" in html  # 链接协议白名单
    assert "m.papers" in html


def test_ui_send_uses_session_object_not_id() -> None:
    """回归 BUG-011：界面 send() 不能把 ensureActive() 返回的 id 当会话对象用。

    ensureActive() 返回的是会话 id（字符串），会话对象在 state.sessions[sid]。
    若写成 `var session=ensureActive()` 再访问 session.messages，会在读取 length
    时抛 TypeError，导致点击发送完全无反应。此守卫断言 send() 先用 id 取对象。
    """
    from pathlib import Path

    html = (
        Path(__file__).resolve().parents[1]
        / "src/paper_evidence_qa/api/static/index.html"
    ).read_text(encoding="utf-8")
    # 抽取 send 函数体
    start = html.find("function send(")
    assert start >= 0, "找不到 send() 函数"
    end = html.find("\n  }", start)
    body = html[start:end]
    compact = body.replace(" ", "").replace("\n", "")
    # 错误模式：ensureActive() 的直接返回值被命名成 session 并访问 .messages
    assert "varsession=ensureActive()" not in compact, (
        "send() 把 ensureActive() 的 id 当会话对象了"
    )
    # 正确模式：先拿 sid，再从 state.sessions[sid] 取会话对象访问 messages
    assert "varsession=state.sessions[sid]" in compact, (
        "send() 必须通过 state.sessions[sid] 访问消息列表"
    )


def test_ui_send_polls_real_progress() -> None:
    """界面 send() 必须轮询后端真实进度，而非只靠猜时间。

    BUG-012 修复：后端已有 ctx.notify（检索/下载/入库/编码各阶段），界面应轮询
    GET /chat/progress 把真实阶段显示出来；基于时间的文案只作兜底。守卫：
    - 存在 /chat/progress 轮询请求
    - 用响应里的 events/phase 更新 thinking 气泡文案
    - 保留基于时间的兜底（进度端点未返回时仍能看到变化）
    - fetch 完成后清理定时器
    """
    from pathlib import Path

    html = (
        Path(__file__).resolve().parents[1]
        / "src/paper_evidence_qa/api/static/index.html"
    ).read_text(encoding="utf-8")
    start = html.find("function send(")
    end = html.find("\n  }", start)
    body = html[start:end]
    compact = body.replace(" ", "").replace("\n", "")
    # 必须轮询真实进度端点
    assert "/chat/progress" in body, "send() 必须轮询 /chat/progress 读取真实进度"
    # 必须用响应里的 events 更新文案
    assert "events" in body, "send() 必须用进度响应的 events 更新 thinking 气泡"
    # 保留基于时间的兜底文案
    assert "setInterval" in compact, "send() 缺少定时器（轮询/兜底都需要）"
    assert "编码" in body, "兜底提示应说明本地全库编码的可能耗时"
    # fetch 完成后必须清掉定时器
    assert "clearInterval" in compact, "send() 完成后必须清除进度定时器"


# ---------------------------------------------------------------- 检索范围（类别）API


class FakeCategoryStore:
    """类别存储替身：返回真实 Category/Resolution 数据结构，不碰数据库。"""

    def __init__(self) -> None:
        from paper_evidence_qa.storage.category_store import Category

        self.items = [
            Category("RAG 与长上下文", ("RAG",), "seed", 1, 20),
            Category("自动驾驶", (), "seed", 2, 8),
        ]
        self.closed = 0

    def close(self) -> None:
        self.closed += 1

    def list_categories(self, *, include_empty: bool = False):  # noqa: ANN201
        return list(self.items)

    def resolve(self, text: str):  # noqa: ANN201
        from paper_evidence_qa.storage.category_store import MatchedPaper, Resolution

        if text in ("RAG", "检索增强"):
            return Resolution(
                kind="category", text=text,
                category="RAG 与长上下文", category_paper_count=20,
            )
        if text == "具身智能":
            return Resolution(
                kind="keyword", text=text,
                matched=(MatchedPaper("ppr_1", "具身认知神经网络", 2024, 3),),
                matched_count=1,
            )
        return Resolution(kind="none", text=text)

    def create_category(self, label: str, paper_ids, *, aliases=()):  # noqa: ANN001, ANN201
        from paper_evidence_qa.storage.category_store import Category

        if any(item.label == label for item in self.items):
            raise ValueError(f"已有同名或同义类别「{label}」，请直接选择它")
        created = Category(label, tuple(aliases), "user", 99, len(paper_ids))
        self.items.append(created)
        return created


def _category_client() -> TestClient:
    return TestClient(
        create_app(lambda: FakeRegistry(), category_factory=lambda: FakeCategoryStore())
    )


def test_list_categories() -> None:
    c = _category_client()
    resp = c.get("/api/v1/paper-qa-tasks/categories")
    assert resp.status_code == 200
    items = resp.json()["categories"]
    assert items[0] == {
        "label": "RAG 与长上下文", "paper_count": 20,
        "aliases": ["RAG"], "source": "seed",
    }


def test_resolve_category_three_kinds() -> None:
    c = _category_client()
    url = "/api/v1/paper-qa-tasks/categories/resolve"

    hit = c.post(url, json={"text": "检索增强"}).json()
    assert hit["kind"] == "category"
    assert hit["category"] == {"label": "RAG 与长上下文", "paper_count": 20}
    assert "命中已有类别" in hit["message"]

    keyword = c.post(url, json={"text": "具身智能"}).json()
    assert keyword["kind"] == "keyword"
    assert keyword["matched_count"] == 1
    assert keyword["matched_papers"][0]["title"] == "具身认知神经网络"
    assert "具身智能" in keyword["message"]

    none = c.post(url, json={"text": "量子通信"}).json()
    assert none["kind"] == "none"
    assert none["matched_papers"] == []
    assert "没有匹配" in none["message"]


def test_create_category_success_and_conflict() -> None:
    c = _category_client()
    url = "/api/v1/paper-qa-tasks/categories"

    ok = c.post(
        url, json={"label": "具身智能", "paper_ids": ["ppr_1", "ppr_2"]}
    ).json()
    assert ok["ok"] is True
    assert ok["category"] == {"label": "具身智能", "paper_count": 2}

    dup = c.post(url, json={"label": "自动驾驶", "paper_ids": ["ppr_1"]}).json()
    assert dup["ok"] is False
    assert "同名或同义" in dup["message"]

    missing = c.post(url, json={"label": "新类别", "paper_ids": []})
    assert missing.status_code == 422


class ScopeAgent(FakeAgent):
    def __init__(self) -> None:
        super().__init__()
        self.scopes: list[tuple[str | None, str | None]] = []

    def set_scope(self, *, category=None, custom=None) -> None:
        self.scopes.append((category, custom))


def test_chat_forwards_scope_to_agent() -> None:
    agent = ScopeAgent()
    c = TestClient(
        create_app(
            lambda: FakeRegistry(),
            agent_factory=lambda: agent,
            category_factory=lambda: FakeCategoryStore(),
        )
    )
    url = "/api/v1/paper-qa-tasks/chat"

    c.post(url, json={"message": "q1", "session_id": "s", "collection": "RAG 与长上下文"})
    assert agent.scopes[-1] == ("RAG 与长上下文", None)

    c.post(url, json={"message": "q2", "session_id": "s", "custom_scope": "具身智能"})
    assert agent.scopes[-1] == (None, "具身智能")

    conflict = c.post(
        url,
        json={"message": "q3", "session_id": "s", "collection": "自动驾驶", "custom_scope": "x"},
    ).json()
    assert conflict["ok"] is False
    assert "只能选一种" in conflict["reply"]
    assert agent.said == ["q1", "q2"]

    c.post(url, json={"message": "q4", "session_id": "s"})
    assert agent.scopes[-1] == (None, None)


def test_ui_has_category_bar_and_custom_scope() -> None:
    c = _category_client()
    body = c.get("/").text
    for token in ("scopebar", "scopepanel", "＋ 自定义…", "/categories/resolve", "custom_scope"):
        assert token in body, token


def test_ui_renders_markdown_tables_for_compare_answers() -> None:
    """compare_papers 返回 Markdown 表；前端要把连续 | 行渲染成表格，而不是原样显示竖线。"""
    c = _category_client()
    body = c.get("/").text
    for token in ("renderBody", "mdtable", "splitRow"):
        assert token in body, token


def test_ui_renders_markdown_tables_for_compare_answers() -> None:
    """compare_papers 返回 Markdown 表；前端要把连续 | 行渲染成表格，而不是原样显示竖线。"""
    c = _category_client()
    body = c.get("/").text
    for token in ("renderBody", "mdtable", "splitRow"):
        assert token in body, token
