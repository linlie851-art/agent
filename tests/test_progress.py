"""对话进度通道测试（REST 层只读取，不改变同步执行契约）。

设计要点：
- chat 端点仍同步跑完 agent.say()，不引入异步任务队列（项目硬约束：可复现）。
- 执行期间把每个 notify/trace 消息写进按 session 隔离的进度缓冲。
- 前端另开轮询读 GET /chat/progress，利用 FastAPI 线程池并发看到实时进度。

本测试覆盖：缓冲的会话隔离/有界/完成态、阶段文案解析、ContextVar 注入、
以及"chat 期间 emit 的消息能被进度端点读到"。全程不联网、不加载模型。
"""

from __future__ import annotations

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from paper_evidence_qa.api.progress import (  # noqa: E402
    ProgressStore,
    categorize,
    current_progress,
    emit,
)
from paper_evidence_qa.api.app import create_app  # noqa: E402
from paper_evidence_qa.agent.tools import Tool, ToolRegistry, ToolResult  # noqa: E402
from paper_evidence_qa.agent.chat_loop import AgentTurn  # noqa: E402


def _registry() -> ToolRegistry:
    return ToolRegistry(
        [
            Tool(
                "library_status",
                "状态",
                {"type": "object", "properties": {}},
                lambda **kw: ToolResult(True, ""),
            )
        ]
    )


# ---------------------------------------------------------------- 缓冲单元


def test_progress_store_isolated_by_session() -> None:
    store = ProgressStore(max_sessions=4)
    a = store.get_or_create("a")
    b = store.get_or_create("b")
    a.update("正在检索")
    assert a.events == ["正在检索"]
    assert b.events == []
    assert store.get("a") is a
    assert store.get("b") is b


def test_progress_store_bounded_lru() -> None:
    store = ProgressStore(max_sessions=2)
    store.get_or_create("a")
    store.get_or_create("b")
    store.get_or_create("c")  # 淘汰最久未用的 a
    assert store.get("a") is None
    assert store.get("b") is not None
    assert store.get("c") is not None


def test_progress_store_done_and_close() -> None:
    store = ProgressStore(max_sessions=4)
    store.get_or_create("s")
    store.finish("s")
    assert store.get("s").done is True  # type: ignore[union-attr]
    assert store.close("s") is True
    assert store.get("s") is None


# ---------------------------------------------------------------- 阶段解析


def test_categorize_maps_notify_messages() -> None:
    assert categorize("[检索] 「深度学习」…").phase == "searching"
    assert categorize("[下载] 第 1,2 篇…").phase == "downloading"
    assert categorize("[入库] 累积建版…").phase == "ingesting"
    assert categorize("[向量] 本版本 1289 块里有 1289 块还没有向量，要编码…").phase == "encoding"
    assert categorize("[模型] 加载 BGE-M3（首次约 10 秒）…").phase == "encoding"
    assert categorize("随便一句话").phase == "thinking"


def test_categorize_extracts_encoding_count() -> None:
    info = categorize("[向量] 本版本 1289 块里有 37 块还没有向量，要编码 30 秒…")
    assert info.phase == "encoding"
    assert info.detail == "37 块待编码"


# ---------------------------------------------------------------- 注入


def test_emit_writes_to_current_session() -> None:
    store = ProgressStore(max_sessions=4)
    state = store.get_or_create("s")
    token = current_progress.set(state)
    try:
        emit("[检索] 「测试」…")
        emit("[入库] 累积建版…")
    finally:
        current_progress.reset(token)
    assert state.events == ["[检索] 「测试」…", "[入库] 累积建版…"]
    assert state.phase == "ingesting"


def test_emit_without_binding_is_noop() -> None:
    # 没有 chat 绑定时 emit 不应抛错（工具直调端点、CLI 仍可用）
    token = current_progress.set(None)
    try:
        emit("无人接收的消息")
    finally:
        current_progress.reset(token)


# ---------------------------------------------------------------- 端点


class _EmittingAgent:
    """替身：say() 期间 emit 两条消息，模拟检索→入库的进度。"""

    def __init__(self) -> None:
        self.closed = False

    def say(self, text: str) -> AgentTurn:
        emit("[检索] 「" + text + "」…")
        emit("[入库] 累积建版（分块 1200/150）…")
        return AgentTurn(reply="综合回答：" + text, ok=True, stopped="final")

    def close(self) -> None:
        self.closed = True


def test_chat_progress_endpoint_reads_emitted_messages() -> None:
    """chat 期间 emit 的消息能从 GET /chat/progress 读到，且完成后 done=true。"""
    app = create_app(_registry, agent_factory=_EmittingAgent)
    c = TestClient(app)
    resp = c.post(
        "/api/v1/paper-qa-tasks/chat",
        json={"message": "找几篇论文", "session_id": "p-1"},
    )
    assert resp.status_code == 200
    assert resp.json()["ok"] is True

    prog = c.get("/api/v1/paper-qa-tasks/chat/progress", params={"session_id": "p-1"})
    assert prog.status_code == 200
    body = prog.json()
    assert body["done"] is True
    assert body["phase"] == "ingesting"
    assert any("[检索]" in e for e in body["events"])
    assert any("[入库]" in e for e in body["events"])


def test_chat_progress_endpoint_missing_session() -> None:
    """未建立的 session 查进度返回空、done=false，不是 404。"""
    app = create_app(_registry, agent_factory=_EmittingAgent)
    c = TestClient(app)
    prog = c.get("/api/v1/paper-qa-tasks/chat/progress", params={"session_id": "nope"})
    assert prog.status_code == 200
    body = prog.json()
    assert body["events"] == []
    assert body["phase"] == "idle"
    assert body["done"] is False


def test_delete_session_clears_progress() -> None:
    app = create_app(_registry, agent_factory=_EmittingAgent)
    c = TestClient(app)
    c.post("/api/v1/paper-qa-tasks/chat", json={"message": "x", "session_id": "p-2"})
    assert c.get(
        "/api/v1/paper-qa-tasks/chat/progress", params={"session_id": "p-2"}
    ).json()["done"] is True
    c.delete("/api/v1/paper-qa-tasks/sessions/p-2")
    body = c.get(
        "/api/v1/paper-qa-tasks/chat/progress", params={"session_id": "p-2"}
    ).json()
    assert body["events"] == []
    assert body["done"] is False
