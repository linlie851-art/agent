"""对话进度通道：执行期间记录阶段，供界面轮询读取。

## 为什么不改成异步任务队列

``chat`` 端点仍**同步**跑完 ``agent.say()``——这是项目的确定性约束（见 api/app.py
顶部说明）。异步队列会引入无界状态、破坏可复现。这里做的是"旁路记录"：

- chat 执行期间，工具里的 ``ctx.notify(...)`` 和 Agent 的 ``trace`` 把消息写进
  当前会话的进度缓冲（通过 ContextVar 注入，不改工具/核心逻辑一行）。
- 前端另开一个轮询请求读 ``GET /chat/progress``。FastAPI 的同步端点跑在线程池里，
  chat 阻塞在线程 A、轮询由线程 B 处理，因此能并发看到实时进度。

## 会话隔离与有界

每个 session 一个 ``ProgressState``，存在有界 LRU 里（与 SessionStore 同策略），
避免长跑服务里无界堆积。chat 结束时置 ``done``；界面删会话时清掉。

## 没有绑定时 emit 是空操作

工具直调端点、CLI 都不经过 chat 端点，没有绑定进度缓冲，``emit`` 直接返回——
它们照旧把 notify 打到 stderr，行为不变。
"""

from __future__ import annotations

import re
import threading
import time
from collections import OrderedDict
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Callable

MAX_PROGRESS_SESSIONS = 32
"""最多保留多少个会话的进度；超出时淘汰最久未用的。"""

# 阶段标签：给前端一个稳定的枚举；文案仍以原始 notify 消息为准（信息最全）。
PHASE_IDLE = "idle"
PHASE_THINKING = "thinking"
PHASE_SEARCHING = "searching"
PHASE_DOWNLOADING = "downloading"
PHASE_INGESTING = "ingesting"
PHASE_ENCODING = "encoding"


@dataclass
class PhaseInfo:
    phase: str
    detail: str = ""


# 顺序敏感：先匹配更具体的 [向量]/[模型]，再匹配通用词。
_RULES: tuple[tuple[str, str], ...] = (
    ("[检索]", PHASE_SEARCHING),
    ("[下载]", PHASE_DOWNLOADING),
    ("[入库]", PHASE_INGESTING),
    ("[向量]", PHASE_ENCODING),
    ("[模型]", PHASE_ENCODING),
)
_ENCODE_COUNT = re.compile(r"(\d+)\s*块还没有向量")


def categorize(message: str) -> PhaseInfo:
    """把一个 notify 消息归类到阶段，并抽取可选的细粒度信息。

    未识别的消息归为 ``thinking``（模型正在思考/决策）——这是默认档，不报错：
    进度是旁路增强，绝不能因为它影响主流程。
    """
    for prefix, phase in _RULES:
        if message.startswith(prefix):
            detail = ""
            match = _ENCODE_COUNT.search(message)
            if match:
                detail = f"{match.group(1)} 块待编码"
            return PhaseInfo(phase=phase, detail=detail)
    return PhaseInfo(phase=PHASE_THINKING)


@dataclass
class ProgressState:
    """单个会话的进度快照。

    ``events`` 保留全部消息（前端可据此显示轨迹），``phase``/``detail`` 是最后一条
    消息的归类，``done`` 表示 chat 已结束（成功或失败都会置位）。
    """

    events: list[str] = field(default_factory=list)
    phase: str = PHASE_IDLE
    detail: str = ""
    done: bool = False
    updated_at: float = 0.0
    max_events: int = 100

    def update(self, message: str) -> None:
        info = categorize(message)
        self.events.append(message)
        if len(self.events) > self.max_events:
            # 留头去中：开头是"正在检索"这类总览，比中间的第 N 步更值得保留。
            self.events = self.events[:1] + self.events[-(self.max_events - 1) :]
        self.phase = info.phase
        self.detail = info.detail
        self.updated_at = time.time()

    def finish(self) -> None:
        self.done = True
        self.updated_at = time.time()

    def snapshot(self) -> dict[str, object]:
        return {
            "phase": self.phase,
            "detail": self.detail,
            "events": list(self.events),
            "done": self.done,
            "updated_at": self.updated_at,
        }


class ProgressStore:
    """session_id → ProgressState 的有界 LRU，线程安全。"""

    def __init__(self, max_sessions: int = MAX_PROGRESS_SESSIONS) -> None:
        self._max = max_sessions
        self._states: OrderedDict[str, ProgressState] = OrderedDict()
        self._lock = threading.Lock()

    def get_or_create(self, session_id: str) -> ProgressState:
        with self._lock:
            state = self._states.get(session_id)
            if state is not None:
                self._states.move_to_end(session_id)
                return state
            state = ProgressState()
            self._states[session_id] = state
            while len(self._states) > self._max:
                self._states.popitem(last=False)
            return state

    def get(self, session_id: str) -> ProgressState | None:
        with self._lock:
            state = self._states.get(session_id)
            if state is not None:
                self._states.move_to_end(session_id)
            return state

    def finish(self, session_id: str) -> None:
        with self._lock:
            state = self._states.get(session_id)
            if state is not None:
                state.finish()

    def close(self, session_id: str) -> bool:
        with self._lock:
            return self._states.pop(session_id, None) is not None


# 当前 chat 请求对应的进度缓冲。chat 端点在 say() 前 set、结束后 reset。
# 同步端点跑在线程池，ContextVar 在该线程内有效；notify/trace 回调在同一线程被调用，
# 因此能读到同一个 state。轮询端点不读 ContextVar，只读共享的 ProgressStore。
current_progress: ContextVar[ProgressState | None] = ContextVar(
    "paper_qa_current_progress", default=None
)


def emit(message: str) -> None:
    """把一条消息写进当前会话的进度缓冲；没有绑定时是空操作。

    供 ``ToolContext(notify=...)`` 和 ``ChatAgent(trace=...)`` 复用。
    """
    state = current_progress.get()
    if state is not None:
        state.update(message)


def make_reporter(state: ProgressState) -> Callable[[str], None]:
    """给工厂用：返回一个固定写到 ``state`` 的回调（测试/注入友好）。"""

    def report(message: str) -> None:
        state.update(message)

    return report


__all__ = [
    "MAX_PROGRESS_SESSIONS",
    "PHASE_DOWNLOADING",
    "PHASE_ENCODING",
    "PHASE_IDLE",
    "PHASE_INGESTING",
    "PHASE_SEARCHING",
    "PHASE_THINKING",
    "PhaseInfo",
    "ProgressState",
    "ProgressStore",
    "categorize",
    "current_progress",
    "emit",
    "make_reporter",
]
