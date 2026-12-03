"""编排层的重试策略（M9-1）。

M8 只在异常上标了 ``retryable``，没决定"谁重试、重试几次、间隔多久"。
那是有意的：客户端内部重试会让"发了 1 次还是 4 次"在统计上变成一个数，
M9 的预算与 token 账目全部失真。

这里只重试 ``retryable=True`` 的 ``ChatError``：

- 限流（429）/ 5xx / 超时——换个时间点可能就好了；
- 鉴权失败 / 请求超长 / 响应畸形——再发一百次也一样，重试只是多烧一次钱；
- 非 ``ChatError``（``ValueError`` 之类）——那是代码 bug，不是网络抖动，
  重试它等于把 bug 埋起来。
"""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from typing import TypeVar

from paper_evidence_qa.generation.chat import ChatError

T = TypeVar("T")

DEFAULT_MAX_ATTEMPTS = 2
"""1 次原调 + 1 次重试。证据问答单次已花几秒，用户等的是答案不是重试。"""

DEFAULT_BACKOFF: tuple[float, ...] = (1.0, 2.0)
"""退避曲线。第二次重试如果还要等，说明对面是真挂了，该走不可恢复出口。"""


def call_with_retry(
    fn: Callable[[], T],
    *,
    max_attempts: int = DEFAULT_MAX_ATTEMPTS,
    backoff: Sequence[float] = DEFAULT_BACKOFF,
    sleeper: Callable[[float], None] = time.sleep,
) -> T:
    """调用 ``fn``，失败时按策略重试。

    ``sleeper`` 可注入，测试里换成记录器就不用真睡——否则光测退避曲线
    就要跑 3 秒。
    """
    if max_attempts < 1:
        raise ValueError(f"max_attempts 必须 ≥ 1，收到 {max_attempts}")

    attempt = 0
    while True:
        attempt += 1
        try:
            return fn()
        except ChatError as exc:
            if not exc.retryable or attempt >= max_attempts:
                # 必须是原异常，不能包成 "重试失败"：那样会同时埋掉
                # 真正的失败类型和 status_code，排查时只能靠猜。
                raise
            sleeper(_delay(attempt, backoff))


def _delay(failed_attempt: int, backoff: Sequence[float]) -> float:
    """第 ``failed_attempt`` 次失败后该等多久。

    超出曲线长度时取最后一个值，不无限增长——等待本身也是成本。
    """
    if not backoff:
        return 0.0
    return float(backoff[min(failed_attempt - 1, len(backoff) - 1)])


__all__ = ["DEFAULT_BACKOFF", "DEFAULT_MAX_ATTEMPTS", "call_with_retry"]
