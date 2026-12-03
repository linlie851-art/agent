"""编排层的重试策略（M9-1）。

M8 只在异常上标了 ``retryable``，没有决定"谁来重试、重试几次、间隔多久"。
那是有意的：客户端如果在内部重试，"发了 1 次还是 4 次"在统计上就变成一个数，
M9 的预算与 token 账目全部失真。

这里测三件事：重试白名单、退避曲线、以及"最后一次失败必须抛原异常"。
最后一条容易被忽略——很多实现会在最后一次包一层 ``RuntimeError("重试失败")``，
把真正的原因（限流还是超时）埋掉，排查时只能靠猜。
"""

from __future__ import annotations

import pytest

from paper_evidence_qa.agent.retry import call_with_retry
from paper_evidence_qa.generation.chat import (
    ChatAuthError,
    ChatRateLimitError,
    ChatResponseError,
    ChatServerError,
    ChatTimeoutError,
)


class Recorder:
    """记录退避时长，避免测试真的 sleep。"""

    def __init__(self) -> None:
        self.delays: list[float] = []

    def __call__(self, seconds: float) -> None:
        self.delays.append(seconds)


class Counter:
    def __init__(self, error: Exception | None = None, *, fail_times: int = 0) -> None:
        self.calls = 0
        self._error = error
        self._fail_times = fail_times

    def __call__(self) -> str:
        self.calls += 1
        if self._error is not None and self.calls <= self._fail_times:
            raise self._error
        return "ok"


class TestRetryableWhitelist:
    @pytest.mark.parametrize(
        "error",
        [ChatRateLimitError("限流"), ChatServerError("502"), ChatTimeoutError("超时")],
    )
    def test_retries_transient_errors(self, error: Exception) -> None:
        counter = Counter(error, fail_times=1)
        assert call_with_retry(counter, sleeper=Recorder()) == "ok"
        assert counter.calls == 2

    @pytest.mark.parametrize(
        "error",
        [ChatAuthError("401"), ChatResponseError("响应畸形")],
    )
    def test_does_not_retry_permanent_errors(self, error: Exception) -> None:
        """鉴权失败与畸形响应：再发一次结果一样，重试只是多烧一次钱。"""
        counter = Counter(error, fail_times=999)
        with pytest.raises(type(error)):
            call_with_retry(counter, sleeper=Recorder())
        assert counter.calls == 1

    def test_does_not_retry_non_chat_errors(self) -> None:
        """``ValueError`` 是代码 bug，不是网络抖动。重试它等于掩盖 bug。"""
        counter = Counter(ValueError("参数错了"), fail_times=999)
        with pytest.raises(ValueError):
            call_with_retry(counter, sleeper=Recorder())
        assert counter.calls == 1


class TestAttempts:
    def test_default_allows_one_retry(self) -> None:
        """默认 2 次尝试（1 次原调 + 1 次重试）。

        证据问答的单次调用已花几秒，用户等的是答案不是重试；超过 2 次
        更该让上层走到"不可恢复"出口，而不是继续耗着。
        """
        counter = Counter(ChatTimeoutError("超时"), fail_times=999)
        with pytest.raises(ChatTimeoutError):
            call_with_retry(counter, sleeper=Recorder())
        assert counter.calls == 2

    def test_exhausting_attempts_raises_the_original_error(self) -> None:
        """最后一次失败必须抛原异常，不能包成笼统的"重试失败"。"""
        original = ChatServerError("503", status_code=503)
        counter = Counter(original, fail_times=999)

        with pytest.raises(ChatServerError) as excinfo:
            call_with_retry(counter, sleeper=Recorder(), max_attempts=3)

        assert excinfo.value is original
        assert excinfo.value.status_code == 503

    def test_succeeds_on_last_allowed_attempt(self) -> None:
        counter = Counter(ChatTimeoutError("超时"), fail_times=2)
        assert call_with_retry(counter, sleeper=Recorder(), max_attempts=3) == "ok"
        assert counter.calls == 3


class TestBackoff:
    def test_default_schedule_is_one_then_two_seconds(self) -> None:
        recorder = Recorder()
        counter = Counter(ChatTimeoutError("超时"), fail_times=2)

        call_with_retry(counter, sleeper=recorder, max_attempts=3)

        assert recorder.delays == [1.0, 2.0]

    def test_no_sleep_after_final_failure(self) -> None:
        """最后一次失败后不该再等——等了也没下一次。"""
        recorder = Recorder()
        counter = Counter(ChatTimeoutError("超时"), fail_times=999)

        with pytest.raises(ChatTimeoutError):
            call_with_retry(counter, sleeper=recorder, max_attempts=2)

        assert recorder.delays == [1.0]

    def test_rejects_max_attempts_below_one(self) -> None:
        with pytest.raises(ValueError):
            call_with_retry(lambda: "ok", max_attempts=0)
