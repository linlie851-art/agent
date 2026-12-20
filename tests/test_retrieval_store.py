"""M10 在线检索留痕测试。

检索记录（检索式、来源、访问时间、结果数）必须落库，才能回答
"这一轮为什么没结果"——最终答案只会说失败，记录才说得出是哪个源挂了、
上游给了多少条、我们敢用多少条。这些是 M11 中间指标的原始数据来源。
"""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

from paper_evidence_qa.ids import random_id
from paper_evidence_qa.schemas import (
    ErrorCode,
    ErrorInfo,
    RetrievalRecord,
    RetrievalTarget,
    SourceName,
)
from paper_evidence_qa.storage.retrieval_store import (
    RECORD_ID_PREFIX,
    RetrievalStore,
)


def make_record(
    *,
    source: SourceName = SourceName.OPENALEX,
    query: str = "chunk size RAG",
    result_count: int = 20,
    kept_count: int | None = 18,
    error: ErrorInfo | None = None,
    from_cache: bool = False,
    round_index: int = 1,
) -> RetrievalRecord:
    return RetrievalRecord(
        record_id=random_id(RECORD_ID_PREFIX),
        query=query,
        normalized_query=query.lower(),
        target=RetrievalTarget.ONLINE,
        source_name=source,
        filters={"year_min": 2020},
        executed_at=datetime.now(UTC),
        round_index=round_index,
        result_count=result_count,
        kept_count=kept_count,
        duration_ms=120,
        error=error,
    )


class TestSaveAndLoad:
    def test_returns_prefixed_id(self, tmp_path: Path) -> None:
        store = RetrievalStore(tmp_path / "kb.sqlite3")
        try:
            rid = store.save(make_record())
        finally:
            store.close()
        assert rid.startswith(RECORD_ID_PREFIX + "_")

    def test_round_trip_core_fields(self, tmp_path: Path) -> None:
        store = RetrievalStore(tmp_path / "kb.sqlite3")
        try:
            rid = store.save(make_record(query="神经网络"))
            row = store.load(rid)
        finally:
            store.close()
        assert row["query"] == "神经网络"
        assert row["source_name"] == SourceName.OPENALEX.value
        assert row["result_count"] == 20
        assert row["kept_count"] == 18
        assert row["round_index"] == 1

    def test_error_is_preserved(self, tmp_path: Path) -> None:
        err = ErrorInfo(code=ErrorCode.UPSTREAM_UNAVAILABLE, message="上游 503")
        store = RetrievalStore(tmp_path / "kb.sqlite3")
        try:
            rid = store.save(make_record(result_count=0, kept_count=0, error=err))
            row = store.load(rid)
        finally:
            store.close()
        assert row["error"]["code"] == ErrorCode.UPSTREAM_UNAVAILABLE.value

    def test_load_unknown_raises(self, tmp_path: Path) -> None:
        store = RetrievalStore(tmp_path / "kb.sqlite3")
        try:
            try:
                store.load("rcd_missing")
            except KeyError:
                pass
            else:  # pragma: no cover
                raise AssertionError("应当抛 KeyError")
        finally:
            store.close()


class TestBatchAndMetrics:
    def test_save_many(self, tmp_path: Path) -> None:
        store = RetrievalStore(tmp_path / "kb.sqlite3")
        try:
            n = store.save_many([
                make_record(source=SourceName.OPENALEX),
                make_record(source=SourceName.CROSSREF),
            ])
        finally:
            store.close()
        assert n == 2

    def test_count_and_list_recent(self, tmp_path: Path) -> None:
        store = RetrievalStore(tmp_path / "kb.sqlite3")
        try:
            store.save_many([
                make_record(query="第一"),
                make_record(query="第二"),
            ])
            assert store.count() == 2
            recent = store.list_recent(limit=1)
        finally:
            store.close()
        assert len(recent) == 1

    def test_failed_sources_are_visible(self, tmp_path: Path) -> None:
        """单源失败率的分母分子：能看到哪个源挂了，且区别于"零结果"。"""
        err = ErrorInfo(code=ErrorCode.UPSTREAM_UNAVAILABLE, message="超时")
        store = RetrievalStore(tmp_path / "kb.sqlite3")
        try:
            store.save_many([
                make_record(source=SourceName.OPENALEX),
                make_record(source=SourceName.CROSSREF, error=err),
            ])
            failed = store.failed_sources()
        finally:
            store.close()
        assert failed == [SourceName.CROSSREF.value]

    def test_retention_rate_metric(self, tmp_path: Path) -> None:
        """4.1.1 上游字段利用率：kept_count / result_count。"""
        store = RetrievalStore(tmp_path / "kb.sqlite3")
        try:
            store.save_many([
                make_record(result_count=100, kept_count=50),
                make_record(result_count=100, kept_count=30),
            ])
            rate = store.retention_rate()
        finally:
            store.close()
        # 汇总口径：sum(kept) / sum(result) = 80/200
        assert abs(rate - 0.4) < 1e-9

    def test_retention_rate_zero_results(self, tmp_path: Path) -> None:
        store = RetrievalStore(tmp_path / "kb.sqlite3")
        try:
            assert store.retention_rate() == 0.0
        finally:
            store.close()
