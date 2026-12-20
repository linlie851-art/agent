"""M6 Retriever → 评估协议的适配测试。

评估器只认 retrieve_ids(query, k)，真实 Retriever 给的是 Hit 列表。
这一层薄适配把 Hit.chunk_id 抽出来，让 M11 能直接评估真实检索器。
"""

from __future__ import annotations

from evals.adapter import RetrieverAdapter


class FakeRetriever:
    def __init__(self, hits: list) -> None:
        self._hits = hits
        self.calls: list[tuple[str, int]] = []
        self.kwargs: list[dict] = []

    def retrieve(self, query, *, mode="hybrid", k=10, **kw):  # noqa: ANN001, ANN201
        self.calls.append((query, k))
        self.kwargs.append({"mode": mode, **kw})
        return self._hits[:k]


class FakeHit:
    def __init__(self, chunk_id: str) -> None:
        self.chunk_id = chunk_id


class TestRetrieverAdapter:
    def test_extracts_chunk_ids(self) -> None:
        inner = FakeRetriever([FakeHit("chk_a"), FakeHit("chk_b")])
        adapter = RetrieverAdapter(inner, mode="hybrid")
        assert adapter.retrieve_ids("问题", k=5) == ["chk_a", "chk_b"]

    def test_passes_k_and_mode(self) -> None:
        inner = FakeRetriever([FakeHit("chk_a")])
        adapter = RetrieverAdapter(inner, mode="semantic")
        adapter.retrieve_ids("问题", k=3)
        assert inner.calls == [("问题", 3)]
        assert adapter.mode == "semantic"

    def test_empty_result(self) -> None:
        adapter = RetrieverAdapter(FakeRetriever([]))
        assert adapter.retrieve_ids("问题", k=5) == []

    def test_forwards_use_hyde_flag(self) -> None:
        inner = FakeRetriever([FakeHit("chk_a")])
        RetrieverAdapter(inner, mode="hybrid", use_hyde=True).retrieve_ids("问题", k=5)
        assert inner.kwargs == [{"mode": "hybrid", "use_hyde": True}]

        plain = FakeRetriever([FakeHit("chk_a")])
        RetrieverAdapter(plain, mode="semantic").retrieve_ids("问题", k=5)
        assert plain.kwargs == [{"mode": "semantic", "use_hyde": False}]
