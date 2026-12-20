"""HyDE（Hypothetical Document Embeddings）测试。

被测的是三件事：

1. ``HyDEExpander`` 把模型输出清洗成一段可编码的段落（空输出必须报错，不静默回退）；
2. ``Retriever.retrieve(use_hyde=True)`` 的**语义路**用假设段落编码、**BM25 路**仍用原问题；
3. 不传改写器却要求 HyDE 必须报错，默认关闭时一次模型都不调。
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from factories import make_chunk
from paper_evidence_qa.generation.chat import ChatResult
from paper_evidence_qa.retrieval.embedder import l2_normalize
from paper_evidence_qa.retrieval.hyde import (
    DEFAULT_MAX_TOKENS,
    HYDE_ENV_VAR,
    HyDEExpander,
    HyDEError,
    hyde_default_from_env,
)
from paper_evidence_qa.retrieval.service import Retriever
from paper_evidence_qa.schemas.domain import KBVersion
from paper_evidence_qa.storage.kb_store import KBStore
from paper_evidence_qa.storage.vector_store import VectorStore

KB = "kb_20261219_001"
MODEL = "fake-4d"
RAW_QUERY = "zebra 长上下文退化怎么办"
HYPOTHESIS = "Retrieval augmented generation improves question answering over long contexts."

TEXTS = {
    "chk_0000000000000000": "retrieval augmented generation for long context question answering",
    "chk_0000000000000001": "financial factor model and industry rotation",
    "chk_0000000000000002": "zebra unique lexicon marker paragraph",
    "chk_0000000000000003": "unrelated paragraph about gardening",
}
VECTORS = {
    "chk_0000000000000000": [1.0, 0.0, 0.0, 0.0],
    "chk_0000000000000001": [0.0, 1.0, 0.0, 0.0],
    "chk_0000000000000002": [0.0, 0.0, 1.0, 0.0],
    "chk_0000000000000003": [0.0, 0.0, 0.0, 1.0],
}


class _FakeChat:
    model_name = "fake-chat"

    def __init__(self, content: str = HYPOTHESIS) -> None:
        self._content = content
        self.calls: list[dict] = []

    def complete(self, messages, **kwargs) -> ChatResult:  # noqa: ANN001, ANN003, ANN201
        self.calls.append({"messages": list(messages), "kwargs": dict(kwargs)})
        return ChatResult(content=self._content, model=self.model_name)


class _FakeEmbedder:
    model_name = MODEL
    dimension = 4

    def __init__(self, table: dict[str, list[float]]) -> None:
        self._table = table
        self.encoded: list[str] = []

    def encode(self, texts, *, batch_size: int = 8):  # noqa: ANN001, ANN202
        items = [texts] if isinstance(texts, str) else list(texts)
        rows = []
        for text in items:
            self.encoded.append(text)
            rows.append(self._table.get(text, [0.0, 0.0, 0.0, 0.0]))
        return l2_normalize(np.array(rows, dtype=np.float32))


def _build(tmp_path):
    db = tmp_path / "kb.db"
    kb_store, vec_store = KBStore(db), VectorStore(db)
    chunks = [
        make_chunk(
            chunk_id=cid,
            chunk_index=index,
            kb_version=KB,
            text=text,
            char_start=index * 100,
            char_end=index * 100 + len(text),
            locator={"page_from": index + 1, "page_to": index + 1},
        )
        for index, (cid, text) in enumerate(TEXTS.items())
    ]
    kb_store.save_ingest(
        SimpleNamespace(
            kb_version=KBVersion(
                kb_version=KB,
                built_at="2026-12-19T00:00:00+00:00",
                paper_count=1,
                chunk_count=len(chunks),
                parser_name="pypdf",
                parser_version="6.21.1",
                chunk_strategy="fixed-v2",
                chunk_size=1200,
                chunk_overlap=150,
            ),
            papers=[],
            chunks=chunks,
        )
    )
    ids = list(VECTORS)
    vec_store.save_vectors(
        KB,
        ids,
        np.array([VECTORS[cid] for cid in ids], dtype=np.float32),
        model_name=MODEL,
    )
    table = {
        RAW_QUERY: [0.0, 0.0, 0.0, 1.0],
        HYPOTHESIS: [1.0, 0.0, 0.0, 0.0],
        **TEXTS,
    }
    return kb_store, vec_store, _FakeEmbedder(table)


def _retriever(tmp_path, **kwargs):
    kb_store, vec_store, embedder = _build(tmp_path)
    retriever = Retriever(
        kb_store,
        vec_store,
        KB,
        embedder=embedder,
        model_name=MODEL,
        **kwargs,
    )
    return retriever, embedder


class TestHyDEExpander:
    def test_returns_cleaned_passage_and_calls_model_at_zero_temperature(self) -> None:
        chat = _FakeChat("  \n" + HYPOTHESIS + "\n ")
        passage = HyDEExpander(chat).expand("长上下文为什么会退化？")

        assert passage == HYPOTHESIS
        assert len(chat.calls) == 1
        call = chat.calls[0]
        assert call["kwargs"]["temperature"] == 0.0
        assert call["kwargs"]["max_tokens"] == DEFAULT_MAX_TOKENS
        # 问题必须原样出现在给模型的用户消息里
        assert "长上下文为什么会退化？" in call["messages"][-1].content

    def test_strips_markdown_code_fence(self) -> None:
        chat = _FakeChat("```text\n" + HYPOTHESIS + "\n```")
        assert HyDEExpander(chat).expand("q") == HYPOTHESIS

    def test_empty_model_output_raises(self) -> None:
        with pytest.raises(HyDEError):
            HyDEExpander(_FakeChat("   \n ")).expand("q")

    def test_overlong_passage_is_truncated(self) -> None:
        chat = _FakeChat("a" * 500)
        passage = HyDEExpander(chat, max_chars=100).expand("q")
        assert len(passage) == 100

    def test_blank_query_rejected(self) -> None:
        with pytest.raises(ValueError):
            HyDEExpander(_FakeChat()).expand("   ")

    def test_env_default_off_and_true_and_invalid(self, monkeypatch) -> None:
        monkeypatch.delenv(HYDE_ENV_VAR, raising=False)
        assert hyde_default_from_env() is False

        monkeypatch.setenv(HYDE_ENV_VAR, "1")
        assert hyde_default_from_env() is True

        monkeypatch.setenv(HYDE_ENV_VAR, "off")
        assert hyde_default_from_env() is False

        monkeypatch.setenv(HYDE_ENV_VAR, "maybe")
        with pytest.raises(ValueError):
            hyde_default_from_env()


class TestRetrieverHyDE:
    def test_semantic_uses_hypothesis_vector_and_skips_raw_query(self, tmp_path) -> None:
        retriever, embedder = _retriever(tmp_path, hyde=HyDEExpander(_FakeChat()))
        seen: list[str] = []

        hits = retriever.retrieve(
            RAW_QUERY,
            mode="semantic",
            k=3,
            use_hyde=True,
            on_hypothesis=seen.append,
        )

        assert [h.chunk_id for h in hits][0] == "chk_0000000000000000"
        assert seen == [HYPOTHESIS]
        assert HYPOTHESIS in embedder.encoded
        assert RAW_QUERY not in embedder.encoded

    def test_default_is_off_and_never_calls_expander(self, tmp_path) -> None:
        chat = _FakeChat()
        retriever, embedder = _retriever(tmp_path, hyde=HyDEExpander(chat))

        hits = retriever.retrieve(RAW_QUERY, mode="semantic", k=3)

        assert [h.chunk_id for h in hits][0] == "chk_0000000000000003"
        assert chat.calls == []
        assert embedder.encoded == [RAW_QUERY]

    def test_use_hyde_without_expander_raises(self, tmp_path) -> None:
        retriever, _ = _retriever(tmp_path)
        with pytest.raises(ValueError):
            retriever.retrieve(RAW_QUERY, use_hyde=True)

    def test_hybrid_keeps_bm25_on_raw_query(self, tmp_path) -> None:
        retriever, embedder = _retriever(tmp_path, hyde=HyDEExpander(_FakeChat()))

        hits = retriever.retrieve(RAW_QUERY, mode="hybrid", k=4, use_hyde=True)

        by_id = {h.chunk_id: h for h in hits}
        # BM25 用原问题里的 zebra 命中 c2，语义路用假设段落向量命中 c0
        assert "chk_0000000000000002" in by_id
        assert "bm25" in by_id["chk_0000000000000002"].routes
        assert "chk_0000000000000000" in by_id
        assert "semantic" in by_id["chk_0000000000000000"].routes
        assert HYPOTHESIS in embedder.encoded
