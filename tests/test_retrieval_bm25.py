"""M6-3 BM25 词法召回测试。

BM25 存在的理由只有一条：**语义分不出高下时，字面命中是硬信号**。
M6-2 实测同域 top-1 0.5572、跨域 0.4350，top1→top5 只差 0.05——
排序接近噪声。而 ``BGE-M3``、``nDCG@10``、``2023`` 这类术语，
「出现过」和「没出现过」是二值的，BM25 一找一个准。

这里测的是索引与打分契约，不测"好不好用"（那要真实语料 + M11 评估）：

1. 分词：英文按词、中文按字符 bigram，零依赖、中英通吃；
2. 打分：只返回正分文档，术语精确命中排第一；
3. 两个参数 ``k1`` / ``b`` 必须能被外部设置——它们是 chunk size 实验的变量；
4. 确定性：同分按 ``chunk_id`` 定序。
"""

from __future__ import annotations

import pytest

from factories import make_chunk
from paper_evidence_qa.retrieval.bm25 import (
    B_DEFAULT,
    K1_DEFAULT,
    BM25Index,
    bm25_search,
    tokenize,
)

KB = "kb_20261202_001"


def _chunk(index: int, text: str, *, kb_version: str = KB):
    return make_chunk(
        chunk_id=f"chk_{index:016x}",
        chunk_index=index,
        kb_version=kb_version,
        text=text,
        char_start=index * 100,
        char_end=index * 100 + len(text),
        locator={"page_from": index + 1, "page_to": index + 1},
    )


def _index(texts: dict[int, str], **kwargs) -> BM25Index:
    return BM25Index.build(
        [_chunk(i, text) for i, text in sorted(texts.items())], **kwargs
    )


class TestTokenize:
    def test_english_split_on_punctuation(self) -> None:
        assert tokenize("Retrieval-Augmented generation (RAG) system.") == [
            "retrieval",
            "augmented",
            "generation",
            "rag",
            "system",
        ]

    def test_chinese_char_bigrams(self) -> None:
        assert tokenize("长上下文退化") == ["长上", "上下", "下文", "文退", "退化"]

    def test_single_chinese_char_kept_as_is(self) -> None:
        # "图" 单独成段时没有 bigram 可切，保留单字，否则这个词彻底不可检索
        assert tokenize("图 3 所示") == ["图", "3", "所示"]

    def test_mixed_text_keeps_both_sides(self) -> None:
        assert tokenize("BGE-M3 模型") == ["bge", "m3", "模型"]

    def test_punctuation_only_yields_nothing(self) -> None:
        assert tokenize("—— 。、 ...!!") == []

    def test_lowercases(self) -> None:
        assert tokenize("nDCG@10") == ["ndcg", "10"]

    def test_empty_string(self) -> None:
        assert tokenize("") == []


class TestScoring:
    def test_exact_term_hits_only_that_doc(self) -> None:
        index = _index(
            {
                0: "We use BGE-M3 as the embedding model.",
                1: "We use a dense retriever trained on long context.",
                2: "Financial factor models explain sector rotation.",
            }
        )

        hits = bm25_search(index, "BGE-M3", k=5)

        assert [h.chunk_id for h in hits] == ["chk_0000000000000000"]

    def test_no_term_match_returns_empty(self) -> None:
        index = _index({0: "financial factor model", 1: "sector rotation"})
        assert bm25_search(index, "quantum entanglement", k=5) == []

    def test_rare_term_outweighs_common_term(self) -> None:
        index = _index(
            {
                0: "the model the model the model",
                1: "the model uses reranker",
            }
        )

        hits = bm25_search(index, "reranker", k=5)

        assert [h.chunk_id for h in hits] == ["chk_0000000000000001"]

    def test_shorter_doc_scores_higher_for_same_tf(self) -> None:
        index = _index({0: "retrieval", 1: "retrieval " + "filler " * 50})

        hits = bm25_search(index, "retrieval", k=5)

        assert hits[0].chunk_id == "chk_0000000000000000"
        assert hits[0].score > hits[1].score

    def test_b_zero_disables_length_normalisation(self) -> None:
        # b=0 时文档长度不再影响打分：两篇 tf 相同就该同分
        index = _index(
            {0: "retrieval", 1: "retrieval " + "filler " * 50}, b=0.0
        )

        hits = bm25_search(index, "retrieval", k=5)

        assert hits[0].score == pytest.approx(hits[1].score)

    def test_chinese_bigram_match(self) -> None:
        index = _index(
            {
                0: "本文研究长上下文场景下的检索增强生成退化问题",
                1: "本文研究金融因子模型与行业轮动",
            }
        )

        hits = bm25_search(index, "长上下文退化", k=5)

        assert [h.chunk_id for h in hits] == ["chk_0000000000000000"]

    def test_score_is_positive_and_unbounded(self) -> None:
        # BM25 分数没有上界，也跟余弦不可比——这正是融合必须看名次而非分数的原因。
        # 单篇语料里 idf 很小、分数压在 1 以下，所以这里用 10 篇构造出高 idf。
        texts = {0: "retrieval retrieval retrieval"}
        texts.update({i: f"filler{i}" for i in range(1, 10)})
        index = _index(texts)

        hit = bm25_search(index, "retrieval", k=1)[0]

        assert hit.score > 1.0


class TestContract:
    def test_hit_fields_match_source_chunk(self) -> None:
        index = _index({7: "retrieval augmented generation"})

        hit = bm25_search(index, "retrieval", k=1)[0]

        assert hit.chunk_id == "chk_0000000000000007"
        assert hit.paper_id == "ppr_0000000000000001"
        assert hit.chunk_index == 7
        assert hit.page_from == 8 and hit.page_to == 8
        assert hit.rank == 1
        assert hit.routes == ("bm25",)
        assert dict(hit.route_ranks) == {"bm25": 1}

    def test_k_truncates_and_renumbers(self) -> None:
        index = _index({i: "retrieval augmented generation" for i in range(5)})

        hits = bm25_search(index, "retrieval", k=3)

        assert [h.rank for h in hits] == [1, 2, 3]

    def test_k_larger_than_index_returns_all(self) -> None:
        index = _index({0: "retrieval", 1: "retrieval retrieval"})
        assert len(bm25_search(index, "retrieval", k=99)) == 2

    @pytest.mark.parametrize("k", [0, -1])
    def test_non_positive_k_rejected(self, k) -> None:
        index = _index({0: "retrieval"})
        with pytest.raises(ValueError):
            bm25_search(index, "retrieval", k=k)

    def test_blank_query_rejected(self) -> None:
        index = _index({0: "retrieval"})
        with pytest.raises(ValueError):
            bm25_search(index, "   ", k=5)

    def test_empty_index_returns_empty(self) -> None:
        index = BM25Index.build([])
        assert len(index) == 0
        assert bm25_search(index, "retrieval", k=5) == []

    def test_ties_broken_by_chunk_id(self) -> None:
        index = _index({3: "retrieval", 1: "retrieval", 2: "retrieval"})

        hits = bm25_search(index, "retrieval", k=3)

        assert [h.chunk_id for h in hits] == [
            "chk_0000000000000001",
            "chk_0000000000000002",
            "chk_0000000000000003",
        ]

    def test_repeated_queries_identical(self) -> None:
        index = _index({0: "retrieval augmented", 1: "retrieval generation"})

        first = bm25_search(index, "retrieval generation", k=2)
        second = bm25_search(index, "retrieval generation", k=2)

        assert [(h.chunk_id, h.score) for h in first] == [
            (h.chunk_id, h.score) for h in second
        ]


class TestIndex:
    def test_params_are_exposed_for_experiments(self) -> None:
        index = _index({0: "retrieval"}, k1=1.5, b=0.5)
        assert index.k1 == 1.5
        assert index.b == 0.5
        # 默认值来自文献常用配置，改默认值等于改所有历史实验的口径
        assert (K1_DEFAULT, B_DEFAULT) == (1.2, 0.75)
        assert (_index({0: "retrieval"}).k1, _index({0: "retrieval"}).b) == (1.2, 0.75)

    def test_records_kb_version(self) -> None:
        assert _index({0: "retrieval"}).kb_version == KB

    def test_mixed_versions_rejected(self) -> None:
        chunks = [_chunk(0, "a"), _chunk(1, "b", kb_version="kb_other")]
        with pytest.raises(ValueError):
            BM25Index.build(chunks)

    def test_ids_in_chunk_index_order(self) -> None:
        index = _index({2: "retrieval", 0: "retrieval", 1: "retrieval"})
        assert index.ids == [
            "chk_0000000000000000",
            "chk_0000000000000001",
            "chk_0000000000000002",
        ]
