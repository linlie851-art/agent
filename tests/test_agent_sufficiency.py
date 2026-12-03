"""充分性判断（M9 里的 M7 轻量版）。

决定"这一轮检索够不够答"，以及不够时下一轮拿什么去查。

**不新增模型调用**：M8 每次返回都带 ``answerable`` 与 ``missing``——模型
其实一直在说"我给不出，因为缺 X"。这个信号以前被丢掉了（``ParsedAnswer``
出门即弃），现在接回来当判断依据，零额外成本。

**不设绝对分数阈值**：M6 实测过余弦没有判别力——不相关的段落也有 0.50，
真正相关的 0.5572，top1 到 top5 只差 0.05。用 0.55 当闸门会同时拦掉正确
的和放过错误的。所以这里只看"答出来了没有、有没有可定位引用"。
"""

from __future__ import annotations

import json

import pytest

from paper_evidence_qa.agent.sufficiency import judge_round
from paper_evidence_qa.generation.chat import ChatResult
from paper_evidence_qa.generation.service import AnswerGenerator
from paper_evidence_qa.retrieval.semantic import Hit
from paper_evidence_qa.schemas.domain import JudgedBy


class FakeChat:
    model_name = "fake-chat"

    def __init__(self, payload: dict) -> None:
        self.payload = payload

    def complete(self, messages, **kwargs) -> ChatResult:  # noqa: ANN001, ANN003
        return ChatResult(
            content=json.dumps(self.payload, ensure_ascii=False),
            model=self.model_name,
            finish_reason="stop",
            prompt_tokens=1200,
            completion_tokens=180,
        )


def make_hit(index: int) -> Hit:
    return Hit(
        chunk_id=f"chk_{index:016d}",
        paper_id=f"ppr_{index:016d}",
        score=0.55,
        rank=index,
        chunk_index=index,
        page_from=index,
        page_to=index,
        text=f"第 {index} 段正文",
        title=f"论文 {index}",
        year=2024,
    )


def answered(*, missing: list[str] | None = None, hits: int = 2):
    payload = {
        "answerable": True,
        "summary": "结论。",
        "claims": [{"text": "有一条有据可查的断言。", "citations": [1]}],
        "missing": missing or [],
    }
    generator = AnswerGenerator(FakeChat(payload))
    return generator.answer("问题", [make_hit(i) for i in range(1, hits + 1)])


def unanswerable(
    *,
    missing: list[str] | None = None,
    next_queries: list[str] | None = None,
    hits: int = 2,
):
    payload = {
        "answerable": False,
        "summary": "现有片段无法回答。",
        "claims": [],
        "missing": missing or [],
        "next_queries": next_queries or [],
    }
    generator = AnswerGenerator(FakeChat(payload))
    return generator.answer("问题", [make_hit(i) for i in range(1, hits + 1)])


def unreferenced(*, missing: list[str] | None = None, hits: int = 2):
    """声称能答，但一条引用都给不出来。"""
    payload = {
        "answerable": True,
        "summary": "我猜是这样。",
        "claims": [{"text": "没有引用的断言。", "citations": []}],
        "missing": missing or [],
    }
    generator = AnswerGenerator(FakeChat(payload))
    return generator.answer("问题", [make_hit(i) for i in range(1, hits + 1)])


class TestSufficientRound:
    def test_answer_means_sufficient(self) -> None:
        judgment = judge_round(answered(), round_index=1)

        assert judgment.is_sufficient is True
        assert judgment.coverage == 1.0
        assert judgment.judged_by is JudgedBy.HYBRID
        assert judgment.reasons
        assert judgment.round_index == 1

    def test_answer_with_leftover_gaps_is_still_sufficient(self) -> None:
        """答出来了，但模型自述"还有 X 没覆盖到"。

        仍判充分：手里已经有可交付的回答。判成不足会让图继续检索到轮次
        耗尽，然后把一份本来成立的回答扔掉——那是净损失。
        缺口记在理由里，供 M10 留痕与 M7 后续迭代。
        """
        judgment = judge_round(
            answered(missing=["缺少 2025 年的后续工作"]), round_index=1
        )

        assert judgment.is_sufficient is True
        assert judgment.missing_aspects == []
        assert any("2025" in reason for reason in judgment.reasons)

    def test_can_continue_is_allowed_when_sufficient(self) -> None:
        judgment = judge_round(answered(), round_index=1, can_continue=False)
        assert judgment.is_sufficient is True


class TestEmptyRecall:
    def test_empty_recall_is_insufficient(self) -> None:
        generator = AnswerGenerator(FakeChat({"answerable": True, "claims": []}))
        result = generator.answer("问题", [])

        judgment = judge_round(result, round_index=1)

        assert judgment.is_sufficient is False
        assert judgment.missing_aspects

    def test_empty_recall_cannot_continue(self) -> None:
        """库里一条都没有时，换成什么查询都一样。

        查询改写是 M7 本体的事，这里没有那个能力；硬猜一个同义词去查，
        只会多烧一次嵌入。诚实地说"库是空的"比装作还能再试有用。
        """
        generator = AnswerGenerator(FakeChat({"answerable": True, "claims": []}))
        result = generator.answer("问题", [])

        judgment = judge_round(result, round_index=1)

        assert judgment.can_continue is False
        assert judgment.next_queries == []


class TestUnanswerableRound:
    def test_missing_becomes_next_queries(self) -> None:
        judgment = judge_round(
            unanswerable(missing=["chunk size 的实验设置", "重排序模型的选择"]),
            round_index=1,
        )

        assert judgment.is_sufficient is False
        assert judgment.can_continue is True
        assert judgment.next_queries == ["chunk size 的实验设置", "重排序模型的选择"]

    def test_missing_aspects_are_preserved(self) -> None:
        judgment = judge_round(unanswerable(missing=["实验设置"]), round_index=1)
        assert judgment.missing_aspects == ["实验设置"]

    def test_no_missing_means_cannot_continue(self) -> None:
        """模型说不出缺什么，就没有下一轮可查的东西。

        契约本身也不允许："可继续检索但未给 next_queries" 会被 pydantic 拒绝。
        """
        judgment = judge_round(unanswerable(missing=[]), round_index=1)

        assert judgment.can_continue is False
        assert judgment.next_queries == []

    def test_duplicate_missing_is_deduped(self) -> None:
        """同一句缺口说两遍，不该让同一查询跑两次。"""
        judgment = judge_round(
            unanswerable(missing=["实验设置", "实验设置"]), round_index=1
        )
        assert judgment.next_queries == ["实验设置"]

    def test_blank_missing_is_dropped(self) -> None:
        judgment = judge_round(unanswerable(missing=["   ", "实验设置"]), round_index=1)
        assert judgment.next_queries == ["实验设置"]

    @pytest.mark.parametrize(
        ("raw", "expected"),
        [
            ("缺少 chunk size 的对比数据", "chunk size 的对比数据"),
            ("缺乏重排序结果", "重排序结果"),
            ("未提及训练成本", "训练成本"),
            ("没有涉及多语言场景", "多语言场景"),
            ("需要补充消融实验", "补充消融实验"),
        ],
    )
    def test_strips_leading_gap_phrases(self, raw: str, expected: str) -> None:
        """模型爱写"缺少 X"而不是"X"。带着"缺少"去检索，等于把否定词
        也编码进查询向量，反而拉远真正相关的那一段。
        """
        judgment = judge_round(unanswerable(missing=[raw]), round_index=1)
        assert judgment.next_queries == [expected]

    def test_long_missing_is_truncated(self) -> None:
        """缺口描述可能是一整句话。查询过长会稀释向量，也把 BM25 拖进
        部分匹配噪声（长查询只命中一个常见词也能拿高分，M6 已实测）。
        """
        long_text = "实验结果" * 200
        judgment = judge_round(unanswerable(missing=[long_text]), round_index=1)

        assert len(judgment.next_queries[0]) <= 120

    def test_respects_can_continue_flag(self) -> None:
        """轮次或预算用尽时，即使模型给了缺口也不能再继续。"""
        judgment = judge_round(
            unanswerable(missing=["实验设置"]), round_index=3, can_continue=False
        )

        assert judgment.can_continue is False
        assert judgment.next_queries == []
        assert judgment.missing_aspects == ["实验设置"]


class TestUnreferencedAnswer:
    def test_hard_answer_without_citation_is_insufficient(self) -> None:
        """模型声称能答却给不出可定位引用——这正是本项目要防的"看起来
        有依据、实际无依据"。不能因为 ``refused`` 之外的表象就判充分。
        """
        judgment = judge_round(unreferenced(), round_index=1)

        assert judgment.is_sufficient is False
        assert judgment.missing_aspects

    def test_hard_answer_mentions_the_cause(self) -> None:
        judgment = judge_round(unreferenced(), round_index=1)
        joined = "".join(judgment.reasons)
        assert "引用" in joined


class TestRoundIndex:
    def test_round_index_is_carried_through(self) -> None:
        judgment = judge_round(answered(), round_index=2)
        assert judgment.round_index == 2

    def test_rejects_zero_round(self) -> None:
        with pytest.raises(Exception):  # pydantic 的 ValidationError
            judge_round(answered(), round_index=0)


class TestModelSuppliedQueries:
    """模型自拟检索式优先于 ``missing``（实测后补）。

    直接拿 ``missing`` 去查的代价有数据：``transformer 的注意力复杂度`` 一例
    跑了三轮，证据从 8 块堆到 13 块，token 从 3211 涨到 3824，三次回答完全
    一致。查的是"关于注意力复杂度的直接陈述"这种句子，在英文语料上等于空转。
    """

    def test_prefers_next_queries_over_missing(self) -> None:
        judgment = judge_round(
            unanswerable(
                missing=["关于注意力机制复杂度的直接陈述"],
                next_queries=["attention complexity", "O(n^2) memory"],
            ),
            round_index=1,
        )

        assert judgment.next_queries == ["attention complexity", "O(n^2) memory"]

    def test_falls_back_to_missing_when_model_gives_none(self) -> None:
        """模型没给检索式时，缺口描述仍是唯一可用的东西。"""
        judgment = judge_round(
            unanswerable(missing=["实验设置"], next_queries=[]), round_index=1
        )

        assert judgment.next_queries == ["实验设置"]

    def test_missing_aspects_still_recorded(self) -> None:
        """``missing`` 不因被顶替而丢失——它是给人看的解释。"""
        judgment = judge_round(
            unanswerable(missing=["缺少复杂度分析"], next_queries=["attention complexity"]),
            round_index=1,
        )

        assert judgment.missing_aspects == ["缺少复杂度分析"]
        assert judgment.next_queries == ["attention complexity"]

    def test_query_equal_to_the_question_is_dropped(self) -> None:
        """模型偶尔会把原问题抄回来。重查一遍必然同样结果。"""
        judgment = judge_round(
            unanswerable(missing=[], next_queries=["问题"]), round_index=1
        )

        assert judgment.next_queries == []
        assert judgment.can_continue is False

    def test_duplicate_model_queries_are_deduped(self) -> None:
        judgment = judge_round(
            unanswerable(missing=[], next_queries=["attention complexity"] * 2),
            round_index=1,
        )

        assert judgment.next_queries == ["attention complexity"]

    def test_long_model_query_is_truncated(self) -> None:
        judgment = judge_round(
            unanswerable(missing=[], next_queries=["attention " * 60]), round_index=1
        )

        assert len(judgment.next_queries[0]) <= 120

    def test_can_continue_still_respects_budget(self) -> None:
        judgment = judge_round(
            unanswerable(missing=[], next_queries=["attention complexity"]),
            round_index=3,
            can_continue=False,
        )

        assert judgment.can_continue is False
        assert judgment.next_queries == []
