"""模型输出解析与引用校验测试（M8-3）。

这一层是整条回答链路唯一能拦住"编造引用"的地方，所以测试密度最高。

原则：**能救的救，救不了的记下来，绝不悄悄改写成看起来正常的答案**。

- 越界编号（模型引用了不存在的第 9 段）→ 剔除该编号，剔除后无引用则整条断言丢弃
- 无引用的断言 → 丢弃并计数。绝不"自动挂上最相关的一条"，那是伪造引用
- 结构损坏的条目 → 跳过并计数
- 整个 JSON 不合法 → 抛错。降级成空答案会让 M11 把"解析崩了"误判成"模型拒答"
"""

from __future__ import annotations

import json

import pytest

from paper_evidence_qa.generation.parse import (
    GenerationParseError,
    parse_answer,
)


def payload(**overrides) -> str:
    base = {
        "answerable": True,
        "summary": "分块大小会影响召回粒度。",
        "claims": [{"text": "块越大，语义被摊平得越厉害。", "citations": [1]}],
        "conflicts": [],
        "missing": [],
    }
    base.update(overrides)
    return json.dumps(base, ensure_ascii=False)


class TestHappyPath:
    def test_parses_claim_and_citations(self) -> None:
        parsed = parse_answer(payload(), evidence_count=3)
        assert parsed.answerable is True
        assert parsed.claims[0].text == "块越大，语义被摊平得越厉害。"
        assert parsed.claims[0].citations == (1,)
        assert parsed.summary == "分块大小会影响召回粒度。"

    def test_keeps_full_text_without_rewriting(self) -> None:
        long_text = "这是一条很长的断言。" * 50
        parsed = parse_answer(
            payload(claims=[{"text": long_text, "citations": [1]}]), evidence_count=3
        )
        assert parsed.claims[0].text == long_text

    def test_multiple_citations_sorted_and_deduplicated(self) -> None:
        parsed = parse_answer(
            payload(claims=[{"text": "断言", "citations": [3, 1, 3, 2]}]),
            evidence_count=3,
        )
        assert parsed.claims[0].citations == (1, 2, 3)

    def test_refusal_payload(self) -> None:
        parsed = parse_answer(
            json.dumps(
                {
                    "answerable": False,
                    "summary": "现有证据没有讨论这个问题。",
                    "claims": [],
                    "missing": ["需要关于 chunk size 与 recall 的定量结果"],
                },
                ensure_ascii=False,
            ),
            evidence_count=3,
        )
        assert parsed.answerable is False
        assert parsed.claims == ()
        assert parsed.missing == ("需要关于 chunk size 与 recall 的定量结果",)

    def test_no_diagnostics_when_everything_valid(self) -> None:
        parsed = parse_answer(payload(), evidence_count=3)
        assert parsed.diagnostics.out_of_range == ()
        assert parsed.diagnostics.dropped_claims == 0


class TestCitationValidation:
    def test_out_of_range_citation_dropped(self) -> None:
        """越界编号要剔掉，但**必须记录下来**——这是模型在编引用的直接证据。"""
        parsed = parse_answer(
            payload(claims=[{"text": "断言", "citations": [1, 9]}]), evidence_count=3
        )
        assert parsed.claims[0].citations == (1,)
        assert parsed.diagnostics.out_of_range == (9,)

    def test_all_out_of_range_drops_the_claim(self) -> None:
        """整条断言的引用全是编的，那这条断言就是无源之水。"""
        parsed = parse_answer(
            payload(claims=[{"text": "编的", "citations": [8, 9]}]), evidence_count=3
        )
        assert parsed.claims == ()
        assert parsed.diagnostics.dropped_claims == 1
        assert parsed.diagnostics.out_of_range == (8, 9)

    def test_zero_and_negative_are_out_of_range(self) -> None:
        parsed = parse_answer(
            payload(claims=[{"text": "断言", "citations": [0, -1, 2]}]), evidence_count=3
        )
        assert parsed.claims[0].citations == (2,)

    def test_claim_without_citations_is_dropped(self) -> None:
        parsed = parse_answer(
            payload(claims=[{"text": "没有出处的断言", "citations": []}]),
            evidence_count=3,
        )
        assert parsed.claims == ()
        assert parsed.diagnostics.dropped_claims == 1

    def test_missing_citations_field_is_dropped(self) -> None:
        parsed = parse_answer(payload(claims=[{"text": "没有 citations 字段"}]), evidence_count=3)
        assert parsed.claims == ()
        assert parsed.diagnostics.dropped_claims == 1

    def test_string_numbers_are_accepted(self) -> None:
        """模型偶尔把编号写成字符串。这不影响引用是否真实，可以救。"""
        parsed = parse_answer(
            payload(claims=[{"text": "断言", "citations": ["1", "2"]}]), evidence_count=3
        )
        assert parsed.claims[0].citations == (1, 2)

    def test_boolean_is_not_a_citation_number(self) -> None:
        """Python 里 True == 1，不显式排除就会把 true 当成第 1 段证据。"""
        parsed = parse_answer(
            payload(claims=[{"text": "断言", "citations": [True, 2]}]), evidence_count=3
        )
        assert parsed.claims[0].citations == (2,)

    def test_non_numeric_citation_is_ignored(self) -> None:
        parsed = parse_answer(
            payload(claims=[{"text": "断言", "citations": ["abc", 1]}]), evidence_count=3
        )
        assert parsed.claims[0].citations == (1,)

    def test_float_with_fraction_is_ignored(self) -> None:
        parsed = parse_answer(
            payload(claims=[{"text": "断言", "citations": [1.5, 2]}]), evidence_count=3
        )
        assert parsed.claims[0].citations == (2,)

    def test_evidence_count_zero_drops_everything(self) -> None:
        parsed = parse_answer(payload(), evidence_count=0)
        assert parsed.claims == ()


class TestStructureTolerance:
    def test_strips_markdown_fence(self) -> None:
        """模型不遵守"不要代码围栏"时会包一层。剥掉即可，不必整条失败。"""
        fenced = "```json\n" + payload() + "\n```"
        parsed = parse_answer(fenced, evidence_count=3)
        assert parsed.claims
        assert parsed.diagnostics.had_markdown_fence is True

    def test_fence_with_broken_json_still_raises(self) -> None:
        with pytest.raises(GenerationParseError):
            parse_answer("```json\n{not json}\n```", evidence_count=3)

    def test_invalid_json_raises(self) -> None:
        with pytest.raises(GenerationParseError, match="JSON"):
            parse_answer("模型说了一段话但没有给 JSON", evidence_count=3)

    def test_json_array_raises(self) -> None:
        with pytest.raises(GenerationParseError):
            parse_answer("[1, 2, 3]", evidence_count=3)

    def test_empty_string_raises(self) -> None:
        with pytest.raises(GenerationParseError):
            parse_answer("   ", evidence_count=3)

    def test_null_claims_treated_as_empty(self) -> None:
        parsed = parse_answer(payload(claims=None), evidence_count=3)
        assert parsed.claims == ()

    def test_claim_without_text_is_skipped(self) -> None:
        parsed = parse_answer(
            payload(claims=[{"citations": [1]}, {"text": "好的断言", "citations": [1]}]),
            evidence_count=3,
        )
        assert len(parsed.claims) == 1
        assert parsed.diagnostics.skipped_items == 1

    def test_blank_claim_text_is_skipped(self) -> None:
        parsed = parse_answer(
            payload(claims=[{"text": "   ", "citations": [1]}]), evidence_count=3
        )
        assert parsed.claims == ()

    def test_claim_not_a_dict_is_skipped(self) -> None:
        parsed = parse_answer(
            payload(claims=["直接给了一句话", {"text": "正常", "citations": [1]}]),
            evidence_count=3,
        )
        assert len(parsed.claims) == 1
        assert parsed.diagnostics.skipped_items == 1


class TestAnswerableInference:
    def test_missing_flag_with_claims_infers_true(self) -> None:
        raw = json.dumps(
            {"summary": "答", "claims": [{"text": "断言", "citations": [1]}]},
            ensure_ascii=False,
        )
        parsed = parse_answer(raw, evidence_count=3)
        assert parsed.answerable is True
        assert parsed.diagnostics.inferred_answerable is True

    def test_missing_flag_without_claims_infers_false(self) -> None:
        parsed = parse_answer(json.dumps({"summary": "不知道"}), evidence_count=3)
        assert parsed.answerable is False
        assert parsed.diagnostics.inferred_answerable is True

    def test_true_but_all_claims_dropped_is_recorded(self) -> None:
        """声称能答却给不出任何有效引用，是"硬答"的典型形态。

        这里不替它转成拒答（否定式断言本来就不需要引用），但必须留下标记，
        让评估时能把它挑出来。
        """
        parsed = parse_answer(
            payload(claims=[{"text": "编的", "citations": [9]}]), evidence_count=3
        )
        assert parsed.answerable is True
        assert parsed.claims == ()
        assert parsed.diagnostics.unreferenced_answer is True


class TestConflicts:
    def test_valid_conflict_kept(self) -> None:
        parsed = parse_answer(
            payload(
                conflicts=[{"citations": [1, 2], "description": "一处说 A，一处说非 A"}]
            ),
            evidence_count=3,
        )
        assert parsed.conflicts[0].citations == (1, 2)
        assert "非 A" in parsed.conflicts[0].description

    def test_conflict_with_single_citation_dropped(self) -> None:
        """契约要求冲突至少两条证据，一条证据谈不上冲突。"""
        parsed = parse_answer(
            payload(conflicts=[{"citations": [1], "description": "自相矛盾"}]),
            evidence_count=3,
        )
        assert parsed.conflicts == ()

    def test_conflict_with_out_of_range_dropped(self) -> None:
        parsed = parse_answer(
            payload(conflicts=[{"citations": [1, 9], "description": "x"}]),
            evidence_count=3,
        )
        assert parsed.conflicts == ()

    def test_conflict_without_description_dropped(self) -> None:
        parsed = parse_answer(
            payload(conflicts=[{"citations": [1, 2]}]), evidence_count=3
        )
        assert parsed.conflicts == ()


class TestMissing:
    def test_missing_items_kept_verbatim(self) -> None:
        parsed = parse_answer(
            payload(answerable=False, claims=[], missing=["缺 A", "缺 B"]),
            evidence_count=3,
        )
        assert parsed.missing == ("缺 A", "缺 B")

    def test_blank_missing_items_filtered(self) -> None:
        parsed = parse_answer(
            payload(answerable=False, claims=[], missing=["", "  ", "缺 A"]),
            evidence_count=3,
        )
        assert parsed.missing == ("缺 A",)

    def test_missing_not_a_list_is_ignored(self) -> None:
        parsed = parse_answer(
            payload(answerable=False, claims=[], missing="缺 A"), evidence_count=3
        )
        assert parsed.missing == ()
        assert parsed.diagnostics.skipped_items >= 1


# ---------------------------------------------------------------- 下一轮检索式


class TestNextQueries:
    def test_parses_list(self) -> None:
        parsed = parse_answer(
            payload(next_queries=["attention complexity", "O(n^2) memory"]),
            evidence_count=3,
        )
        assert parsed.next_queries == ("attention complexity", "O(n^2) memory")

    def test_absent_field_yields_empty(self) -> None:
        assert parse_answer(payload(), evidence_count=3).next_queries == ()

    def test_dedupes(self) -> None:
        parsed = parse_answer(
            payload(next_queries=["chunk size", "chunk size"]), evidence_count=3
        )
        assert parsed.next_queries == ("chunk size",)

    def test_drops_blank_and_non_string(self) -> None:
        parsed = parse_answer(
            payload(next_queries=["  ", 42, "chunk size", None]), evidence_count=3
        )
        assert parsed.next_queries == ("chunk size",)

    def test_caps_at_three(self) -> None:
        """一轮只查一条，多余的没用；但留几条方便人工看模型在想什么。"""
        parsed = parse_answer(
            payload(next_queries=["a", "b", "c", "d", "e"]), evidence_count=3
        )
        assert parsed.next_queries == ("a", "b", "c")

    def test_not_a_list_yields_empty(self) -> None:
        parsed = parse_answer(payload(next_queries="attention"), evidence_count=3)
        assert parsed.next_queries == ()

    def test_does_not_count_as_structural_damage(self) -> None:
        """这个字段是锦上添花：格式不对退回用 missing 生成查询即可。

        计入 ``skipped_items`` 会稀释"模型输出崩了多少"这个信号。
        """
        parsed = parse_answer(payload(next_queries="不是列表"), evidence_count=3)
        assert parsed.diagnostics.skipped_items == 0

    def test_parsed_even_when_answerable_is_false(self) -> None:
        parsed = parse_answer(
            payload(
                answerable=False,
                claims=[],
                missing=["缺少复杂度分析"],
                next_queries=["attention complexity"],
            ),
            evidence_count=3,
        )
        assert parsed.answerable is False
        assert parsed.next_queries == ("attention complexity",)
