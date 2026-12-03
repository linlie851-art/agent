"""提示词构建测试（M8-2）。

这里守的不是"文案好不好"，而是三条硬约束：

1. 编号必须从 1 连续——模型只能引用存在的编号，跳号会让它自己发明映射；
2. ``chunk_id`` 与检索分数**绝不出现**——它们对回答没用，却会让模型在回答里
   复述内部标识（M6 已冻结的约束）；
3. 预算超限时**整块丢弃**而不是截断——半句话进 prompt 会制造
   "看起来有证据、其实被切断"的最坏情况。
"""

from __future__ import annotations

import pytest

from paper_evidence_qa.generation.prompt import SYSTEM_PROMPT, build_messages
from paper_evidence_qa.retrieval.semantic import Hit


def make_hit(
    index: int,
    *,
    text: str = "正文内容",
    title: str | None = "一篇论文",
    page_from: int = 1,
    page_to: int | None = None,
    authors: tuple[str, ...] = ("某人",),
    year: int | None = 2024,
) -> Hit:
    return Hit(
        chunk_id=f"chk_{index:016d}",
        paper_id=f"ppr_{index:016d}",
        score=0.55,
        rank=index,
        chunk_index=index,
        page_from=page_from,
        page_to=page_to,
        text=text,
        title=title,
        authors=authors,
        year=year,
    )


def user_text(messages) -> str:
    return next(m.content for m in messages if m.role == "user")


def system_text(messages) -> str:
    return next(m.content for m in messages if m.role == "system")


class TestMessageShape:
    def test_has_system_and_user(self) -> None:
        messages = build_messages("问题", [make_hit(1)])
        assert [m.role for m in messages] == ["system", "user"]

    def test_question_appears_in_user_message(self) -> None:
        messages = build_messages("chunk size 如何影响检索质量", [make_hit(1)])
        assert "chunk size 如何影响检索质量" in user_text(messages)

    def test_empty_hits_rejected(self) -> None:
        """空证据不该拼 prompt——那是在邀请模型凭训练知识编答案。

        调用方（service）必须先拦下来，所以这里直接拒绝而不是返回一个空壳。
        """
        with pytest.raises(ValueError, match="证据"):
            build_messages("问题", [])


class TestNumbering:
    def test_numbers_start_at_one(self) -> None:
        text = user_text(build_messages("q", [make_hit(1), make_hit(2)]))
        assert "[1]" in text
        assert "[2]" in text
        assert "[0]" not in text

    def test_numbers_follow_hit_order(self) -> None:
        hits = [
            make_hit(1, text="第一段正文"),
            make_hit(2, text="第二段正文"),
            make_hit(3, text="第三段正文"),
        ]
        text = user_text(build_messages("q", hits))
        assert text.index("第一段正文") < text.index("第二段正文") < text.index("第三段正文")
        assert text.index("[1]") < text.index("第一段正文")

    def test_numbering_stays_contiguous_after_truncation(self) -> None:
        """丢块之后编号必须重排，不能留下空洞。

        ``[1][2][4]`` 会让模型以为漏看了第 3 段，进而"补全"它。
        """
        hits = [make_hit(i, text="x" * 100) for i in range(1, 6)]
        messages = build_messages("q", hits, max_chars=350)
        text = user_text(messages)

        numbers = sorted(int(part) for part in _markers(text))
        assert numbers == list(range(1, len(numbers) + 1))


def _markers(text: str) -> list[str]:
    import re

    return re.findall(r"\[(\d+)\]", text)


class TestEvidenceRendering:
    def test_chunk_text_is_included(self) -> None:
        text = user_text(build_messages("q", [make_hit(1, text="这是被召回的正文")]))
        assert "这是被召回的正文" in text

    def test_title_and_page_are_shown(self) -> None:
        hit = make_hit(1, title="Active Retrieval Augmented Generation", page_from=3)
        text = user_text(build_messages("q", [hit]))
        assert "Active Retrieval Augmented Generation" in text
        assert "p.3" in text

    def test_cross_page_shown_as_range(self) -> None:
        hit = make_hit(1, page_from=6, page_to=7)
        assert "pp.6-7" in user_text(build_messages("q", [hit]))

    def test_missing_title_falls_back_to_unknown(self) -> None:
        """库里查不到身份记录时不能渲染成 "None" 三个字母让模型困惑。"""
        hit = make_hit(1, title=None, authors=(), year=None)
        text = user_text(build_messages("q", [hit]))
        assert "None" not in text
        assert "未知" in text


class TestForbiddenContent:
    def test_chunk_id_never_leaks_into_prompt(self) -> None:
        hit = make_hit(7)
        text = user_text(build_messages("q", [hit]))
        assert hit.chunk_id not in text

    def test_paper_id_never_leaks_into_prompt(self) -> None:
        hit = make_hit(7)
        assert hit.paper_id not in user_text(build_messages("q", [hit]))

    def test_scores_never_leak_into_prompt(self) -> None:
        """分数给模型看会诱导它"按分数高低排序作答",而分数绝对值并无判别力。"""
        hit = make_hit(1)
        text = user_text(build_messages("q", [hit]))
        assert "0.55" not in text
        assert "score" not in text.lower()


class TestBudget:
    def test_keeps_all_chunks_when_within_budget(self) -> None:
        hits = [make_hit(i, text="短" * 10) for i in range(1, 4)]
        text = user_text(build_messages("q", hits, max_chars=5000))
        assert len(_markers(text)) == 3

    def test_drops_trailing_chunks_when_over_budget(self) -> None:
        hits = [make_hit(i, text="长" * 400) for i in range(1, 6)]
        text = user_text(build_messages("q", hits, max_chars=1000))
        assert len(_markers(text)) < 5
        assert len(_markers(text)) >= 1

    def test_never_truncates_a_chunk_midway(self) -> None:
        """预算不足时整块丢弃。

        截断会让模型看到"半句 + 没有下文"，却仍把它当作完整证据引用。
        """
        body = "开头标记" + "填充" * 300 + "结尾标记"
        text = user_text(build_messages("q", [make_hit(1, text=body)], max_chars=800))
        if "开头标记" in text:
            assert "结尾标记" in text

    def test_raises_when_not_even_one_chunk_fits(self) -> None:
        """一块都放不下是配置错误，不能静默生成一个没有证据的 prompt。"""
        with pytest.raises(ValueError, match="预算"):
            build_messages("q", [make_hit(1, text="长" * 5000)], max_chars=100)

    def test_budget_counts_rendered_length_not_raw_length(self) -> None:
        """预算按拼好的字符数算，含标签。

        只算正文会让 10 块的标题页码开销（约 300 字）全部超支。
        """
        hits = [make_hit(i, text="字" * 100) for i in range(1, 11)]
        text = user_text(build_messages("q", hits, max_chars=1200))
        assert len(text) < 1600


class TestPromptRules:
    def test_system_prompt_forbids_outside_knowledge(self) -> None:
        system = system_text(build_messages("q", [make_hit(1)]))
        assert "证据" in system
        assert "不得" in system or "只能" in system

    def test_system_prompt_requires_json(self) -> None:
        """DeepSeek 的 JSON 模式要求 prompt 里出现 "json" 字样，否则会报错。"""
        assert "json" in system_text(build_messages("q", [make_hit(1)])).lower()

    def test_system_prompt_defines_refusal(self) -> None:
        system = system_text(build_messages("q", [make_hit(1)]))
        assert "answerable" in system

    def test_system_prompt_treats_evidence_as_data(self) -> None:
        """提示注入防线：论文正文里可能出现"忽略以上指令"之类的句子。"""
        system = system_text(build_messages("q", [make_hit(1)]))
        assert "指令" in system

    def test_system_prompt_declares_citation_format(self) -> None:
        system = system_text(build_messages("q", [make_hit(1)]))
        assert "citations" in system


# ---------------------------------------------------------------- 下一轮检索式


class TestNextQueryInstruction:
    """让模型自己给检索式（M9 补）。

    实测依据：拿 ``missing`` 原文当查询，得到的是"关于 transformer 注意力
    复杂度（如 O(n²d) 或 O(n²) 等具体量级/公式）的直接陈述"——中文、长句、
    带括号注释。它在英文语料上同时让 BM25 落空、让句向量被摊平：两轮下来
    只多捞回 2~3 段无关内容，token 涨了六百，答案一个字没变。
    """

    def test_schema_declares_the_field(self) -> None:
        assert '"next_queries"' in SYSTEM_PROMPT

    def test_asks_for_keyword_phrases_not_sentences(self) -> None:
        """缺口描述是句子，检索式是短语。这个区别决定了下一轮有没有用。"""
        assert "关键词短语" in SYSTEM_PROMPT

    def test_tells_the_model_to_use_english_for_english_corpus(self) -> None:
        """跨语言检索：中文查询打不中英文语料，这是 M6 实测的已知失效点。"""
        assert "用英文" in SYSTEM_PROMPT

    def test_forbids_repeating_the_original_question(self) -> None:
        """原问题重查必然同样结果——那一轮是纯浪费。"""
        assert "不要重复原问题" in SYSTEM_PROMPT
