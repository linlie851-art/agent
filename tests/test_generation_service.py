"""回答组装的端到端测试（M8-4）。

这是 M8 的出口：``Hit`` → prompt → 模型 → 校验 → ``Answer`` 契约对象。
测试重点不在"文案好不好"，而在**证据链是否真的能反查回去**。
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import pytest

from paper_evidence_qa.generation.chat import ChatResult
from paper_evidence_qa.generation.parse import GenerationParseError
from paper_evidence_qa.generation.service import AnswerGenerator
from paper_evidence_qa.retrieval.semantic import Hit
from paper_evidence_qa.schemas import SupportType
from paper_evidence_qa.storage.answer_store import AnswerStore


class FakeChat:
    """假模型：只回一句话，并记录收到的消息。"""

    model_name = "fake-chat"

    def __init__(self, reply: str | None = None) -> None:
        self.reply = reply if reply is not None else _json_answer()
        self.calls: list[tuple[list, dict]] = []

    def complete(self, messages, **kwargs) -> ChatResult:
        self.calls.append((list(messages), dict(kwargs)))
        return ChatResult(
            content=self.reply,
            model=self.model_name,
            finish_reason="stop",
            prompt_tokens=100,
            completion_tokens=20,
        )


def _json_answer(**overrides) -> str:
    base = {
        "answerable": True,
        "summary": "分块越大，语义越容易被摊平。",
        "claims": [
            {"text": "块大小增大会削弱 top-1 与 top-k 的分数差。", "citations": [1]},
            {"text": "混合检索在小 k 下更稳。", "citations": [1, 2]},
        ],
        "conflicts": [],
        "missing": [],
    }
    base.update(overrides)
    return json.dumps(base, ensure_ascii=False)


def make_hit(index: int, *, text: str | None = None, page_from: int | None = 3) -> Hit:
    return Hit(
        chunk_id=f"chk_{index:016d}",
        paper_id=f"ppr_{index:016d}",
        score=0.55,
        rank=index,
        chunk_index=index,
        page_from=page_from,
        page_to=page_from,
        text=text or f"第 {index} 段的正文内容",
        title=f"论文 {index}",
        authors=("某人",),
        year=2024,
    )


class TestRefusalWithoutModelCall:
    def test_empty_hits_refuses_without_calling_model(self) -> None:
        """空召回直接拒答。

        这是整条链路唯一"确定不该花那 1 秒钟"的位置：给了空证据还去问模型，
        等于邀请它凭训练知识作答，而这正是要防的事。
        """
        chat = FakeChat()
        result = AnswerGenerator(chat).answer("库里没有的问题", [])

        assert result.answer.refused is True
        assert result.answer.claims == []
        assert result.answer.refusal_reason
        assert chat.calls == []

    def test_model_failure_propagates(self) -> None:
        """模型调用失败必须抛出来，不能变成"拒答"。

        把异常吞成拒答会让评估时的"拒答率"失去意义——那里面混进了网络故障。
        """

        class BoomChat:
            model_name = "boom"

            def complete(self, messages, **kwargs):
                raise RuntimeError("upstream down")

        with pytest.raises(RuntimeError, match="upstream"):
            AnswerGenerator(BoomChat()).answer("问题", [make_hit(1)])


class TestEvidenceMapping:
    def test_cited_chunks_become_evidence(self) -> None:
        result = AnswerGenerator(FakeChat()).answer("问题", [make_hit(1), make_hit(2)])

        chunk_ids = {ev.chunk_id for ev in result.evidence}
        assert chunk_ids == {"chk_0000000000000001", "chk_0000000000000002"}

    def test_uncited_chunks_are_not_evidence(self) -> None:
        """召回但没被引用的块，不塞进 Answer。

        ``Evidence`` 的语义是"被引用的证据"，不是"召回结果"。混进去会让
        "引用覆盖率"这类指标失真。
        """
        hits = [make_hit(1), make_hit(2), make_hit(3)]
        reply = _json_answer(
            claims=[{"text": "只引了第一段", "citations": [1]}],
            summary="摘要",
        )
        result = AnswerGenerator(FakeChat(reply)).answer("问题", hits)

        assert [ev.chunk_id for ev in result.evidence] == ["chk_0000000000000001"]
        assert result.diagnostics.unused_hits == 2

    def test_claim_evidence_ids_resolve(self) -> None:
        result = AnswerGenerator(FakeChat()).answer("问题", [make_hit(1), make_hit(2)])

        known = {ev.evidence_id for ev in result.evidence}
        for claim in result.answer.claims:
            assert claim.evidence_ids
            assert set(claim.evidence_ids) <= known

    def test_citation_numbers_map_to_hit_order(self) -> None:
        """``[1]`` 必须指向送进 prompt 的第一块，不是库里排序后的第一块。"""
        hits = [make_hit(7), make_hit(8)]
        reply = _json_answer(
            claims=[{"text": "引用第二块", "citations": [2]}], summary="摘要"
        )
        result = AnswerGenerator(FakeChat(reply)).answer("问题", hits)

        assert result.evidence[0].chunk_id == "chk_0000000000000008"

    def test_evidence_quote_is_verbatim(self) -> None:
        """``quote`` 内部必须逐字——它是读者反查原文的凭据。

        首尾空白会被 M1 的 ``str_strip_whitespace=True`` 去掉，这是全局且已冻结的
        配置，无法为单个字段绕过。内部空格与换行完整保留，用 quote 去 chunks 表
        里检索不受影响，因此接受这个偏差并在此显式记录，而不是假装它不存在。
        """
        body = "  原文   有多余空格  \n和换行  "
        result = AnswerGenerator(FakeChat(_json_answer(
            claims=[{"text": "断言", "citations": [1]}], summary="摘要"
        ))).answer("问题", [make_hit(1, text=body)])

        assert result.evidence[0].quote == body.strip()
        assert "原文   有多余空格  \n和换行" in result.evidence[0].quote

    def test_evidence_is_local_fulltext(self) -> None:
        result = AnswerGenerator(FakeChat()).answer("问题", [make_hit(1)])
        ev = result.evidence[0]

        assert ev.is_local is True
        assert ev.source_type is SupportType.FULLTEXT
        assert ev.chunk_id is not None

    def test_evidence_ids_are_deterministic(self) -> None:
        """同一块原文两次引用应得到同一个 evidence_id，M11 才能跨运行对齐。"""
        gen = AnswerGenerator(FakeChat())
        first = gen.answer("问题", [make_hit(1)])
        second = gen.answer("问题", [make_hit(1)])
        assert first.evidence[0].evidence_id == second.evidence[0].evidence_id

    def test_missing_page_falls_back_to_chunk_locator(self) -> None:
        """没有页码时不能伪造 p.1，退化成块序号即可。"""
        result = AnswerGenerator(FakeChat()).answer("问题", [make_hit(1, page_from=None)])
        ev = result.evidence[0]

        assert ev.locator.page_from is None
        assert ev.locator.section_path

    def test_out_of_range_budget_score_is_clamped(self) -> None:
        """BM25 原始分可超过 1，直接塞进 ``retrieval_score`` 会让契约校验炸掉。"""
        hit = Hit(
            chunk_id="chk_0000000000000001",
            paper_id="ppr_0000000000000001",
            score=8.75,
            rank=1,
            chunk_index=1,
            page_from=1,
            page_to=1,
            text="正文",
        )
        result = AnswerGenerator(FakeChat()).answer("问题", [hit])
        assert result.evidence[0].retrieval_score == 1.0


class TestRefusalPath:
    def test_model_declines_and_reason_is_kept(self) -> None:
        reply = json.dumps(
            {
                "answerable": False,
                "summary": "现有证据没有讨论 chunk size 对召回的影响。",
                "claims": [],
                "missing": ["缺少 chunk size 与 recall 的对照实验数据"],
            },
            ensure_ascii=False,
        )
        result = AnswerGenerator(FakeChat(reply)).answer("问题", [make_hit(1)])

        assert result.answer.refused is True
        assert "chunk size" in result.answer.refusal_reason
        assert result.answer.claims == []

    def test_refusal_lists_missing_when_summary_absent(self) -> None:
        reply = json.dumps(
            {"answerable": False, "claims": [], "missing": ["缺 A", "缺 B"]},
            ensure_ascii=False,
        )
        result = AnswerGenerator(FakeChat(reply)).answer("问题", [make_hit(1)])

        assert "缺 A" in result.answer.refusal_reason
        assert "缺 B" in result.answer.refusal_reason

    def test_no_evidence_created_on_refusal(self) -> None:
        reply = json.dumps({"answerable": False, "summary": "答不了"}, ensure_ascii=False)
        result = AnswerGenerator(FakeChat(reply)).answer("问题", [make_hit(1)])
        assert result.evidence == ()


class TestAnswerContract:
    def test_answer_passes_contract_validation(self) -> None:
        result = AnswerGenerator(FakeChat()).answer("问题", [make_hit(1), make_hit(2)])
        assert result.answer.summary
        assert result.answer.refused is False
        assert len(result.answer.claims) == 2

    def test_summary_falls_back_to_first_claim(self) -> None:
        """契约要求非拒答必须有 summary；模型漏写时用第一条断言兜底。

        宁可让摘要不完美，也不该因为一个字段缺失丢掉整批有效引用。
        """
        reply = json.dumps(
            {"answerable": True, "claims": [{"text": "唯一一条断言", "citations": [1]}]},
            ensure_ascii=False,
        )
        result = AnswerGenerator(FakeChat(reply)).answer("问题", [make_hit(1)])
        assert result.answer.summary == "唯一一条断言"

    def test_support_type_is_fulltext(self) -> None:
        result = AnswerGenerator(FakeChat()).answer("问题", [make_hit(1)])
        assert all(c.support_type is SupportType.FULLTEXT for c in result.answer.claims)

    def test_claim_ids_are_unique(self) -> None:
        result = AnswerGenerator(FakeChat()).answer("问题", [make_hit(1), make_hit(2)])
        ids = [c.claim_id for c in result.answer.claims]
        assert len(ids) == len(set(ids))

    def test_all_claims_dropped_turns_into_refusal(self) -> None:
        """声称答得了，却一条有效引用都给不出。

        这种情况不能硬着头皮返回一个没有引用的"答案"——那就是本课题要防的
        "看起来有依据、实际无依据"。
        """
        reply = _json_answer(claims=[{"text": "编的", "citations": [99]}])
        result = AnswerGenerator(FakeChat(reply)).answer("问题", [make_hit(1)])

        assert result.answer.refused is True
        assert result.answer.claims == []

    def test_invalid_json_raises(self) -> None:
        with pytest.raises(GenerationParseError):
            AnswerGenerator(FakeChat("我觉得这个问题的答案是……")).answer(
                "问题", [make_hit(1)]
            )


class TestPromptContract:
    def test_uses_json_mode_and_zero_temperature(self) -> None:
        chat = FakeChat()
        AnswerGenerator(chat).answer("问题", [make_hit(1)])

        _, kwargs = chat.calls[0]
        assert kwargs["json_mode"] is True
        assert kwargs["temperature"] == 0.0

    def test_evidence_budget_truncates_hits(self) -> None:
        """预算裁剪后引用编号仍指向正确块——编号是相对裁剪后的列表算的。"""
        hits = [make_hit(i, text="长" * 300) for i in range(1, 6)]
        chat = FakeChat(_json_answer(
            claims=[{"text": "引用最后一块", "citations": [2]}], summary="摘要"
        ))
        result = AnswerGenerator(chat, max_chars=800).answer("问题", hits)

        assert len(result.used_hits) == 2
        assert result.evidence[0].chunk_id == result.used_hits[1].chunk_id

    def test_usage_is_recorded(self) -> None:
        """M11 要报"每题多少 token"，这里丢了就再也拿不回来。"""
        result = AnswerGenerator(FakeChat()).answer("问题", [make_hit(1)])
        assert result.prompt_tokens == 100
        assert result.completion_tokens == 20

    def test_question_is_preserved_verbatim(self) -> None:
        question = "  chunk size  对 recall@k 的影响  "
        result = AnswerGenerator(FakeChat()).answer(question, [make_hit(1)])
        assert result.answer.question == question.strip()


class TestAnswerStore:
    def test_roundtrip(self, tmp_path: Path) -> None:
        result = AnswerGenerator(FakeChat()).answer("问题", [make_hit(1)])
        store = AnswerStore(tmp_path / "kb.sqlite3")
        try:
            answer_id = store.save(
                result, kb_version="kb_test", mode="hybrid", asked_at=datetime.now(UTC)
            )
            loaded = store.load(answer_id)

            assert loaded["question"] == "问题"
            assert loaded["kb_version"] == "kb_test"
            assert loaded["mode"] == "hybrid"
            assert json.loads(loaded["answer_json"])["summary"] == result.answer.summary
        finally:
            store.close()

    def test_refusal_is_stored_too(self, tmp_path: Path) -> None:
        """拒答记录同样要留。评估"该拒未拒/不该拒却拒"全得靠它。"""
        result = AnswerGenerator(FakeChat()).answer("问题", [])
        store = AnswerStore(tmp_path / "kb.sqlite3")
        try:
            answer_id = store.save(result, kb_version="kb_test", mode="semantic")
            loaded = store.load(answer_id)
            assert json.loads(loaded["answer_json"])["refused"] is True
        finally:
            store.close()

    def test_unknown_id_raises(self, tmp_path: Path) -> None:
        store = AnswerStore(tmp_path / "kb.sqlite3")
        try:
            with pytest.raises(KeyError):
                store.load("ans_0000000000000000")
        finally:
            store.close()

    def test_same_answer_twice_keeps_two_rows(self, tmp_path: Path) -> None:
        """问两遍同一个问题要留两条：M11 要比"两次答得一样吗"。"""
        gen = AnswerGenerator(FakeChat())
        store = AnswerStore(tmp_path / "kb.sqlite3")
        try:
            first = store.save(gen.answer("问题", [make_hit(1)]), kb_version="kb_x")
            second = store.save(gen.answer("问题", [make_hit(1)]), kb_version="kb_x")
            assert first != second
            assert len(store.list_recent()) == 2
        finally:
            store.close()
