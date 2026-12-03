"""回答组装（M8-4）。

把 ``Hit`` 变成 M1 契约的 ``Answer``。这一层只做四件事，每件都有明确的边界：

1. **空召回直接拒答**，一次模型调用都不发。给了空证据还去问模型，
   等于邀请它凭训练知识作答——而防止这件事正是本模块存在的理由。
2. **拼 prompt、调模型、解析**。三件事分别委托给 ``prompt`` 与 ``parse``，
   这里不掺任何字符串处理逻辑。
3. **把引用编号落成 ``Evidence``**。只收被引用的块：``Evidence`` 的语义是
   "被引用的证据"，不是"召回结果"，混进去会让引用覆盖率失真。
4. **失败就抛**。模型异常、JSON 不合法一律向上抛，绝不转成拒答——
   否则评估里的"拒答率"会混进网络故障与解析崩溃。

``support_type`` 由代码按"多证据取最低等级"计算，不采信模型自述（契约要求）。
当前本地链路只有全文证据，该规则暂时恒等于 ``fulltext``；等 M9 接入摘要证据后它会真正生效。
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import UTC, datetime

from paper_evidence_qa.generation.chat import ChatModel
from paper_evidence_qa.generation.parse import (
    CitationDiagnostics,
    ParsedAnswer,
    parse_answer,
)
from paper_evidence_qa.generation.prompt import DEFAULT_MAX_CHARS, build_messages, fit_hits
from paper_evidence_qa.ids import deterministic_id
from paper_evidence_qa.retrieval.semantic import Hit
from paper_evidence_qa.schemas import (
    Answer,
    Claim,
    ConflictPair,
    Evidence,
    Locator,
    SourceName,
    SupportType,
)

EMPTY_RECALL_REFUSAL = "知识库中没有检索到与问题相关的内容，无法给出有证据支撑的回答。"
"""空召回时的固定话术。写成常量便于评估时把这批样本单独挑出来。"""

_SUPPORT_RANK = {
    SupportType.INFERENCE: 0,
    SupportType.METADATA: 1,
    SupportType.ABSTRACT: 2,
    SupportType.FULLTEXT: 3,
}
"""证据等级从弱到强。组合时取最小，即"最弱的那条决定了整条断言的可信度"。"""


@dataclass(frozen=True)
class AnswerResult:
    """一次问答的完整产物，含契约对象、证据链与诊断。

    ``evidence`` 单独拿出来而不是挂在 ``Answer`` 上，是因为 M1 契约定死了
    ``Answer`` 只存 ``evidence_ids``——证据本体归 ``Evidence`` 集合管。
    """

    answer: Answer
    evidence: tuple[Evidence, ...]
    used_hits: tuple[Hit, ...]
    """实际送进 prompt 的块。引用编号 → 这些块是唯一的映射依据。"""
    diagnostics: CitationDiagnostics
    model: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    asked_at: datetime = datetime(1970, 1, 1, tzinfo=UTC)
    answerable: bool = True
    """模型自己的判定：给它的证据够不够回答问题。

    与 ``answer.refused`` 不是一回事——拒答可能是"空召回"（没调模型）、
    "模型说不可答"、或"模型说可答却拿不出可定位引用"。编排层要靠这个字段
    区分"该换查询再试"和"问的就是库外的事"。
    """

    missing: tuple[str, ...] = ()
    """模型自述还缺什么信息。M9 拿它当下一轮的检索查询。

    这条信息在 M8 里被解析出来过、却随 ``ParsedAnswer`` 一起丢掉了——
    出 service 层就没了。编排需要它，所以补回在这里，带默认值不影响旧调用方。
    """

    next_queries: tuple[str, ...] = ()
    """模型自拟的下一轮检索式（M9 补）。

    实测依据：拿 ``missing`` 的原文去检索，得到的是"关于 transformer 注意力
    复杂度（如 O(n²d) 或 O(n²) 等具体量级/公式）的直接陈述"这种句子——中文、
    长句、带括号注释。它在英文语料上同时让 BM25 落空、让句向量被摊平，
    两轮下来只多捞回 2~3 段无关内容，token 却涨了六百。
    """


class AnswerGenerator:
    """带引用的证据回答生成器。

    无状态，可复用：同一个实例可以连续处理多个问题。
    """

    def __init__(
        self,
        chat: ChatModel,
        *,
        max_chars: int = DEFAULT_MAX_CHARS,
        temperature: float = 0.0,
        max_tokens: int | None = None,
    ) -> None:
        if max_chars <= 0:
            raise ValueError(f"max_chars 必须为正数，收到 {max_chars}")
        self._chat = chat
        self._max_chars = max_chars
        # 证据问答要可复现，温度固定 0：同一问题同一证据应得到同一答案，
        # 否则 M11 的前后对比会被采样噪声污染。
        self._temperature = temperature
        self._max_tokens = max_tokens

    def answer(
        self,
        question: str,
        hits: list[Hit] | tuple[Hit, ...],
        *,
        retrieval_round: int = 1,
        now: datetime | None = None,
    ) -> AnswerResult:
        question = question.strip()
        if not question:
            raise ValueError("问题不得为空")
        asked_at = now or datetime.now(UTC)

        if not hits:
            return self._refuse(
                question,
                EMPTY_RECALL_REFUSAL,
                diagnostics=CitationDiagnostics(),
                asked_at=asked_at,
                missing=(EMPTY_RECALL_REFUSAL,),
            )

        used_hits = fit_hits(hits, max_chars=self._max_chars)
        messages = build_messages(question, used_hits, max_chars=self._max_chars)
        chat_result = self._chat.complete(
            messages,
            temperature=self._temperature,
            json_mode=True,
            max_tokens=self._max_tokens,
        )
        parsed = parse_answer(chat_result.content, evidence_count=len(used_hits))

        common = {
            "asked_at": asked_at,
            "model": chat_result.model,
            "used_hits": used_hits,
            "prompt_tokens": chat_result.prompt_tokens,
            "completion_tokens": chat_result.completion_tokens,
        }

        if not parsed.answerable:
            return self._refuse(
                question,
                _refusal_reason(parsed),
                diagnostics=_with_hit_counts(parsed.diagnostics, used_hits, ()),
                missing=parsed.missing,
                next_queries=parsed.next_queries,
                **common,
            )

        if not parsed.claims:
            # 声称能答却拿不出任何可定位的引用。此时返回一个没有 [n] 的"答案"，
            # 就是本课题要防的"看起来有依据、实际无依据"。
            #
            # answerable 保持 True：模型确实认为能答，缺的是引用而不是知识。
            # 编排层靠 diagnostics.unreferenced_answer 把这两种"拒答"分开。
            return self._refuse(
                question,
                _unsupported_claim_reason(parsed),
                diagnostics=_with_hit_counts(parsed.diagnostics, used_hits, ()),
                answerable=True,
                missing=parsed.missing,
                **common,
            )

        evidence, by_number = _build_evidence(used_hits, parsed, retrieval_round, asked_at)
        answer = Answer(
            question=question,
            summary=parsed.summary or parsed.claims[0].text,
            claims=_build_claims(question, parsed, by_number),
            conflicts=_build_conflicts(parsed, by_number),
            refused=False,
        )
        return AnswerResult(
            answer=answer,
            evidence=evidence,
            diagnostics=_with_hit_counts(
                parsed.diagnostics, used_hits, tuple(by_number)
            ),
            # 答出来的回答也可能自述"还有 X 没覆盖到"。这在多轮编排里是
            # 有效信号：第一轮答了，但留着缺口，图可以选择再检索一轮。
            answerable=True,
            missing=parsed.missing,
            next_queries=parsed.next_queries,
            **common,
        )

    def _refuse(
        self,
        question: str,
        reason: str,
        *,
        diagnostics: CitationDiagnostics,
        asked_at: datetime,
        model: str = "",
        used_hits: tuple[Hit, ...] = (),
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        answerable: bool = False,
        missing: tuple[str, ...] = (),
        next_queries: tuple[str, ...] = (),
    ) -> AnswerResult:
        return AnswerResult(
            answer=Answer(question=question, refused=True, refusal_reason=reason),
            evidence=(),
            used_hits=used_hits,
            diagnostics=diagnostics,
            model=model,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            asked_at=asked_at,
            answerable=answerable,
            missing=missing,
            next_queries=next_queries,
        )


# ---------------------------------------------------------------------- 内部


def _with_hit_counts(
    diagnostics: CitationDiagnostics,
    used_hits: tuple[Hit, ...],
    cited_numbers: tuple[int, ...],
) -> CitationDiagnostics:
    cited = set(cited_numbers)
    return replace(
        diagnostics,
        used_hits=len(used_hits),
        unused_hits=sum(1 for n in range(1, len(used_hits) + 1) if n not in cited),
    )


def _refusal_reason(parsed: ParsedAnswer) -> str:
    """拒答理由优先用模型自己的说明，其次是它列出的缺口。"""
    if parsed.summary:
        return parsed.summary
    if parsed.missing:
        return "现有证据不足以回答该问题，缺少：" + "；".join(parsed.missing)
    return "现有证据不足以回答该问题。"


def _unsupported_claim_reason(parsed: ParsedAnswer) -> str:
    reason = "模型给出了结论，但没有任何一条能定位到原文的引用"
    if parsed.diagnostics.out_of_range:
        numbers = "、".join(str(n) for n in parsed.diagnostics.out_of_range)
        reason += f"（引用了不存在的证据编号：{numbers}）"
    return reason + "。按项目规则，无引用的内容不作为答案输出。"


def _locator(hit: Hit) -> Locator:
    """页码可用就用页码；拿不到页码时退到块序号，绝不编造 ``p.1``。"""
    if hit.page_from is not None and hit.page_from >= 1:
        return Locator(page_from=hit.page_from, page_to=hit.page_to)
    return Locator(section_path=[f"chunk {hit.chunk_index}"])


def _clamp_score(score: float) -> float:
    """契约要求 ``retrieval_score`` 落在 [0,1]。

    BM25 原始分可以超过 1（长文档累积词频），单路检索的结果若直接流入这里
    会让整条回答因校验失败而丢失。截断比丢答案划算：这个字段只用于展示
    证据强度，不参与任何计算。
    """
    return min(1.0, max(0.0, float(score)))


def _build_evidence(
    used_hits: tuple[Hit, ...],
    parsed: ParsedAnswer,
    retrieval_round: int,
    retrieved_at: datetime,
) -> tuple[tuple[Evidence, ...], dict[int, Evidence]]:
    """只把被引用的块转成证据，返回 (证据元组, 编号→证据 的映射)。"""
    cited = sorted({n for claim in parsed.claims for n in claim.citations})
    evidence: list[Evidence] = []
    by_number: dict[int, Evidence] = {}
    for number in cited:
        hit = used_hits[number - 1]
        item = Evidence(
            # 同一块原文在不同问题下应得到同一个 evidence_id，M11 才能跨运行对齐。
            evidence_id=deterministic_id("evd", hit.chunk_id),
            source_type=SupportType.FULLTEXT,
            source_name=SourceName.LOCAL_KB,
            paper_id=hit.paper_id,
            chunk_id=hit.chunk_id,
            quote=hit.text,
            locator=_locator(hit),
            is_local=True,
            retrieval_score=_clamp_score(hit.score),
            retrieval_round=retrieval_round,
            retrieved_at=retrieved_at,
        )
        evidence.append(item)
        by_number[number] = item
    return tuple(evidence), by_number


def _build_claims(
    question: str,
    parsed: ParsedAnswer,
    by_number: dict[int, Evidence],
) -> list[Claim]:
    claims: list[Claim] = []
    for index, item in enumerate(parsed.claims):
        ids = [by_number[n].evidence_id for n in item.citations]
        support = _lowest_support([by_number[n].source_type for n in item.citations])
        claims.append(
            Claim(
                # 确定性 ID：同一问题、同一位置、同一文本必然得到同一 claim_id。
                claim_id=deterministic_id("clm", question, str(index), item.text),
                text=item.text,
                evidence_ids=ids,
                support_type=support,
            )
        )
    return claims


def _build_conflicts(
    parsed: ParsedAnswer, by_number: dict[int, Evidence]
) -> list[ConflictPair]:
    return [
        ConflictPair(
            evidence_ids=[by_number[n].evidence_id for n in item.citations],
            description=item.description,
        )
        for item in parsed.conflicts
    ]


def _lowest_support(types: list[SupportType]) -> SupportType:
    """多证据取最低等级。契约明确要求由代码算，不采信模型自述。"""
    return min(types, key=lambda t: _SUPPORT_RANK[t])


__all__ = ["EMPTY_RECALL_REFUSAL", "AnswerGenerator", "AnswerResult"]
