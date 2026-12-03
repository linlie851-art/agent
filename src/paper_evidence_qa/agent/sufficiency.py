"""充分性判断（M9 里的 M7 轻量版）。

回答两个问题：**这一轮够不够答**，以及**不够时下一轮拿什么去查**。

## 为什么不新增一次模型调用

M8 每次返回都带 ``answerable`` 与 ``missing``——模型其实一直在说"我给不出，
因为缺 X"。这个信号此前被丢掉了（``ParsedAnswer`` 出 service 层即弃）。
接回来当判断依据，零额外成本。

立项时否掉了"先判后生成"：那要多花一次 1 秒往返，而判断依据与生成依据
完全相同——同一批证据、同一个问题，凭什么两次结论会不一样。

## 为什么不设绝对分数阈值

M6 实测过余弦没有判别力：不相关的段落也有 0.50，真正相关的 0.5572，
top1 到 top5 只差 0.05。拿 0.55 当闸门会同时拦掉正确的、放过错误的。
所以这里只看**答出来了没有、有没有可定位引用**，这两件事是可以确定判定的。
"""

from __future__ import annotations

import re
from collections.abc import Sequence

from paper_evidence_qa.generation.service import AnswerResult
from paper_evidence_qa.schemas.domain import JudgedBy, SufficiencyJudgment

MAX_QUERY_CHARS = 120
"""下一轮查询的长度上限。

缺口描述常常是一整句话。查询过长会稀释句向量，也会把 BM25 拖进部分匹配
噪声——长查询只命中一个常见词也能拿高分，M6 已实测会把无关段落顶到第 1。
"""

_GAP_PREFIX = re.compile(
    r"^(缺少|缺乏|未提及|未涉及|没有涉及|还需|需要)\s*"
)
"""模型爱写"缺少 X"而不是"X"。

带着"缺少"去检索，等于把否定词也编码进查询向量，反而拉远真正相关的那一段。
只剥前缀词，不动句中内容——"缺少对 X 的对比"剥成"对 X 的对比"仍然可查。
"""

_TRAILING = "。！？；，、,.;:!?）)】] "


def judge_round(
    result: AnswerResult,
    *,
    round_index: int,
    can_continue: bool = True,
    max_query_chars: int = MAX_QUERY_CHARS,
) -> SufficiencyJudgment:
    """判断这一轮是否足以作答，不够时给出下一轮查询。

    ``can_continue`` 由编排层按轮次与预算传入——本函数不碰预算，
    它只回答"内容上还有没有可查的东西"。
    """
    if round_index < 1:
        raise ValueError(f"round_index 必须 ≥ 1，收到 {round_index}")
    if max_query_chars < 1:
        raise ValueError(f"max_query_chars 必须 ≥ 1，收到 {max_query_chars}")

    if not result.answer.refused:
        return _sufficient(result, round_index)

    if not result.used_hits:
        return _empty_recall(round_index)

    if result.diagnostics.unreferenced_answer:
        return _unreferenced(result, round_index, can_continue, max_query_chars)

    return _unanswerable(result, round_index, can_continue, max_query_chars)


# ---------------------------------------------------------------------- 分支


def _sufficient(result: AnswerResult, round_index: int) -> SufficiencyJudgment:
    claims = len(result.answer.claims)
    reasons = [f"模型基于 {len(result.used_hits)} 段证据给出 {claims} 条带引用断言"]

    if result.missing:
        # 答出来了但自述还有缺口——仍然判充分（手里已有可交付回答），
        # 缺口只记录。判成不足会让图一直检索到轮次耗尽，然后把一份本来
        # 成立的回答扔掉，那是净损失。
        gap = "；".join(_short(item) for item in result.missing[:3])
        reasons.append(f"模型自述仍有未覆盖之处：{gap}")

    return SufficiencyJudgment(
        is_sufficient=True,
        # 规则版只给两端，不给 0.83 这种精细假值：没有刻度的中间数比
        # "充分/不足"更难解释，也更容易被误当成概率。
        coverage=1.0,
        judged_by=JudgedBy.HYBRID,
        reasons=reasons,
        round_index=round_index,
    )


def _empty_recall(round_index: int) -> SufficiencyJudgment:
    """一条都没召回。换什么查询都一样，因为没有查询改写能力。

    硬猜一个同义词去查只会多烧一次嵌入；诚实地说"库是空的"更有用。
    """
    return SufficiencyJudgment(
        is_sufficient=False,
        coverage=0.0,
        judged_by=JudgedBy.RULE,
        reasons=["本地知识库未召回任何块，本轮没有可用于判断的材料"],
        missing_aspects=["本地知识库中没有与问题相关的内容"],
        next_queries=[],
        can_continue=False,
        round_index=round_index,
    )


def _unreferenced(
    result: AnswerResult, round_index: int, can_continue: bool, max_chars: int
) -> SufficiencyJudgment:
    """模型声称能答，却给不出可定位引用。

    这正是本项目要防的"看起来有依据、实际无依据"。不能因为它是"主动作答"
    就判充分——没有引用的断言，读者无法核查。
    """
    aspects, has_real_gap = _gap_aspects(result, "模型给出的断言没有可定位引用")
    queries = _next_queries(
        result, aspects if has_real_gap else [], can_continue, max_chars
    )
    return SufficiencyJudgment(
        is_sufficient=False,
        coverage=0.0,
        judged_by=JudgedBy.HYBRID,
        reasons=[
            f"模型声称可回答，但 {len(result.used_hits)} 段证据里没有一句被有效引用"
        ],
        missing_aspects=aspects,
        next_queries=queries,
        can_continue=bool(queries),
        round_index=round_index,
    )


def _unanswerable(
    result: AnswerResult, round_index: int, can_continue: bool, max_chars: int
) -> SufficiencyJudgment:
    aspects, has_real_gap = _gap_aspects(result, "现有证据不足以支撑回答")
    queries = _next_queries(
        result, aspects if has_real_gap else [], can_continue, max_chars
    )

    reasons = [f"模型判定现有 {len(result.used_hits)} 段证据不足以回答该问题"]
    if result.missing:
        reasons.append("缺口：" + "；".join(_short(item) for item in result.missing[:3]))

    return SufficiencyJudgment(
        is_sufficient=False,
        coverage=0.0,
        judged_by=JudgedBy.HYBRID,
        reasons=reasons,
        missing_aspects=aspects,
        next_queries=queries,
        can_continue=bool(queries),
        round_index=round_index,
    )


# ---------------------------------------------------------------------- 工具


def _gap_aspects(result: AnswerResult, fallback: str) -> tuple[list[str], bool]:
    """模型自述的缺口，去空去重。

    返回 ``(aspects, has_real_gap)``。第二个值区分"模型真的说了缺什么"
    与"模型什么都没说、这里只是补了个占位"——契约要求判定不足必须给
    ``missing_aspects``（这条约束是对的：光说"不够"、不说"缺什么"，
    用户与下一轮检索都无从下手），但**占位文案绝不能拿去当查询**：
    拿"现有证据不足以支撑回答"去检索，捞回来的是一堆无关段落。
    """
    real: list[str] = []
    for item in result.missing:
        text = (item or "").strip()
        if text and text not in real:
            real.append(text)
    if real:
        return real, True
    return [fallback], False


def _next_queries(
    result: AnswerResult,
    aspects: Sequence[str],
    allowed: bool,
    max_chars: int,
) -> list[str]:
    """下一轮查什么。

    优先用模型自拟的 ``next_queries``——它知道那是给机器查的，会写
    "attention complexity" 而不是"关于注意力复杂度的直接陈述"。
    ``missing`` 只能兜底：它是给人读的说明，直接拿去检索时，中文长句
    在英文语料上同时让词法匹配落空、语义被摊平（实测两轮各只多捞回
    2~3 段无关内容，token 却涨了六百）。

    原问题本身要排除——重跑一次必然同样结果，那一轮纯浪费。
    """
    if not allowed:
        return []

    from_model = _clean_many(result.next_queries, max_chars)
    if from_model:
        question = result.answer.question.strip()
        from_model = [q for q in from_model if q != question]
        if from_model:
            return from_model

    return _clean_many(aspects, max_chars)


def _clean_many(items: Sequence[str], max_chars: int) -> list[str]:
    queries: list[str] = []
    for item in items:
        text = _GAP_PREFIX.sub("", (item or "").strip()).strip().rstrip(_TRAILING)
        if not text:
            continue
        text = text[:max_chars].strip()
        if text and text not in queries:
            queries.append(text)
    return queries


def _short(text: str, limit: int = 40) -> str:
    text = " ".join((text or "").split())
    return text if len(text) <= limit else text[:limit] + "…"


__all__ = ["MAX_QUERY_CHARS", "judge_round"]
