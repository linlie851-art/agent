"""四模块串联演示（demo.py）中可离线验证的纯逻辑测试。

演示脚本的联网全流程不做 pytest（项目纪律：测试不依赖公网），
这里只测两段纯逻辑：

- ``pick_allowed``：从检索候选中挑出合规可下载者，复用 M3 的 ``decide()``；
- ``pick_one_per_family``：同一工作的多个版本只取一篇去下载，避免重复入库。
"""

from __future__ import annotations

from paper_evidence_qa.dedup import MergeResult, VersionGroup
from paper_evidence_qa.demo import pick_allowed, pick_one_per_family
from paper_evidence_qa.schemas.domain import OAStatus, VersionRelation, VersionType
from paper_evidence_qa.sources.base import SourceCandidate
from tests.factories import make_paper


def make_candidate(*, oa_status=OAStatus.OPEN, license="cc-by", oa_url="https://x/1.pdf"):
    """构造 M2 候选（与 test_download_service 同款最小构造）。"""
    return SourceCandidate(
        paper=make_paper(oa_status=oa_status, oa_url=oa_url),
        license=license,
    )


def test_mixed_candidates_only_allowed_kept():
    """合规筛选：允许的保留、被拒的剔除，且保持原顺序。"""
    ok1 = make_candidate()
    ok2 = make_candidate(oa_url="https://x/2.pdf")
    rejected = make_candidate(oa_status=OAStatus.UNKNOWN, oa_url="https://x/3.pdf")

    picked = pick_allowed([ok1, rejected, ok2])

    assert picked == [ok1, ok2]


def test_empty_candidates_returns_empty():
    """空输入返回空列表，不抛错。"""
    assert pick_allowed([]) == []


def test_limit_truncates_in_order():
    """limit 截断：只取前 limit 个合规候选。"""
    cands = [make_candidate(oa_url=f"https://x/{i}.pdf") for i in range(3)]

    picked = pick_allowed(cands, limit=2)

    assert picked == cands[:2]


# ---------------------------------------------------------------- 版本族去重


def _result(number: int, *, url: str | None = None) -> MergeResult:
    """构造一条"已合并"的记录。带链接的按 open，无链接按 unknown（契约约束）。"""
    paper = make_paper(
        paper_id=f"ppr_{number:016x}",
        title=f"Paper {number}",
        oa_status=OAStatus.OPEN if url else OAStatus.UNKNOWN,
        oa_url=url,
    )
    return MergeResult(
        candidate=SourceCandidate(paper=paper, license="cc-by" if url else None),
        keys=frozenset(),
        absorbed=0,
        decisions=(),
    )


def _family(members: list[MergeResult], *, canonical_index: int = 0) -> VersionGroup:
    """把若干记录包成一个版本族，指定谁是权威版本。"""
    relations = tuple(
        VersionRelation(
            group_id="vgr_0000000000000001",
            paper_id=result.paper.paper_id,
            version_type=VersionType.PREPRINT,
            is_canonical=index == canonical_index,
            relation_evidence="test:author=1.00,title=1.00",
            confidence=0.9,
        )
        for index, result in enumerate(members)
    )
    return VersionGroup(
        group_id="vgr_0000000000000001",
        members=tuple(result.paper for result in members),
        relations=relations,
    )


def test_papers_without_family_are_all_kept():
    """不属于任何版本族的论文照常参与下载，不被去重误伤。"""
    results = [_result(1, url="https://x/1.pdf"), _result(2, url="https://x/2.pdf")]

    assert pick_one_per_family(results, []) == results


def test_family_keeps_only_one_representative():
    """族内两篇都能下：只上一篇，且优先权威版本。"""
    preprint = _result(1, url="https://x/1.pdf")
    journal = _result(2, url="https://x/2.pdf")
    family = _family([preprint, journal], canonical_index=1)

    picked = pick_one_per_family([preprint, journal], [family])

    assert picked == [journal]


def test_family_prefers_downloadable_over_canonical():
    """权威版是封闭的期刊版（无链接），能拿到全文的是预印本 → 下载预印本。

    这是"引哪篇"与"下哪篇"分离的地方：引用该引期刊版，但下载只能下预印本。
    """
    preprint = _result(1, url="https://arxiv.org/pdf/2406.15319")
    journal = _result(2, url=None)
    family = _family([preprint, journal], canonical_index=1)

    picked = pick_one_per_family([preprint, journal], [family])

    assert picked == [preprint]


def test_family_without_any_url_falls_back_to_canonical():
    """全族都下不到时仍选出一篇作代表（下游会因缺链接被合规层拒掉）。

    不能返回空——否则"这一族存在但不可下载"和"没有这一族"就分不清了。
    """
    preprint = _result(1)
    journal = _result(2)
    family = _family([preprint, journal], canonical_index=1)

    picked = pick_one_per_family([preprint, journal], [family])

    assert picked == [journal]


def test_representative_selection_preserves_input_order():
    """多个族 + 单篇混在一起时，输出顺序与输入一致（不按族重排）。"""
    lonely = _result(1, url="https://x/1.pdf")
    first_preprint = _result(2, url="https://x/2.pdf")
    first_journal = _result(3, url="https://x/3.pdf")
    second_preprint = _result(4, url="https://x/4.pdf")
    second_journal = _result(5, url="https://x/5.pdf")
    families = [
        _family([first_preprint, first_journal], canonical_index=1),
        _family([second_preprint, second_journal], canonical_index=1),
    ]

    results = [lonely, first_preprint, first_journal, second_preprint, second_journal]
    picked = pick_one_per_family(results, families)

    assert picked == [lonely, first_journal, second_journal]


def test_empty_input_returns_empty():
    assert pick_one_per_family([], []) == []
