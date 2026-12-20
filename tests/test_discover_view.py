"""候选视图（discover/view.py）的离线测试。

重点不是"字段抄得对不对"，而是**原因优先级**：同一篇论文可能同时满足
"已在库""同族重复""合规拒绝"三个条件，视图只能报一个，报错顺序会误导人。
"""

from __future__ import annotations

from paper_evidence_qa.dedup import MergeResult, VersionGroup
from paper_evidence_qa.discover.view import (
    BlockerCode,
    build_views,
    render_table,
    summarize_blockers,
)
from paper_evidence_qa.schemas.domain import OAStatus, VersionRelation, VersionType
from paper_evidence_qa.sources.base import SourceCandidate
from tests.factories import make_paper


def make_result(
    number: int,
    *,
    license: str | None = "cc-by",
    oa_status: OAStatus = OAStatus.OPEN,
    oa_url: str | None = "https://x/1.pdf",
    **paper_fields,
) -> MergeResult:
    """构造一条"已合并"的候选。无链接时必须非 open，否则违反 M1 契约。"""
    fields = {
        "paper_id": f"ppr_{number:016x}",
        "title": f"Paper {number}",
        "oa_status": oa_status,
        "oa_url": oa_url,
    }
    fields.update(paper_fields)
    paper = make_paper(**fields)
    return MergeResult(
        candidate=SourceCandidate(paper=paper, license=license),
        keys=frozenset(),
        absorbed=0,
        decisions=(),
    )


def test_allowed_candidate_has_no_blocker():
    views = build_views([make_result(1)])
    assert views[0].blocker is None
    assert views[0].can_download is True
    assert views[0].index == 1


def test_missing_pdf_url_is_reported():
    view = build_views([make_result(1, oa_status=OAStatus.UNKNOWN, oa_url=None)])[0]
    assert view.blocker is BlockerCode.MISSING_OA_URL
    assert view.blocker_detail == "缺少开放获取下载链接"


def test_license_not_allowed_is_reported():
    # 用明确非开放的授权；空 license 在 OPEN 下已放行，不再是拒绝场景。
    view = build_views([make_result(1, license="all-rights-reserved")])[0]
    assert view.blocker is BlockerCode.LICENSE_NOT_ALLOWED
    assert "许可证" in (view.blocker_detail or "")


def test_missing_license_on_open_is_downloadable():
    """缺许可证但 OA=open 应放行——这是实测占比最高的误杀来源。"""
    view = build_views([make_result(1, license=None)])[0]
    assert view.blocker is None
    assert view.can_download is True


def test_blocked_host_is_reported():
    view = build_views([make_result(1, oa_url="https://sci-hub.se/x.pdf")])[0]
    assert view.blocker is BlockerCode.BLOCKED_HOST


def test_in_library_wins_over_compliance_rejection():
    """已在库优先于合规：否则已入库的论文会显示"许可证不允许"，人会去改策略。"""
    result = make_result(1, oa_status=OAStatus.UNKNOWN, oa_url=None)
    view = build_views([result], library_ids={result.paper.paper_id})[0]
    assert view.blocker is BlockerCode.ALREADY_IN_LIBRARY
    assert view.in_library is True


def test_family_duplicate_wins_over_compliance_rejection():
    canonical = make_paper(paper_id="ppr_canonical", title="Same Work", oa_url="https://x/a.pdf")
    preprint = make_paper(
        paper_id="ppr_preprint",
        title="Same Work",
        oa_url="https://x/b.pdf",
        oa_status=OAStatus.OPEN,
    )
    family = VersionGroup(
        group_id="vgr_0000000000000001",
        members=(canonical, preprint),
        relations=(
            VersionRelation(
                group_id="vgr_0000000000000001",
                paper_id=canonical.paper_id,
                version_type=VersionType.JOURNAL,
                is_canonical=True,
                relation_evidence="test:author=1.00,title=1.00",
                confidence=0.9,
            ),
            VersionRelation(
                group_id="vgr_0000000000000001",
                paper_id=preprint.paper_id,
                version_type=VersionType.PREPRINT,
                relation_evidence="test:author=1.00,title=1.00",
                confidence=0.9,
            ),
        ),
    )
    results = [
        MergeResult(
            candidate=SourceCandidate(paper=canonical, license="cc-by"),
            keys=frozenset(),
            absorbed=0,
            decisions=(),
        ),
        MergeResult(
            candidate=SourceCandidate(paper=preprint, license=None),
            keys=frozenset(),
            absorbed=0,
            decisions=(),
        ),
    ]

    views = build_views(results, families=[family])

    by_id = {view.paper_id: view for view in views}
    assert by_id["ppr_canonical"].blocker is None  # 代表本身合规，可下
    assert by_id["ppr_preprint"].blocker is BlockerCode.FAMILY_DUPLICATE
    assert by_id["ppr_preprint"].family_size == 2


def test_paper_ids_maps_to_final_id_for_library_check():
    """库中记的是 M4 最终 ID，视图也必须用它判断"已在库"。"""
    result = make_result(1)
    local = result.paper.paper_id
    views = build_views(
        [result], paper_ids={local: "ppr_reused"}, library_ids={"ppr_reused"}
    )
    assert views[0].paper_id == "ppr_reused"
    assert views[0].blocker is BlockerCode.ALREADY_IN_LIBRARY


def test_index_is_one_based_and_follows_input_order():
    views = build_views([make_result(1), make_result(2), make_result(3)])
    assert [view.index for view in views] == [1, 2, 3]


def test_missing_year_and_citations_stay_none():
    """取不到就留 None：用 0 冒充会让"引用 0 次"和"没有这一项"混在一起。"""
    view = build_views([make_result(1, year=None, citation_count=None)])[0]
    assert view.year is None
    assert view.citation_count is None
    assert view.year_label == "年份未知"


def test_summarize_blockers_sorted_by_count_then_vocabulary():
    results = [
        make_result(1, license="all-rights-reserved"),
        make_result(2, license="all-rights-reserved"),
        make_result(3, oa_status=OAStatus.UNKNOWN, oa_url=None),
    ]
    views = build_views(results)
    counts = summarize_blockers(views)
    assert counts[0] == (BlockerCode.LICENSE_NOT_ALLOWED, 2)
    assert counts[1] == (BlockerCode.MISSING_OA_URL, 1)


def test_render_table_shows_reason_label():
    text = render_table(build_views([make_result(1, license="all-rights-reserved")]))
    assert "[跳过]" in text
    assert "许可证不在允许清单" in text
    assert "Paper 1" in text


def test_render_table_empty():
    assert render_table([]) == "（没有候选）"
