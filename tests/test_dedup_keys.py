"""匹配键派生与候选分组测试（M4-1）。

这一层要解决的问题：M2 的 ``canonical_key()`` 只返回**一个**键（DOI 优先，
没有就退到 arXiv ID，再没有退到标题）。于是同样的论文会出现这种局面：

- Crossref 只在记录里给 DOI；
- arXiv 只在记录里给 arXiv ID；
- OpenAlex 两样都可能没有，只剩标题。

三者其实是同一篇，但 ``canonical_key()`` 会派生出三个互不相等的键，去重就漏了。
所以这里改成"一篇论文派生**一组**键"，再用并查集把共享键的候选连起来。

场景划分：键派生（正常） / 键派生（边界） / 分组（合并） / 分组（不合并的安全底线）。
"""

from __future__ import annotations

from datetime import datetime, timezone

from paper_evidence_qa.dedup.keys import group_candidates, identity_keys
from paper_evidence_qa.schemas import PaperRecord, SourceName
from paper_evidence_qa.sources.base import SourceCandidate

NOW = datetime(2026, 9, 1, 8, 0, 0, tzinfo=timezone.utc)
PAPER_ID = "ppr_0000000000000001"


def make_candidate(
    *,
    doi: str | None = None,
    arxiv_id: str | None = None,
    title: str = "A Survey of Retrieval Augmented Generation",
    year: int | None = 2024,
    source: SourceName = SourceName.OPENALEX,
) -> SourceCandidate:
    """构造一条合法的候选文献。只填去重关心的字段，其余走默认值。"""
    paper = PaperRecord(
        paper_id=PAPER_ID,
        title=title,
        authors=["Zhang San"],
        year=year,
        doi=doi,
        arxiv_id=arxiv_id,
        sources=[source],
        first_seen_at=NOW,
        last_refreshed_at=NOW,
    )
    return SourceCandidate(paper=paper)


# ---------------------------------------------------------------- 键派生：正常
def test_identity_keys_collects_doi_arxiv_and_title_keys() -> None:
    """三个强/弱标识齐全时，三种键都要出现，且一次性给全（不是二选一）。"""
    keys = identity_keys(
        make_candidate(
            doi="10.1234/abc",
            arxiv_id="2401.00001",
            title="A Survey of Retrieval Augmented Generation",
            year=2024,
        ).paper
    )

    assert keys == frozenset(
        {
            "doi:10.1234/abc",
            "arxiv:2401.00001",
            "title:a survey of retrieval augmented generation|2024",
        }
    )


def test_identity_keys_normalizes_doi_variants_to_same_key() -> None:
    """同一个 DOI 的不同写法必须收敛到同一个键，否则去重会漏。"""
    noisy = identity_keys(make_candidate(doi="https://dx.doi.org/10.1234/ABC.").paper)
    plain = identity_keys(make_candidate(doi="10.1234/abc").paper)

    assert "doi:10.1234/abc" in noisy
    assert "doi:10.1234/abc" in plain


def test_identity_keys_strips_arxiv_version() -> None:
    """arXiv 版本号不进键：v3 与不带版本号是同一篇论文。"""
    versioned = identity_keys(make_candidate(arxiv_id="arXiv:2401.00001v3").paper)
    plain = identity_keys(make_candidate(arxiv_id="2401.00001").paper)

    assert "arxiv:2401.00001" in versioned
    assert "arxiv:2401.00001" in plain


def test_identity_keys_title_key_ignores_case_punctuation_and_blank() -> None:
    """标题弱键要抗住大小写、首尾标点、多余空白这些常见噪声。"""
    noisy = identity_keys(
        make_candidate(title="  Attention Is All You Need.  ", year=2017).paper
    )
    plain = identity_keys(make_candidate(title="attention is all you need", year=2017).paper)

    assert noisy == plain == frozenset({"title:attention is all you need|2017"})


# ---------------------------------------------------------------- 键派生：边界
def test_identity_keys_omits_title_key_when_year_missing() -> None:
    """年份缺失时**不**生成弱键。

    ``title:x|na`` 会把所有"年份未知的同名文献"并成一个簇，风险远大于收益。
    宁可不参与弱键去重，也不要误合。
    """
    keys = identity_keys(make_candidate(doi="10.1234/abc", year=None).paper)

    assert keys == frozenset({"doi:10.1234/abc"})


def test_identity_keys_returns_empty_set_for_unidentifiable_paper() -> None:
    """既无强键又无年份 → 空集。调用方据此知道"这篇没法参与去重"。"""
    keys = identity_keys(make_candidate(year=None).paper)

    assert keys == frozenset()


def test_identity_keys_returns_frozenset() -> None:
    """返回不可变集合：避免调用方顺手改掉共享的键集合。"""
    assert isinstance(identity_keys(make_candidate(doi="10.1234/abc").paper), frozenset)


# ---------------------------------------------------------------- 分组：应当合并
def test_group_merges_candidates_sharing_doi() -> None:
    """同 DOI 不同写法 → 同一组。"""
    a = make_candidate(doi="https://dx.doi.org/10.1234/ABC", source=SourceName.CROSSREF)
    b = make_candidate(doi="10.1234/abc", source=SourceName.OPENALEX)

    groups = group_candidates([a, b])

    assert groups == [[a, b]]


def test_group_merges_candidates_sharing_arxiv_id() -> None:
    """同 arXiv ID（一条带版本号）→ 同一组。"""
    a = make_candidate(arxiv_id="2401.00001v2", source=SourceName.ARXIV)
    b = make_candidate(arxiv_id="2401.00001", source=SourceName.OPENALEX)

    groups = group_candidates([a, b])

    assert groups == [[a, b]]


def test_group_attaches_weak_only_candidate_to_strong_cluster() -> None:
    """只有标题+年份的候选，应吸附到标题相同的强键簇上。

    这正是 ``canonical_key()`` 漏掉的场景：OpenAlex 那条没有 DOI，
    单键去重会把它当成另一篇论文。
    """
    strong = make_candidate(doi="10.1234/abc", source=SourceName.CROSSREF)
    weak = make_candidate(source=SourceName.OPENALEX)

    groups = group_candidates([strong, weak])

    assert groups == [[strong, weak]]


def test_group_merges_weak_only_candidates_together() -> None:
    """两条都只有标题+年份且完全相同 → 合并（弱键对弱键是允许的）。"""
    a = make_candidate(source=SourceName.OPENALEX)
    b = make_candidate(source=SourceName.SEMANTIC_SCHOLAR)

    groups = group_candidates([a, b])

    assert groups == [[a, b]]


# ---------------------------------------------------------------- 分组：绝不合并
def test_group_keeps_same_title_with_conflicting_doi_apart() -> None:
    """标题相同但 DOI 不同 → **绝不合并**。

    标题可能撞车（同名综述、同名不同领域），DOI 才是唯一性证据。
    这是"宁漏勿错"的底线用例。
    """
    a = make_candidate(doi="10.1234/aaa", source=SourceName.CROSSREF)
    b = make_candidate(doi="10.1234/bbb", source=SourceName.OPENALEX)

    groups = group_candidates([a, b])

    assert groups == [[a], [b]]


def test_group_does_not_merge_ambiguous_weak_candidate() -> None:
    """弱候选同时匹配到两个互不相同的强键簇 → 不并入任何一边。

    并查集的传递性会在这里制造误合：A(DOI-1) --弱键-- B(无强键) --弱键-- C(DOI-2)
    若直接连线，A 与 C 会被并成一簇，尽管它们的 DOI 明确冲突。
    所以弱候选"一对多"时保持独立，宁可漏合并，也不制造假同一性。
    """
    a = make_candidate(doi="10.1234/aaa", source=SourceName.CROSSREF)
    weak = make_candidate(source=SourceName.OPENALEX)
    c = make_candidate(doi="10.1234/bbb", source=SourceName.SEMANTIC_SCHOLAR)

    groups = group_candidates([a, weak, c])

    assert groups == [[a], [weak], [c]]


# ---------------------------------------------------------------- 分组：结构约束
def test_group_preserves_every_candidate_exactly_once() -> None:
    """不丢人、不重复：每条候选在输出里恰好出现一次，且组内保持输入相对顺序。

    注意"全局顺序"必然会被打乱——同一组的候选要排在一起。能保证的是组内有序，
    这样调试时读到的分组结果才和输入对得上。
    """
    candidates = [
        make_candidate(doi="10.1234/aaa", source=SourceName.CROSSREF),
        make_candidate(arxiv_id="2401.00001", source=SourceName.ARXIV),
        make_candidate(doi="10.1234/aaa", source=SourceName.OPENALEX),
        make_candidate(doi="10.1234/bbb", title="Another Paper Entirely", year=2023),
    ]
    position = {id(candidate): index for index, candidate in enumerate(candidates)}

    groups = group_candidates(candidates)

    collected = [id(candidate) for group in groups for candidate in group]
    assert sorted(collected) == sorted(position)
    assert len(groups) == 3
    for group in groups:
        indexes = [position[id(candidate)] for candidate in group]
        assert indexes == sorted(indexes)


def test_group_returns_empty_list_for_no_input() -> None:
    assert group_candidates([]) == []
