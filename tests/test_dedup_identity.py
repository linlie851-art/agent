"""跨轮次身份对齐测试（M4-4）。

纯函数层解决一个**只有落库才暴露**的问题：同一篇论文在不同轮次检索里拿到的
键不一样。

| 轮次 | 拿到的键 | 若各算各的 ID |
| --- | --- | --- |
| 第一轮 | DOI 命中（OpenAlex 正常） | `ppr_A` |
| 第二轮 | 只有 arXiv ID（Crossref 挂了） | `ppr_B` |

纯函数（M4-2 的 `derive_paper_id`）无法记忆"上次用的是哪个 ID"——它只看本轮输入。
记忆只能放在库里。所以这一层做成两支：

- ``resolve_identities``：给定本轮论文 + 库中已知身份，算出每篇**该用哪个** ``paper_id``；
- ``resolve_version_groups``：版本族同理，族标识也要复用而不是重新派生。

两者都是纯函数（不碰 IO），存储实现在 ``storage/identity_store.py``。
"""

from __future__ import annotations

from paper_evidence_qa.dedup.identity import (
    KnownIdentity,
    resolve_identities,
    resolve_version_groups,
)
from paper_evidence_qa.dedup.versions import VersionGroup
from paper_evidence_qa.schemas import PaperRecord, VersionRelation, VersionType
from tests.factories import make_paper


def local(number: int, *, doi: str | None = None, arxiv_id: str | None = None) -> PaperRecord:
    """本轮检索派生出的论文记录（``paper_id`` 由 M4-2 按本轮最强键算出）。"""
    return make_paper(
        paper_id=f"ppr_{number:016x}",
        doi=doi,
        arxiv_id=arxiv_id,
        title=f"Paper {number}",
        version_group_id=None,
    )


def known(
    number: int,
    *,
    doi: str | None = None,
    arxiv_id: str | None = None,
    version_group_id: str | None = None,
) -> KnownIdentity:
    """库里已有的一条身份记录。"""
    return KnownIdentity(
        paper_id=f"ppr_{number:016x}",
        doi=doi,
        arxiv_id=arxiv_id,
        version_group_id=version_group_id,
    )


def family(group_id: str, members: list[PaperRecord]) -> VersionGroup:
    relations = tuple(
        VersionRelation(
            group_id=group_id,
            paper_id=member.paper_id,
            version_type=VersionType.PREPRINT,
            is_canonical=index == 0,
            relation_evidence="test:author=1.00",
            confidence=0.9,
        )
        for index, member in enumerate(members)
    )
    return VersionGroup(group_id=group_id, members=tuple(members), relations=relations)


# ---------------------------------------------------------------- 论文身份


class TestResolveIdentities:
    def test_empty_library_keeps_local_ids(self) -> None:
        """库里没记录（首次运行）→ 本轮 ID 就是最终 ID。"""
        paper = local(1, doi="10.1234/abc")

        resolutions = resolve_identities([paper], [])

        assert resolutions[paper.paper_id].paper_id == paper.paper_id
        assert resolutions[paper.paper_id].matched_by is None

    def test_matches_by_doi(self) -> None:
        """DOI 命中 → 复用库中 ID，即使本轮算出来的 ID 不同。

        这正是要解决的问题：两轮拿到不同强键，ID 会漂移。
        """
        paper = local(1, doi="10.1234/abc")
        stored = known(99, doi="10.1234/abc")

        resolutions = resolve_identities([paper], [stored])

        resolution = resolutions[paper.paper_id]
        assert resolution.paper_id == stored.paper_id
        assert resolution.matched_by == "doi"
        assert resolution.local_paper_id == paper.paper_id

    def test_matches_by_arxiv_id(self) -> None:
        """本轮只剩 arXiv ID，库里那条是当初按 DOI 建的 → 按 arXiv ID 也能找回来。"""
        paper = local(1, arxiv_id="2406.15319")
        stored = known(99, doi="10.18653/v1/2024.emnlp-main.1", arxiv_id="2406.15319")

        resolutions = resolve_identities([paper], [stored])

        assert resolutions[paper.paper_id].paper_id == stored.paper_id
        assert resolutions[paper.paper_id].matched_by == "arxiv_id"

    def test_falls_back_to_arxiv_when_doi_absent_from_library(self) -> None:
        """本轮有 DOI 但库里那篇只有 arXiv ID → 不能因为 DOI 没命中就放弃匹配。"""
        paper = local(1, doi="10.18653/v1/2024.emnlp-main.1", arxiv_id="2406.15319")
        stored = known(99, arxiv_id="2406.15319")

        resolutions = resolve_identities([paper], [stored])

        assert resolutions[paper.paper_id].paper_id == stored.paper_id
        assert resolutions[paper.paper_id].matched_by == "arxiv_id"

    def test_doi_and_arxiv_pointing_to_same_record_is_not_conflict(self) -> None:
        """两个键都命中同一条 → 正常匹配，不是冲突。"""
        paper = local(1, doi="10.1234/abc", arxiv_id="2406.15319")
        stored = known(99, doi="10.1234/abc", arxiv_id="2406.15319")

        resolutions = resolve_identities([paper], [stored])

        assert resolutions[paper.paper_id].conflicts == ()

    def test_doi_wins_when_two_records_conflict(self) -> None:
        """DOI 与 arXiv ID 分别命中**不同**两条库记录 → 取 DOI 那条并报告冲突。

        这种情形说明库里已经存在两条本应合并的记录（历史上两轮拿到不同键造成）。
        函数不能静默选一个：``conflicts`` 要暴露出来，让落库层有机会合并。
        DOI 优先是因为它由出版方唯一分配，比 arXiv ID 更权威。
        """
        paper = local(1, doi="10.1234/abc", arxiv_id="2406.15319")
        by_doi = known(10, doi="10.1234/abc")
        by_arxiv = known(20, arxiv_id="2406.15319")

        resolutions = resolve_identities([paper], [by_doi, by_arxiv])

        resolution = resolutions[paper.paper_id]
        assert resolution.paper_id == by_doi.paper_id
        assert resolution.matched_by == "doi"
        assert resolution.conflicts == (by_arxiv.paper_id,)

    def test_paper_without_identifiers_keeps_local_id(self) -> None:
        """既无 DOI 也无 arXiv ID 的论文无从匹配，保持本轮 ID（可能后续产生重复）。"""
        paper = local(1)
        stored = known(99, doi="10.1234/abc")

        resolutions = resolve_identities([paper], [stored])

        assert resolutions[paper.paper_id].paper_id == paper.paper_id
        assert resolutions[paper.paper_id].matched_by is None

    def test_doi_normalized_before_matching(self) -> None:
        """``https://doi.org/10.1234/ABC`` 与库里的 ``10.1234/abc`` 必须视为同一个。"""
        paper = local(1, doi="https://doi.org/10.1234/ABC")
        stored = known(99, doi="10.1234/abc")

        resolutions = resolve_identities([paper], [stored])

        assert resolutions[paper.paper_id].paper_id == stored.paper_id

    def test_arxiv_version_suffix_ignored_before_matching(self) -> None:
        """``2406.15319v2`` 与 ``2406.15319`` 是同一篇（版本号不参与身份）。"""
        paper = local(1, arxiv_id="2406.15319v2")
        stored = known(99, arxiv_id="2406.15319")

        resolutions = resolve_identities([paper], [stored])

        assert resolutions[paper.paper_id].paper_id == stored.paper_id

    def test_two_local_papers_matching_one_record_both_map_to_it(self) -> None:
        """本轮两条候选命中同一条库记录 → 都归到它。

        本轮出现两条本应已合并的候选是上游 bug（M4-1 该合并没合并），
        但函数必须给出确定结果，不能抛错中断整轮。
        """
        first = local(1, doi="10.1234/abc")
        second = local(2, doi="10.1234/abc")
        stored = known(99, doi="10.1234/abc")

        resolutions = resolve_identities([first, second], [stored])

        assert resolutions[first.paper_id].paper_id == stored.paper_id
        assert resolutions[second.paper_id].paper_id == stored.paper_id

    def test_empty_input_returns_empty_mapping(self) -> None:
        assert resolve_identities([], [known(99, doi="10.1234/abc")]) == {}


# ---------------------------------------------------------------- 版本族身份


class TestResolveVersionGroups:
    def test_new_group_keeps_local_id(self) -> None:
        """库里没有族记录 → 用本轮派生的族 ID。"""
        members = [local(1), local(2)]
        group = family("vgr_00000000000000aa", members)

        resolved = resolve_version_groups([group], [], {})

        assert resolved["vgr_00000000000000aa"] == "vgr_00000000000000aa"

    def test_reuses_existing_group_id(self) -> None:
        """族内任一成员在库里已有 ``version_group_id`` → 整族沿用，不新建。

        否则每次重跑都会为一个族生成新 ID，库里堆出一堆指向同一批论文的族。
        """
        members = [local(1), local(2)]
        group = family("vgr_00000000000000aa", members)
        stored = known(99, doi="10.1234/abc", version_group_id="vgr_00000000000000bb")

        resolved = resolve_version_groups(
            [group],
            [stored],
            {members[0].paper_id: stored.paper_id},
        )

        assert resolved["vgr_00000000000000aa"] == "vgr_00000000000000bb"

    def test_picks_deterministic_id_when_members_carry_different_groups(self) -> None:
        """族内成员在库里分属两个不同的族（历史分裂）→ 取字典序最小的那个。

        不能随机挑，否则同一份数据跑两次得到不同的族 ID，比较实验无法复现。
        """
        members = [local(1), local(2)]
        group = family("vgr_00000000000000aa", members)
        first = known(11, version_group_id="vgr_00000000000000cc")
        second = known(22, version_group_id="vgr_00000000000000bb")
        paper_id_map = {
            members[0].paper_id: first.paper_id,
            members[1].paper_id: second.paper_id,
        }

        resolved = resolve_version_groups([group], [first, second], paper_id_map)

        assert resolved["vgr_00000000000000aa"] == "vgr_00000000000000bb"

    def test_member_without_stored_group_does_not_block_reuse(self) -> None:
        """族内一个成员库里有族、另一个没有 → 仍然复用已有的那个。"""
        members = [local(1), local(2)]
        group = family("vgr_00000000000000aa", members)
        with_group = known(11, version_group_id="vgr_00000000000000bb")
        without_group = known(22)
        paper_id_map = {
            members[0].paper_id: with_group.paper_id,
            members[1].paper_id: without_group.paper_id,
        }

        resolved = resolve_version_groups([group], [with_group, without_group], paper_id_map)

        assert resolved["vgr_00000000000000aa"] == "vgr_00000000000000bb"

    def test_empty_input_returns_empty_mapping(self) -> None:
        assert resolve_version_groups([], [], {}) == {}
