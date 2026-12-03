"""身份索引表测试（M4-4 存储层）。

``identity_store`` 只做一件事：把「论文 ↔ 强键 ↔ 版本族」这张对照表持久化，
让跨轮次的身份复用成为可能。它**不改 M5 的 ``papers`` 表**——入库信息与身份
索引关注点不同，硬塞进一张表会让 M5 的 schema 背上去重的历史包袱。

最后两个用例是这一层存在的理由：模拟两轮检索，第二轮只拿到 arXiv ID，
验证它仍然认得出第一轮按 DOI 建的那条记录。
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

from paper_evidence_qa.dedup.identity import (
    KnownIdentity,
    resolve_identities,
    resolve_version_groups,
)
from paper_evidence_qa.dedup.versions import VersionGroup
from paper_evidence_qa.schemas import PaperRecord, VersionRelation, VersionType
from paper_evidence_qa.sources.normalize import derive_paper_id
from paper_evidence_qa.storage.identity_store import IdentityStore
from paper_evidence_qa.storage.kb_store import KBStore
from tests.factories import make_paper


def paper(
    number: int,
    *,
    doi: str | None = None,
    arxiv_id: str | None = None,
    title: str = "Retrieval Augmented Generation for Long Documents",
) -> PaperRecord:
    return make_paper(
        paper_id=f"ppr_{number:016x}",
        doi=doi,
        arxiv_id=arxiv_id,
        title=title,
        version_group_id=None,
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


# ---------------------------------------------------------------- 往返读写


class TestSaveAndLoad:
    def test_round_trip_preserves_fields(self, tmp_path: Path) -> None:
        store = IdentityStore(tmp_path / "kb.sqlite3")
        try:
            record = paper(1, doi="10.1234/abc", arxiv_id="2406.15319")
            store.save_identities([record], group_ids={record.paper_id: "vgr_00000000000000aa"})

            known = store.load_known()

            assert known == [
                KnownIdentity(
                    paper_id=record.paper_id,
                    doi="10.1234/abc",
                    arxiv_id="2406.15319",
                    version_group_id="vgr_00000000000000aa",
                )
            ]
        finally:
            store.close()

    def test_repeated_save_is_idempotent(self, tmp_path: Path) -> None:
        """同一篇重复保存不产生重复行（每轮检索都会重存一次）。"""
        store = IdentityStore(tmp_path / "kb.sqlite3")
        try:
            record = paper(1, doi="10.1234/abc")
            store.save_identities([record])
            store.save_identities([record])

            assert len(store.load_known()) == 1
        finally:
            store.close()

    def test_group_id_can_be_filled_in_later(self, tmp_path: Path) -> None:
        """第一次入库时还没建族（``group_id`` 为空），后续补上要能覆盖。"""
        store = IdentityStore(tmp_path / "kb.sqlite3")
        try:
            record = paper(1, doi="10.1234/abc")
            store.save_identities([record])
            store.save_identities([record], group_ids={record.paper_id: "vgr_00000000000000aa"})

            known = store.load_known()
            assert known[0].version_group_id == "vgr_00000000000000aa"
        finally:
            store.close()

    def test_paper_id_map_remaps_before_writing(self, tmp_path: Path) -> None:
        """传入本轮→最终 ID 的映射时，写库用的是最终 ID，不是本轮 ID。"""
        store = IdentityStore(tmp_path / "kb.sqlite3")
        try:
            local_record = paper(1, doi="10.1234/abc")
            final_id = "ppr_0000000000000063"
            store.save_identities([local_record], paper_id_map={local_record.paper_id: final_id})

            assert [item.paper_id for item in store.load_known()] == [final_id]
        finally:
            store.close()


# ---------------------------------------------------------------- 反查


class TestFindPaperId:
    def test_find_by_doi(self, tmp_path: Path) -> None:
        store = IdentityStore(tmp_path / "kb.sqlite3")
        try:
            record = paper(1, doi="10.1234/abc")
            store.save_identities([record])

            assert store.find_paper_id(doi="10.1234/abc") == record.paper_id
        finally:
            store.close()

    def test_find_by_arxiv_id(self, tmp_path: Path) -> None:
        store = IdentityStore(tmp_path / "kb.sqlite3")
        try:
            record = paper(1, arxiv_id="2406.15319")
            store.save_identities([record])

            assert store.find_paper_id(arxiv_id="2406.15319") == record.paper_id
        finally:
            store.close()

    def test_doi_normalized_on_both_sides(self, tmp_path: Path) -> None:
        """存的时候带解析前缀与大写，查的时候用规范写法也要命中。"""
        store = IdentityStore(tmp_path / "kb.sqlite3")
        try:
            record = paper(1, doi="https://doi.org/10.1234/ABC")
            store.save_identities([record])

            assert store.find_paper_id(doi="10.1234/abc") == record.paper_id
        finally:
            store.close()

    def test_returns_none_when_absent(self, tmp_path: Path) -> None:
        store = IdentityStore(tmp_path / "kb.sqlite3")
        try:
            assert store.find_paper_id(doi="10.9999/none") is None
            assert store.find_paper_id() is None
        finally:
            store.close()

    def test_doi_takes_precedence_over_arxiv_when_both_given(self, tmp_path: Path) -> None:
        """两个键分别命中不同记录时按 DOI 返回——与纯函数层的优先级保持一致。"""
        store = IdentityStore(tmp_path / "kb.sqlite3")
        try:
            by_doi = paper(1, doi="10.1234/abc")
            by_arxiv = paper(2, arxiv_id="2406.15319")
            store.save_identities([by_doi, by_arxiv])

            found = store.find_paper_id(doi="10.1234/abc", arxiv_id="2406.15319")

            assert found == by_doi.paper_id
        finally:
            store.close()


# ---------------------------------------------------------------- 版本族表


class TestVersionGroups:
    def test_save_and_list(self, tmp_path: Path) -> None:
        store = IdentityStore(tmp_path / "kb.sqlite3")
        try:
            members = [paper(1, doi="10.1234/a"), paper(2, doi="10.1234/b")]
            group = family("vgr_00000000000000aa", members)
            store.save_version_groups([group])

            rows = store.list_version_groups()

            assert len(rows) == 1
            assert rows[0]["group_id"] == "vgr_00000000000000aa"
            assert rows[0]["canonical_paper_id"] == members[0].paper_id
            assert rows[0]["member_count"] == 2
        finally:
            store.close()

    def test_resolved_id_is_used_when_saving(self, tmp_path: Path) -> None:
        """族标识被复用时，写库用的是复用后的 ID，不是本轮新派生的。"""
        store = IdentityStore(tmp_path / "kb.sqlite3")
        try:
            members = [paper(1, doi="10.1234/a"), paper(2, doi="10.1234/b")]
            group = family("vgr_00000000000000aa", members)
            store.save_version_groups(
                [group], resolved_ids={"vgr_00000000000000aa": "vgr_00000000000000bb"}
            )

            assert [row["group_id"] for row in store.list_version_groups()] == [
                "vgr_00000000000000bb"
            ]
        finally:
            store.close()

    def test_repeated_save_is_idempotent(self, tmp_path: Path) -> None:
        store = IdentityStore(tmp_path / "kb.sqlite3")
        try:
            group = family("vgr_00000000000000aa", [paper(1), paper(2)])
            store.save_version_groups([group])
            store.save_version_groups([group])

            assert len(store.list_version_groups()) == 1
        finally:
            store.close()


# ---------------------------------------------------------------- 与 M5 共存


def test_shares_sqlite_file_with_kb_store(tmp_path: Path) -> None:
    """身份索引和知识库共用一个 sqlite 文件，各自建表互不干扰。"""
    db = tmp_path / "kb.sqlite3"
    kb = KBStore(db)
    identity = IdentityStore(db)
    try:
        record = paper(1, doi="10.1234/abc")
        identity.save_identities([record])

        with sqlite3.connect(db) as conn:
            tables = {
                row[0]
                for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")
            }
        assert {"kb_versions", "papers", "chunks", "paper_identities", "version_groups"} <= tables
        assert identity.find_paper_id(doi="10.1234/abc") == record.paper_id
    finally:
        identity.close()
        kb.close()


# ---------------------------------------------------------------- 两轮场景


def test_second_round_with_only_arxiv_id_finds_first_round_record(tmp_path: Path) -> None:
    """**这一层存在的全部理由。**

    第一轮：OpenAlex 正常，DOI 与 arXiv ID 都拿到，`derive_paper_id` 走 DOI 派生 `ppr_A`。
    第二轮：Crossref 挂了，只剩 arXiv ID，走 arXiv 派生 `ppr_B`。

    两个 ID 由真实函数算出、确实不同（这就是漂移本身）。若不查库，同一篇论文在
    知识库里变成两条，chunk 凭空多一份。
    """
    title = "Retrieval Augmented Generation for Long Documents"
    round_one_id = derive_paper_id(
        doi="10.18653/v1/2024.emnlp-main.1", arxiv_id=None, title=title, year=2024
    )
    round_two_id = derive_paper_id(doi=None, arxiv_id="2406.15319", title=title, year=2024)
    assert round_one_id != round_two_id, "前提：两轮派生出的 ID 必须不同，否则测不到漂移"

    store = IdentityStore(tmp_path / "kb.sqlite3")
    try:
        # 第一轮：两个键都有（OpenAlex 通常都给），按 DOI 派生
        round_one = make_paper(
            paper_id=round_one_id,
            title=title,
            doi="10.18653/v1/2024.emnlp-main.1",
            arxiv_id="2406.15319",
            version_group_id=None,
        )
        resolutions_one = resolve_identities([round_one], store.load_known())
        assert resolutions_one[round_one_id].paper_id == round_one_id
        store.save_identities(
            [round_one],
            paper_id_map={key: value.paper_id for key, value in resolutions_one.items()},
        )

        # 第二轮：只剩 arXiv ID，派生出的 ID 不同
        round_two = make_paper(
            paper_id=round_two_id,
            title=title,
            doi=None,
            arxiv_id="2406.15319v2",  # 连版本号后缀都不同，仍须认出同一篇
            version_group_id=None,
        )

        resolutions_two = resolve_identities([round_two], store.load_known())

        assert resolutions_two[round_two_id].paper_id == round_one_id
        assert resolutions_two[round_two_id].matched_by == "arxiv_id"
    finally:
        store.close()


def test_version_group_id_survives_rounds(tmp_path: Path) -> None:
    """族标识也要跨轮次复用：第二轮只看到族里的另一篇，仍认出同一个族。"""
    store = IdentityStore(tmp_path / "kb.sqlite3")
    try:
        # 第一轮：两篇成族，族标识 vgr_aa
        round_one = [paper(1, doi="10.1234/a"), paper(2, doi="10.1234/b")]
        group_one = family("vgr_00000000000000aa", round_one)
        store.save_identities(
            round_one, group_ids={member.paper_id: group_one.group_id for member in round_one}
        )
        store.save_version_groups([group_one])

        # 第二轮：只召回其中一篇，本轮新派生的族里只有它自己（不建族），
        # 但按库中身份它能找回原族标识
        round_two = paper(1, doi="10.1234/a")
        resolutions = resolve_identities([round_two], store.load_known())
        paper_id_map = {k: v.paper_id for k, v in resolutions.items()}
        assert paper_id_map[round_two.paper_id] == round_two.paper_id

        known = store.load_known()
        resolved = resolve_version_groups(
            [family("vgr_00000000000000ff", [round_two])], known, paper_id_map
        )

        assert resolved["vgr_00000000000000ff"] == "vgr_00000000000000aa"
    finally:
        store.close()


# ---- 文件映射：一份 PDF 属于哪篇论文 ----


def test_file_link_roundtrip(tmp_path: Path):
    """下载完就要记下"这个文件是哪篇"，否则入库时只能按哈希另算一套 ID。"""
    store = IdentityStore(tmp_path / "kb.sqlite3")
    try:
        store.save_file("ppr_0000000000000001", sha256="a" * 64, local_path="data/files/a.pdf")

        links = store.load_files()
    finally:
        store.close()

    assert links["a" * 64] == "ppr_0000000000000001"


def test_file_link_is_idempotent(tmp_path: Path):
    """同一篇重下（内容寻址同名）只该有一行，不该越攒越多。"""
    store = IdentityStore(tmp_path / "kb.sqlite3")
    try:
        store.save_file("ppr_0000000000000001", sha256="a" * 64, local_path="data/files/a.pdf")
        store.save_file("ppr_0000000000000001", sha256="a" * 64, local_path="data/files/a.pdf")

        rows = store._conn.execute("SELECT COUNT(*) FROM paper_files").fetchone()[0]
    finally:
        store.close()

    assert rows == 1


def test_file_link_survives_existing_database(tmp_path: Path):
    """存量库打开后要能自动长出这张表，不能要求用户重建库。"""
    db = tmp_path / "kb.sqlite3"
    IdentityStore(db).close()  # 先建库，模拟"表还没加之前"的库
    conn = sqlite3.connect(db)
    conn.execute("DROP TABLE IF EXISTS paper_files")
    conn.commit()
    conn.close()

    store = IdentityStore(db)
    try:
        store.save_file("ppr_0000000000000001", sha256="b" * 64, local_path="x.pdf")
        assert store.load_files()["b" * 64] == "ppr_0000000000000001"
    finally:
        store.close()
