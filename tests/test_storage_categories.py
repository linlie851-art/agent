"""类别存储测试（2026-12-19）。

覆盖：类别与归属读写、别名归一化匹配、关键词解析的三种结果、新建类别的四条硬规则
（至少 1 篇、同名同义查重、别名冲突、论文必须存在）以及 LIKE 通配符转义。
全部使用临时库，不碰真实数据目录。
"""

from __future__ import annotations

import sqlite3
from pathlib import Path
from types import SimpleNamespace

import pytest

from factories import KB_VERSION, make_chunk, make_kb_version
from paper_evidence_qa.storage.category_store import CategoryStore
from paper_evidence_qa.storage.identity_store import IdentityStore
from paper_evidence_qa.storage.kb_store import KBStore

PAPER_A = "ppr_aaaaaaaaaaaaaaa1"
PAPER_B = "ppr_bbbbbbbbbbbbbbb2"
PAPER_C = "ppr_ccccccccccccccc3"


def _seed_db(tmp_path: Path) -> Path:
    db = tmp_path / "kb.sqlite3"
    kb = KBStore(db)
    chunks = [
        make_chunk(
            chunk_id="chk_a01", paper_id=PAPER_A, kb_version=KB_VERSION, chunk_index=0,
            text="具身认知神经网络研究", char_start=0, char_end=10,
            source_file_sha256="a" * 64, locator={"page_from": 1, "page_to": 1},
        ),
        make_chunk(
            chunk_id="chk_b01", paper_id=PAPER_B, kb_version=KB_VERSION, chunk_index=0,
            text="智能驾驶大模型综述", char_start=0, char_end=9,
            source_file_sha256="b" * 64, locator={"page_from": 1, "page_to": 1},
        ),
        make_chunk(
            chunk_id="chk_c01", paper_id=PAPER_C, kb_version=KB_VERSION, chunk_index=0,
            text="Evaluating document segmentation strategies", char_start=0, char_end=30,
            source_file_sha256="c" * 64, locator={"page_from": 1, "page_to": 1},
        ),
    ]
    papers = [
        SimpleNamespace(
            paper_id=pid, source_file_sha256=sha, page_count=1, chunk_count=1,
            source_path=f"{pid}.pdf",
        )
        for pid, sha in ((PAPER_A, "a" * 64), (PAPER_B, "b" * 64), (PAPER_C, "c" * 64))
    ]
    kb.save_ingest(
        SimpleNamespace(
            kb_version=make_kb_version(
                kb_version=KB_VERSION, paper_count=3, chunk_count=len(chunks)
            ),
            papers=papers,
            chunks=chunks,
        )
    )
    kb.close()

    IdentityStore(db).close()
    conn = sqlite3.connect(db)
    conn.executemany(
        "INSERT INTO paper_identities (paper_id, title, year, updated_at) VALUES (?,?,?,?)",
        [
            (PAPER_A, "具身认知神经网络", 2021, "2026-12-19"),
            (PAPER_B, "智能驾驶大模型", 2025, "2026-12-19"),
            (PAPER_C, "Chunking Strategies", 2024, "2026-12-19"),
        ],
    )
    conn.commit()
    conn.close()
    return db


@pytest.fixture
def store(tmp_path: Path):
    db = _seed_db(tmp_path)
    item = CategoryStore(db)
    try:
        yield item
    finally:
        item.close()


class TestCategoryAdmin:
    def test_empty_list_by_default_since_categories_need_papers(self, store) -> None:
        store.register_seed("RAG 与长上下文", ["RAG"], position=1)
        assert store.list_categories() == []
        assert [c.label for c in store.list_categories(include_empty=True)] == ["RAG 与长上下文"]

    def test_assign_and_counts(self, store) -> None:
        store.register_seed("类别A", position=1)
        store.register_seed("类别B", position=2)

        assert store.assign_papers([PAPER_A, PAPER_B], "类别A") == 2
        assert store.assign_papers([PAPER_B], "类别B") == 1

        counts = {c.label: c.paper_count for c in store.list_categories()}
        assert counts == {"类别A": 1, "类别B": 1}
        assert store.paper_ids_in("类别A") == [PAPER_A]
        assert store.paper_ids_in("类别B") == [PAPER_B]

    def test_order_follows_position(self, store) -> None:
        store.register_seed("第二", position=2)
        store.register_seed("第一", position=1)
        store.assign_papers([PAPER_A], "第二")
        store.assign_papers([PAPER_B], "第一")
        assert [c.label for c in store.list_categories()] == ["第一", "第二"]

    def test_assign_to_unknown_category_or_unknown_paper_rejected(self, store) -> None:
        with pytest.raises(ValueError):
            store.assign_papers([PAPER_A], "不存在")
        store.register_seed("类别A")
        with pytest.raises(ValueError, match="不在知识库里"):
            store.assign_papers(["ppr_nope"], "类别A")


class TestResolve:
    def test_alias_match_ignores_case_space_and_symbols(self, store) -> None:
        store.register_seed("AI 安全", ["AI安全", "ai_security"], position=1)
        store.assign_papers([PAPER_A], "AI 安全")

        for text in ("ai安全", "AI 安全", "ai_security", "AI-Security"):
            result = store.resolve(text)
            assert result.kind == "category"
            assert result.category == "AI 安全"
            assert result.category_paper_count == 1

    def test_keyword_matches_chinese_chunk_text(self, store) -> None:
        result = store.resolve("具身")
        assert result.kind == "keyword"
        assert result.matched_count == 1
        assert result.matched[0].paper_id == PAPER_A
        assert result.matched[0].title == "具身认知神经网络"
        assert result.matched[0].matched_chunks == 1

    def test_keyword_matches_title_and_is_case_insensitive(self, store) -> None:
        result = store.resolve("CHUNKING")
        assert result.kind == "keyword"
        assert [item.paper_id for item in result.matched] == [PAPER_C]
        assert result.matched[0].matched_chunks == 0  # 只在标题里出现

    def test_keyword_prefers_more_matched_chunks(self, store) -> None:
        store._conn.execute(
            "INSERT INTO chunks (kb_version, chunk_index, chunk_id, paper_id, text, "
            "char_start, char_end, source_file_sha256) VALUES (?,?,?,?,?,?,?,?)",
            (KB_VERSION, 1, "chk_a2", PAPER_A, "具身 具身 具身", 0, 4, "a" * 64),
        )
        store._conn.commit()

        result = store.resolve("具身")
        assert result.matched[0].paper_id == PAPER_A
        assert result.matched[0].matched_chunks == 2

    def test_no_match_returns_none_instead_of_everything(self, store) -> None:
        assert store.resolve("量子通信").kind == "none"

    def test_like_wildcards_are_escaped(self, store) -> None:
        assert store.resolve("%").kind == "none"
        assert store.resolve("_").kind == "none"

    def test_blank_rejected(self, store) -> None:
        with pytest.raises(ValueError):
            store.resolve("   ")

    def test_exact_category_wins_over_keyword(self, store) -> None:
        # “神经网络”既是别名，也会命中正文；必须先判类别
        store.register_seed("深度学习基础", ["神经网络"], position=1)
        store.assign_papers([PAPER_A], "深度学习基础")
        result = store.resolve("神经网络")
        assert result.kind == "category"
        assert result.category == "深度学习基础"


class TestCreateCategory:
    def _seed(self, store: CategoryStore) -> None:
        store.register_seed("深度学习基础", ["深度学习"], position=1)
        store.assign_papers([PAPER_A, PAPER_B, PAPER_C], "深度学习基础")

    def test_create_moves_papers_and_becomes_resolvable(self, store) -> None:
        self._seed(store)

        created = store.create_category("具身智能", [PAPER_A])

        assert created.label == "具身智能"
        assert created.source == "user"
        assert created.paper_count == 1
        counts = {c.label: c.paper_count for c in store.list_categories()}
        assert counts == {"深度学习基础": 2, "具身智能": 1}
        assert store.resolve("具身智能").kind == "category"
        assert store.resolve_category("具身智能").label == "具身智能"

    @pytest.mark.parametrize("label", ["", "   ", "x" * 21])
    def test_invalid_label_rejected(self, store, label: str) -> None:
        self._seed(store)
        with pytest.raises(ValueError):
            store.create_category(label, [PAPER_A])

    def test_empty_paper_set_rejected(self, store) -> None:
        self._seed(store)
        with pytest.raises(ValueError, match="至少要归入 1 篇"):
            store.create_category("具身智能", [])

    def test_unknown_paper_rejected(self, store) -> None:
        self._seed(store)
        with pytest.raises(ValueError, match="不在知识库里"):
            store.create_category("具身智能", ["ppr_nope"])

    @pytest.mark.parametrize("label", ["深度学习基础", "深度学习", "深度学习基础 "])
    def test_duplicate_name_or_alias_rejected(self, store, label: str) -> None:
        self._seed(store)
        with pytest.raises(ValueError, match="同名或同义"):
            store.create_category(label, [PAPER_A])

    def test_alias_collision_rejected(self, store) -> None:
        self._seed(store)
        with pytest.raises(ValueError, match="别名"):
            store.create_category("具身智能", [PAPER_A], aliases=["深度学习"])

    def test_aliases_normalized_and_deduplicated(self, store) -> None:
        self._seed(store)
        created = store.create_category(
            "具身智能", [PAPER_A], aliases=[" 具身 ", "具身", "embodied"]
        )
        assert created.aliases == ("具身", "embodied")
        assert store.resolve(" embodied ").category == "具身智能"
