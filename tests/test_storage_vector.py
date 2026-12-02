"""M6-1 向量表存储测试。

核心承诺三条，每条都有对应用例：
- 按 ``(kb_version, model_name)`` 隔离，换分块参数/换模型互不覆盖；
- 重复写同一 chunk 是"更新"不是"新增"（幂等）；
- 读回顺序确定，否则同一 query 两次跑出不同排名，实验结论不可信。
"""

from __future__ import annotations

import numpy as np
import pytest

from paper_evidence_qa.storage.vector_store import VectorStore

MODEL = "bge-m3"
V4 = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]], dtype=np.float32)


def _store(tmp_path) -> VectorStore:  # noqa: ANN001
    return VectorStore(tmp_path / "kb.db")


def test_save_then_count(tmp_path):
    store = _store(tmp_path)
    written = store.save_vectors("kb_1", ["chk_a", "chk_b"], V4, model_name=MODEL)
    assert written == 2
    assert store.count("kb_1", model_name=MODEL) == 2


def test_roundtrip_values_preserved(tmp_path):
    store = _store(tmp_path)
    store.save_vectors("kb_1", ["chk_a", "chk_b"], V4, model_name=MODEL)
    ids, matrix = store.load_matrix("kb_1", model_name=MODEL)
    assert ids == ["chk_a", "chk_b"]
    assert matrix.dtype == np.float32
    assert np.allclose(matrix, V4)


def test_resave_same_chunk_updates_instead_of_duplicating(tmp_path):
    store = _store(tmp_path)
    store.save_vectors("kb_1", ["chk_a"], np.array([[1.0, 0.0, 0.0, 0.0]], np.float32), model_name=MODEL)
    store.save_vectors("kb_1", ["chk_a"], np.array([[0.0, 0.0, 1.0, 0.0]], np.float32), model_name=MODEL)
    assert store.count("kb_1", model_name=MODEL) == 1
    _, matrix = store.load_matrix("kb_1", model_name=MODEL)
    assert np.allclose(matrix[0], [0.0, 0.0, 1.0, 0.0])


def test_versions_are_isolated(tmp_path):
    store = _store(tmp_path)
    store.save_vectors("kb_600", ["chk_a"], V4[:1], model_name=MODEL)
    store.save_vectors("kb_1200", ["chk_a"], V4[1:], model_name=MODEL)
    assert store.count("kb_600", model_name=MODEL) == 1
    _, m600 = store.load_matrix("kb_600", model_name=MODEL)
    _, m1200 = store.load_matrix("kb_1200", model_name=MODEL)
    assert np.allclose(m600[0], V4[0])
    assert np.allclose(m1200[0], V4[1])


def test_models_are_isolated(tmp_path):
    store = _store(tmp_path)
    store.save_vectors("kb_1", ["chk_a"], V4[:1], model_name="bge-m3")
    store.save_vectors("kb_1", ["chk_a"], V4[1:], model_name="other-model")
    assert store.count("kb_1", model_name="bge-m3") == 1
    assert store.count("kb_1", model_name="other-model") == 1
    assert store.count("kb_1") == 2


def test_mixed_dimensions_across_models_allowed(tmp_path):
    # 换模型意味着换维度，两个模型共存不该报错（横向对比实验需要）
    store = _store(tmp_path)
    store.save_vectors("kb_1", ["chk_a"], V4[:1], model_name="bge-m3")
    store.save_vectors("kb_1", ["chk_a"], np.ones((1, 8), np.float32), model_name="8d-model")
    _, matrix = store.load_matrix("kb_1", model_name="8d-model")
    assert matrix.shape == (1, 8)


def test_same_model_dimension_mismatch_rejected(tmp_path):
    store = _store(tmp_path)
    store.save_vectors("kb_1", ["chk_a"], V4[:1], model_name=MODEL)
    with pytest.raises(ValueError):
        store.save_vectors("kb_1", ["chk_b"], np.ones((1, 8), np.float32), model_name=MODEL)


def test_length_mismatch_rejected(tmp_path):
    store = _store(tmp_path)
    with pytest.raises(ValueError):
        store.save_vectors("kb_1", ["chk_a", "chk_b"], V4[:1], model_name=MODEL)


def test_non_finite_vector_rejected(tmp_path):
    # NaN 入库后相似度排序会静默错乱，必须在写入时就拦下
    store = _store(tmp_path)
    bad = np.array([[1.0, np.nan, 0.0, 0.0]], dtype=np.float32)
    with pytest.raises(ValueError):
        store.save_vectors("kb_1", ["chk_a"], bad, model_name=MODEL)


def test_empty_save_is_noop(tmp_path):
    store = _store(tmp_path)
    assert store.save_vectors("kb_1", [], np.zeros((0, 4), np.float32), model_name=MODEL) == 0
    assert store.count("kb_1", model_name=MODEL) == 0


def test_pending_returns_all_on_first_build_in_input_order(tmp_path):
    store = _store(tmp_path)
    pending = store.pending_chunk_ids("kb_1", ["chk_c", "chk_a", "chk_b"], model_name=MODEL)
    assert pending == ["chk_c", "chk_a", "chk_b"]


def test_pending_skips_already_embedded(tmp_path):
    store = _store(tmp_path)
    store.save_vectors("kb_1", ["chk_a"], V4[:1], model_name=MODEL)
    pending = store.pending_chunk_ids("kb_1", ["chk_a", "chk_b"], model_name=MODEL)
    assert pending == ["chk_b"]


def test_pending_respects_model_name(tmp_path):
    store = _store(tmp_path)
    store.save_vectors("kb_1", ["chk_a"], V4[:1], model_name="bge-m3")
    assert store.pending_chunk_ids("kb_1", ["chk_a"], model_name="other-model") == ["chk_a"]


def test_pending_dedupes_input(tmp_path):
    store = _store(tmp_path)
    pending = store.pending_chunk_ids("kb_1", ["chk_a", "chk_a"], model_name=MODEL)
    assert pending == ["chk_a"]


def test_load_empty_returns_empty_matrix(tmp_path):
    store = _store(tmp_path)
    ids, matrix = store.load_matrix("kb_1", model_name=MODEL)
    assert ids == []
    assert matrix.shape == (0, 0)


def test_load_with_explicit_ids_keeps_requested_order(tmp_path):
    store = _store(tmp_path)
    store.save_vectors("kb_1", ["chk_a", "chk_b", "chk_c"], np.eye(3, 4, dtype=np.float32), model_name=MODEL)
    ids, matrix = store.load_matrix("kb_1", model_name=MODEL, chunk_ids=["chk_c", "chk_a"])
    assert ids == ["chk_c", "chk_a"]
    assert np.allclose(matrix, np.array([[0, 0, 1, 0], [1, 0, 0, 0]], np.float32))


def test_load_skips_missing_ids(tmp_path):
    store = _store(tmp_path)
    store.save_vectors("kb_1", ["chk_a"], V4[:1], model_name=MODEL)
    ids, matrix = store.load_matrix("kb_1", model_name=MODEL, chunk_ids=["chk_zzz", "chk_a"])
    assert ids == ["chk_a"]
    assert matrix.shape == (1, 4)


def test_load_without_ids_orders_by_chunk_id(tmp_path):
    store = _store(tmp_path)
    store.save_vectors("kb_1", ["chk_c", "chk_a"], V4, model_name=MODEL)
    ids, _ = store.load_matrix("kb_1", model_name=MODEL)
    assert ids == ["chk_a", "chk_c"]


def test_delete_version_removes_only_that_version(tmp_path):
    store = _store(tmp_path)
    store.save_vectors("kb_1", ["chk_a"], V4[:1], model_name=MODEL)
    store.save_vectors("kb_2", ["chk_a"], V4[:1], model_name=MODEL)
    assert store.delete_version("kb_1") == 1
    assert store.count("kb_1", model_name=MODEL) == 0
    assert store.count("kb_2", model_name=MODEL) == 1


def test_persists_across_reopen(tmp_path):
    path = tmp_path / "kb.db"
    first = VectorStore(path)
    first.save_vectors("kb_1", ["chk_a"], V4[:1], model_name=MODEL)
    first.close()
    second = VectorStore(path)
    try:
        ids, matrix = second.load_matrix("kb_1", model_name=MODEL)
        assert ids == ["chk_a"]
        assert np.allclose(matrix, V4[:1])
    finally:
        second.close()


def test_existing_chunk_ids_returns_set(tmp_path):
    store = _store(tmp_path)
    store.save_vectors("kb_1", ["chk_a", "chk_b"], V4, model_name=MODEL)
    assert store.existing_chunk_ids("kb_1", model_name=MODEL) == {"chk_a", "chk_b"}
