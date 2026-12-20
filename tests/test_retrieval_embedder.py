"""M6-1 向量化封装测试。

三个关注点：
1. 模型路径三级回退（显式 → 环境变量 → 项目默认）必须可预期——找不到就报错，
   绝不静默联网下载（离线环境下会挂 30 秒再抛一堆无关堆栈）。
2. 批量与归一化是纯逻辑，用桩实现测，不加载真模型。
3. 真模型只跑一条冒烟用例，且默认跳过：它要加载 2.2GB 权重，不该拖慢日常回归。
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

from paper_evidence_qa.retrieval import embedder as embedder_module
from paper_evidence_qa.retrieval.embedder import (
    DEFAULT_MODEL_DIRNAME,
    MODEL_ENV_VAR,
    BGEM3Embedder,
    Embedder,
    DEVICE_ENV_VAR,
    EmbeddingError,
    l2_normalize,
    resolve_device,
    resolve_model_dir,
)


def _make_model_dir(root: Path, name: str = DEFAULT_MODEL_DIRNAME) -> Path:
    """造一个"看起来像 HF 模型目录"的目录：只需要 config.json 存在。"""
    path = root / name
    path.mkdir(parents=True, exist_ok=True)
    (path / "config.json").write_text("{}", encoding="utf-8")
    return path


class _StubEmbedder(BGEM3Embedder):
    """不加载模型，用长度做第一维，其余维固定值——便于验证归一化。"""

    def __init__(self) -> None:
        super().__init__(model_dir="unused")
        self.batch_calls: list[int] = []

    def _ensure_loaded(self) -> None:
        self.dimension = 4
        self._loaded = True

    def _encode_batch(self, texts):  # noqa: ANN001, ANN202
        self.batch_calls.append(len(texts))
        return np.array([[float(len(t)), 3.0, 4.0, 0.0] for t in texts], dtype=np.float32)


# ---------- 路径解析 ----------


def test_explicit_dir_wins_over_env(tmp_path, monkeypatch):
    explicit = _make_model_dir(tmp_path, "explicit")
    env_dir = _make_model_dir(tmp_path, "env")
    monkeypatch.setenv(MODEL_ENV_VAR, str(env_dir))
    assert resolve_model_dir(explicit) == explicit.resolve()


def test_env_var_used_when_no_explicit(tmp_path, monkeypatch):
    env_dir = _make_model_dir(tmp_path, "env")
    monkeypatch.setenv(MODEL_ENV_VAR, str(env_dir))
    assert resolve_model_dir() == env_dir.resolve()


def test_default_project_dir_is_last_resort(tmp_path, monkeypatch):
    default = _make_model_dir(tmp_path, "default")
    monkeypatch.delenv(MODEL_ENV_VAR, raising=False)
    monkeypatch.setattr(embedder_module, "default_model_dir", lambda: default)
    assert resolve_model_dir() == default.resolve()


def test_dir_without_config_json_is_skipped(tmp_path, monkeypatch):
    broken = tmp_path / "broken"
    broken.mkdir()
    good = _make_model_dir(tmp_path, "good")
    monkeypatch.setenv(MODEL_ENV_VAR, str(good))
    # 显式给了路径但里面没有 config.json → 视为不可用，继续往下找
    assert resolve_model_dir(broken) == good.resolve()


def test_all_candidates_missing_raises_with_hint(tmp_path, monkeypatch):
    monkeypatch.delenv(MODEL_ENV_VAR, raising=False)
    monkeypatch.setattr(embedder_module, "default_model_dir", lambda: tmp_path / "nope")
    with pytest.raises(EmbeddingError) as excinfo:
        resolve_model_dir(tmp_path / "also-nope")
    message = str(excinfo.value)
    assert MODEL_ENV_VAR in message, "错误信息必须告诉用户可以用环境变量指定路径"
    assert "项目默认路径" in message, "错误信息必须说明试过哪些位置，否则用户无从排查"
    assert "hf-mirror.com" in message, "国内下载必须提示镜像，否则用户会卡在超时"


def test_empty_env_var_treated_as_unset(tmp_path, monkeypatch):
    default = _make_model_dir(tmp_path, "default")
    monkeypatch.setenv(MODEL_ENV_VAR, "")
    monkeypatch.setattr(embedder_module, "default_model_dir", lambda: default)
    assert resolve_model_dir() == default.resolve()


def test_default_model_dir_ends_with_model_name():
    assert embedder_module.default_model_dir().name == DEFAULT_MODEL_DIRNAME
    assert embedder_module.default_model_dir().parts[-3:] == ("data", "models", DEFAULT_MODEL_DIRNAME)


def test_embedder_satisfies_protocol_without_loading_model():
    # 构造 embedder 不得触碰磁盘/权重，否则所有单测都会被 2.2GB 模型绑架
    assert isinstance(BGEM3Embedder(model_dir="whatever"), Embedder)


def test_dimension_unknown_before_load():
    emb = BGEM3Embedder(model_dir="whatever")
    assert emb.dimension == 0
    assert emb.model_name == "bge-m3"


# ---------- 批量与归一化 ----------


def test_encode_single_string_is_treated_as_one_item():
    emb = _StubEmbedder()
    matrix = emb.encode("abcdef")
    assert matrix.shape == (1, 4)
    assert emb.batch_calls == [1]


def test_encode_respects_batch_size():
    emb = _StubEmbedder()
    matrix = emb.encode([f"t{i}" for i in range(7)], batch_size=3)
    assert matrix.shape == (7, 4)
    assert emb.batch_calls == [3, 3, 1]


def test_encode_empty_input_returns_empty_matrix():
    emb = _StubEmbedder()
    matrix = emb.encode([])
    assert matrix.shape == (0, 0)
    assert emb.batch_calls == []


def test_encode_output_is_l2_normalized():
    emb = _StubEmbedder()
    matrix = emb.encode(["ab", "abcdef"])
    norms = np.linalg.norm(matrix, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-6)


def test_encode_returns_rows_in_input_order():
    # 内部为了减少 padding 会按长度排序分批，但调用方拿到的行必须与输入一一对应——
    # 错位不会报错，只会让向量挂到别的 chunk 上，检索结果全错且极难察觉
    emb = _StubEmbedder()
    texts = ["a", "aaaaaaaaaaaa", "aaa", "aaaaaa"]
    matrix = emb.encode(texts, batch_size=2)
    expected = l2_normalize(
        np.array([[float(len(t)), 3.0, 4.0, 0.0] for t in texts], dtype=np.float32)
    )
    assert np.allclose(matrix, expected, atol=1e-6)


def test_encode_rejects_non_positive_batch_size():
    emb = _StubEmbedder()
    with pytest.raises(ValueError):
        emb.encode(["a"], batch_size=0)


def test_l2_normalize_handles_zero_row():
    matrix = l2_normalize(np.array([[3.0, 4.0], [0.0, 0.0]], dtype=np.float32))
    assert np.allclose(matrix[0], [0.6, 0.8], atol=1e-6)
    assert np.allclose(matrix[1], [0.0, 0.0])


# ---------- device 选择（auto / cpu / cuda） ----------


def test_resolve_device_auto_prefers_cuda():
    assert resolve_device("auto", cuda_available=True) == "cuda"


def test_resolve_device_auto_falls_back_to_cpu():
    assert resolve_device("auto", cuda_available=False) == "cpu"


def test_resolve_device_explicit_cpu_always_cpu():
    assert resolve_device("cpu", cuda_available=True) == "cpu"
    assert resolve_device("cpu", cuda_available=False) == "cpu"


def test_resolve_device_explicit_cuda_without_gpu_raises():
    """显式要 GPU 但没有，必须明确报错，不静默降级到 CPU。"""
    with pytest.raises(EmbeddingError, match="cuda"):
        resolve_device("cuda", cuda_available=False)


def test_resolve_device_explicit_cuda_with_gpu_ok():
    assert resolve_device("cuda", cuda_available=True) == "cuda"


def test_device_env_var_overrides_auto(monkeypatch):
    """环境变量可在不改代码的情况下强制 CPU（做 CPU/GPU 对照实验）。"""
    monkeypatch.setenv(DEVICE_ENV_VAR, "cpu")
    emb = BGEM3Embedder(model_dir="unused")
    assert emb._device_requested == "cpu"


def test_explicit_device_wins_over_env(monkeypatch):
    monkeypatch.setenv(DEVICE_ENV_VAR, "cpu")
    emb = BGEM3Embedder(model_dir="unused", device="cuda")
    assert emb._device_requested == "cuda"


def test_l2_normalize_accepts_1d_input():
    matrix = l2_normalize(np.array([3.0, 4.0], dtype=np.float32))
    assert matrix.shape == (1, 2)
    assert np.allclose(matrix[0], [0.6, 0.8], atol=1e-6)


# ---------- 真模型冒烟（默认跳过） ----------


@pytest.mark.skipif(
    os.environ.get("PAPER_QA_RUN_MODEL_TESTS") != "1",
    reason="加载 2.2GB 权重，日常回归不跑；用 PAPER_QA_RUN_MODEL_TESTS=1 启用",
)
def test_real_bge_m3_smoke():
    emb = BGEM3Embedder()
    matrix = emb.encode(
        [
            "Retrieval augmented generation reduces hallucination.",
            "RAG grounds the answer in retrieved passages.",
            "The cat sat on the mat.",
        ]
    )
    assert matrix.shape == (3, 1024)
    assert emb.dimension == 1024
    related, unrelated = float(matrix[0] @ matrix[1]), float(matrix[0] @ matrix[2])
    assert related > unrelated + 0.2
