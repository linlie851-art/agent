"""BGE-M3 向量化封装（M6-1）。

为什么要包一层：检索层其余部分只依赖 ``Embedder`` 协议（``encode`` + ``dimension``），
测试用桩实现即可跑全链路，不必加载 2.2GB 权重。真模型只在 demo 和一条冒烟用例里出现。

三个容易踩的坑，这里都堵掉了：
1. **路径**：显式参数 → 环境变量 → 项目默认，三级回退；找不到就报错，绝不静默联网
   下载（离线环境下会挂半分钟再抛一堆和检索无关的堆栈）。
2. **池化**：BGE-M3 用 CLS（``last_hidden_state[:, 0]``），不是 mean pooling。用错池化
   不会报错，只会让相似度悄悄变差——这种 bug 最难查。
3. **归一化**：统一在 ``encode()`` 收口，出口向量范数为 1，于是余弦相似度就等于点积，
   下游只做矩阵乘即可。

性能实测（CPU，本机 24 核，1200 字 chunk 约 250 token）：

| 分批方式 | ms/块 |
| --- | --- |
| 原始顺序 bs=8 | 714 |
| 按长度排序 bs=8 | 552 |
| 按长度排序 bs=2 | **456** |

CPU 是内存带宽瓶颈，**批量越大越慢**（bs=32 反而 935 ms/块）；而 150~1199 字的 chunk 混在
一批里，``padding`` 会按最长那条补齐，白算几倍。所以先按长度排序再分批，跑完还原顺序。
GPU 上的最优批量与 CPU 相反，故 ``batch_size`` 保持显式参数、不作编译期假设。
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Protocol, Sequence, runtime_checkable

import numpy as np

DEFAULT_MODEL_DIRNAME = "bge-m3"
MODEL_ENV_VAR = "PAPER_QA_EMBEDDING_DIR"
DEVICE_ENV_VAR = "PAPER_QA_EMBED_DEVICE"
MODEL_NAME = "bge-m3"
DEFAULT_MAX_LENGTH = 8192
"""BGE-M3 支持 8192 token；分块文本远短于此，这个值只作截断上限。"""


class EmbeddingError(RuntimeError):
    """向量模型不可用、加载失败或编码失败。"""


@runtime_checkable
class Embedder(Protocol):
    """检索层对"向量模型"的全部要求。"""

    model_name: str
    dimension: int

    def encode(self, texts: Sequence[str], *, batch_size: int = 8) -> np.ndarray:
        """返回 ``(len(texts), dimension)`` 的 float32 矩阵，**逐行 L2 归一化**。"""
        ...


def project_root() -> Path:
    """``src/paper_evidence_qa/retrieval/embedder.py`` → 仓库根目录。"""
    return Path(__file__).resolve().parents[3]


def default_model_dir() -> Path:
    return project_root() / "data" / "models" / DEFAULT_MODEL_DIRNAME


def resolve_model_dir(explicit: str | Path | None = None) -> Path:
    """按"显式 → 环境变量 → 项目默认"顺序找模型目录。

    判定标准是目录里存在 ``config.json``——HF 模型的必要文件，缺它必然加载失败，
    早点跳过去比让 ``from_pretrained`` 抛更清楚。
    """
    candidates: list[tuple[str, Path]] = []
    if explicit is not None:
        candidates.append(("显式指定", Path(explicit)))

    env_value = os.environ.get(MODEL_ENV_VAR, "").strip()
    if env_value:
        candidates.append((f"环境变量 {MODEL_ENV_VAR}", Path(env_value)))

    candidates.append(("项目默认路径", default_model_dir()))

    tried: list[str] = []
    for origin, candidate in candidates:
        path = candidate.expanduser()
        tried.append(f"{origin}: {path}")
        if path.is_dir() and (path / "config.json").is_file():
            return path.resolve()

    raise EmbeddingError(
        "未找到可用的向量模型目录，已尝试：\n"
        + "\n".join(f"  - {item}" for item in tried)
        + f"\n请把 BGE-M3 放到项目默认路径，或用 {MODEL_ENV_VAR} 指向模型目录。\n"
        "下载需先设置 HF_ENDPOINT=https://hf-mirror.com 与 HF_HUB_DISABLE_XET=1。"
    )


def resolve_device(requested: str, *, cuda_available: bool) -> str:
    """把用户请求的 device 解析成实际 torch device 字符串。

    - ``auto``：有 CUDA 用 ``cuda``，否则 ``cpu``（默认，装了 CUDA torch 自动加速）
    - ``cpu``：始终 CPU（做 CPU/GPU 对照实验时显式指定）
    - ``cuda``：显式要 GPU 但没有，明确报错——不静默降级，否则"以为在 GPU 上跑"
      其实在 CPU 上慢慢跑，实验结论全错

    纯函数、不 import torch，便于无 GPU 环境测试。
    """
    value = (requested or "auto").strip().lower()
    if value == "auto":
        return "cuda" if cuda_available else "cpu"
    if value == "cpu":
        return "cpu"
    if value == "cuda":
        if not cuda_available:
            raise EmbeddingError(
                "显式指定 device='cuda' 但当前 torch 不支持 CUDA（cpu 版或未装驱动）。"
                "请安装 CUDA 版 torch，或改回 device='auto' / 'cpu'。"
            )
        return "cuda"
    raise EmbeddingError(
        f"未知 device {requested!r}，可选：auto / cpu / cuda"
    )


def l2_normalize(matrix: np.ndarray | list) -> np.ndarray:
    """按行做 L2 归一化；零向量保持为零（不除零，也不制造 NaN）。"""
    array = np.asarray(matrix, dtype=np.float32)
    if array.ndim == 1:
        array = array.reshape(1, -1)
    norms = np.linalg.norm(array, axis=1, keepdims=True)
    norms = np.where(norms == 0.0, 1.0, norms)
    return (array / norms).astype(np.float32)


class BGEM3Embedder:
    """BGE-M3 本地推理。构造时不加载权重，首次 ``encode`` 才真正载入。"""

    def __init__(
        self,
        model_dir: str | Path | None = None,
        *,
        model_name: str = MODEL_NAME,
        device: str = "auto",
        max_length: int = DEFAULT_MAX_LENGTH,
    ) -> None:
        self.model_name = model_name
        self.dimension = 0
        self._model_dir_arg = model_dir
        # 显式参数 > 环境变量 > 默认 auto。环境变量便于不改代码强制 CPU 做对照。
        env_device = os.environ.get(DEVICE_ENV_VAR, "").strip()
        self._device_requested = device if device != "auto" else (env_device or device)
        self._device_name: str | None = None  # 解析后的实际 device，_ensure_loaded 时确定
        self._max_length = max_length
        self._loaded = False
        self._resolved_dir: Path | None = None
        self._torch = None
        self._tokenizer = None
        self._model = None

    @property
    def model_dir(self) -> Path:
        if self._resolved_dir is None:
            self._resolved_dir = resolve_model_dir(self._model_dir_arg)
        return self._resolved_dir

    def _ensure_loaded(self) -> None:
        if self._loaded:
            return
        try:
            import torch
            from transformers import AutoModel, AutoTokenizer
        except ImportError as error:  # pragma: no cover - 环境问题，不在单测覆盖范围
            raise EmbeddingError(
                "缺少 torch / transformers，无法加载 BGE-M3；"
                "请安装 embedding 可选依赖（pip install -e '.[embedding]'）"
            ) from error

        path = self.model_dir
        try:
            tokenizer = AutoTokenizer.from_pretrained(str(path), local_files_only=True)
            model = AutoModel.from_pretrained(str(path), local_files_only=True)
        except Exception as error:  # noqa: BLE001 — 上游异常统一映射
            raise EmbeddingError(
                f"加载 BGE-M3 失败：{path}\n原始错误：{error}"
            ) from error

        model.eval()
        # 解析 device：auto → 有 CUDA 用 cuda；显式 cpu/cuda 尊重用户；cuda 无 GPU 明确报错
        self._device_name = resolve_device(
            self._device_requested, cuda_available=torch.cuda.is_available()
        )
        model.to(self._device_name)
        self._torch = torch
        self._tokenizer = tokenizer
        self._model = model
        self.dimension = int(model.config.hidden_size)
        self._loaded = True

    def encode(self, texts, *, batch_size: int = 8) -> np.ndarray:  # noqa: ANN001
        """把文本编码成归一化向量。单条字符串也接受。

        内部按文本长度排序后分批（减少 padding 浪费），返回顺序仍与输入一一对应。
        """
        if batch_size < 1:
            raise ValueError("batch_size 必须 ≥ 1")
        items = [texts] if isinstance(texts, str) else list(texts)
        if not items:
            return np.zeros((0, self.dimension if self._loaded else 0), dtype=np.float32)

        self._ensure_loaded()

        # 长度排序：str 长度作代理指标，够用且免去预分词；sorted 稳定，等长保持原序
        order = sorted(range(len(items)), key=lambda index: (len(items[index]), index))
        ordered = [items[index] for index in order]
        batches = [
            self._encode_batch(ordered[start : start + batch_size])
            for start in range(0, len(ordered), batch_size)
        ]
        stacked = np.concatenate(batches, axis=0)

        # 还原成输入顺序：inverse[原下标] = 排序后的行号
        inverse = np.empty(len(items), dtype=np.intp)
        inverse[order] = np.arange(len(items))
        return l2_normalize(stacked[inverse])

    def _encode_batch(self, texts: Sequence[str]) -> np.ndarray:
        batch = self._tokenizer(
            list(texts),
            padding=True,
            truncation=True,
            max_length=self._max_length,
            return_tensors="pt",
        )
        device = self._torch.device(self._device_name)
        batch = {key: value.to(device) for key, value in batch.items()}
        with self._torch.inference_mode():
            hidden = self._model(**batch).last_hidden_state[:, 0]
        return hidden.detach().cpu().numpy().astype(np.float32)


__all__ = [
    "DEFAULT_MODEL_DIRNAME",
    "DEVICE_ENV_VAR",
    "MODEL_ENV_VAR",
    "MODEL_NAME",
    "BGEM3Embedder",
    "Embedder",
    "EmbeddingError",
    "default_model_dir",
    "l2_normalize",
    "project_root",
    "resolve_device",
    "resolve_model_dir",
]
