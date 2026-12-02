"""BM25 词法召回（M6-3）。

为什么在向量召回之外还要一条词法路：**语义分不出高下时，字面命中是硬信号**。
M6-2 在真实语料上实测同域 top-1 = 0.5572、跨域 top-1 = 0.4350，top1→top5 只差 0.05——
1200 字的块把语义摊平了，纯按余弦排序接近噪声。而 ``BGE-M3``、``nDCG@10``、``2023``
这类术语，「出现过」和「没出现过」是二值的，BM25 一找一个准。

三个刻意选择：

1. **不引 ``rank_bm25``**：它默认英文空白分词，对中文等于失效；自己写才能把
   ``k1`` / ``b`` 暴露成实验变量——这两个参数是要写进论文的，不能藏在库里；
2. **中文按字符 bigram**：``"长上下文"`` → ``长上/上下/下文``。零依赖、中英通吃、
   不需要维护词典。代价是个别词组被切碎，单字词（``"图"``）保留原字以保可检索；
3. **分数不做归一化**：BM25 分数上界取决于语料，和余弦不可比。跨路可比是
   ``fusion`` 的职责（RRF 只看名次），这里保持原样，便于单独调参与诊断。
"""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from collections.abc import Sequence

import numpy as np

from paper_evidence_qa.retrieval.semantic import DEFAULT_K, Hit
from paper_evidence_qa.schemas import Chunk

K1_DEFAULT = 1.2
"""词频饱和系数。越大越"词频不封顶"，常用文献值 1.2。"""

B_DEFAULT = 0.75
"""长度归一化强度。0 = 完全不归一化，1 = 完全按长度折减，常用文献值 0.75。"""

_WORD_RE = re.compile(r"[a-z0-9]+")
_CJK_RE = re.compile(r"[\u4e00-\u9fff]+")


def tokenize(text: str) -> list[str]:
    """切词：英文/数字按词，中文按字符 bigram，结果保持原文出现顺序。

    ``"BGE-M3 模型"`` → ``["bge", "m3", "模型"]``
    ``"长上下文退化"`` → ``["长上", "上下", "下文", "文退", "退化"]``
    """
    if not text:
        return []
    lowered = text.lower()
    positioned: list[tuple[int, str]] = []
    for match in _WORD_RE.finditer(lowered):
        positioned.append((match.start(), match.group()))
    for match in _CJK_RE.finditer(lowered):
        run = match.group()
        if len(run) == 1:
            # 单字没有 bigram 可切，保留原字——否则"图"这类独立成段的词彻底不可检索
            positioned.append((match.start(), run))
        else:
            for offset in range(len(run) - 1):
                positioned.append((match.start() + offset, run[offset : offset + 2]))
    positioned.sort(key=lambda item: item[0])
    return [token for _, token in positioned]


class BM25Index:
    """一个版本的内存倒排索引：建一次，反复查询。

    建索引要读完这一版的全部 chunk 文本（2.6k 块 ≈ 3 MB），这是 BM25 与向量索引
    的根本差别：向量是离线算好存库的，BM25 的统计量必须在查询时现算——但只算一次。
    """

    def __init__(
        self,
        *,
        kb_version: str,
        chunks: Sequence[Chunk],
        doc_terms: Sequence[dict[str, int]],
        k1: float = K1_DEFAULT,
        b: float = B_DEFAULT,
    ) -> None:
        self.kb_version = kb_version
        self.k1 = k1
        self.b = b
        self._chunks = tuple(chunks)
        self._ids = tuple(chunk.chunk_id for chunk in chunks)
        self._doc_terms = tuple(doc_terms)
        self._lengths = tuple(sum(terms.values()) for terms in doc_terms)
        count = len(self._ids)
        self._avgdl = (sum(self._lengths) / count) if count else 0.0

        document_freq: Counter[str] = Counter()
        for terms in doc_terms:
            document_freq.update(terms.keys())
        # 标准 BM25 的 idf 变体，恒为正：避免"词在全部文档里都出现"时出现负分
        self._idf = {
            term: math.log(1 + (count - df + 0.5) / (df + 0.5))
            for term, df in document_freq.items()
        }

        postings: dict[str, list[int]] = defaultdict(list)
        for position, terms in enumerate(doc_terms):
            for term in terms:
                postings[term].append(position)
        self._postings = {term: tuple(rows) for term, rows in postings.items()}

    @classmethod
    def build(
        cls,
        chunks: Sequence[Chunk],
        *,
        kb_version: str | None = None,
        k1: float = K1_DEFAULT,
        b: float = B_DEFAULT,
    ) -> "BM25Index":
        items = list(chunks)
        versions = {chunk.kb_version for chunk in items}
        if len(versions) > 1:
            raise ValueError(
                f"一次只能索引一个知识库版本，收到 {len(versions)} 个：{sorted(versions)}"
            )
        if kb_version is None:
            kb_version = versions.pop() if versions else ""
        elif versions and kb_version not in versions:
            raise ValueError(
                f"块版本 {sorted(versions)[0]} 与声明的版本 {kb_version} 不一致"
            )
        return cls(
            kb_version=kb_version,
            chunks=items,
            doc_terms=[Counter(tokenize(chunk.text)) for chunk in items],
            k1=k1,
            b=b,
        )

    def __len__(self) -> int:
        return len(self._ids)

    def __bool__(self) -> bool:
        return bool(self._ids)

    @property
    def ids(self) -> list[str]:
        return list(self._ids)

    def score(self, query: str) -> np.ndarray:
        """返回每篇文档与查询的 BM25 分数；无词命中的文档为 0。"""
        scores = np.zeros(len(self._ids), dtype=np.float64)
        if not self._ids:
            return scores
        terms = sorted({token for token in tokenize(query) if token in self._idf})
        if not terms:
            return scores
        for term in terms:
            idf = self._idf[term]
            for position in self._postings[term]:
                tf = self._doc_terms[position][term]
                length_norm = (
                    1 - self.b + self.b * self._lengths[position] / self._avgdl
                    if self._avgdl
                    else 1.0
                )
                scores[position] += (
                    idf * tf * (self.k1 + 1) / (tf + self.k1 * length_norm)
                )
        return scores


def bm25_search(index: BM25Index, query: str, *, k: int = DEFAULT_K) -> list[Hit]:
    """词法召回：只返回有词命中的块，按 BM25 降序。

    没有词命中就是 0 分，0 分的块不进结果——这和语义路"给每个块都打个分"不同，
    是 BM25 的性质：它衡量的是"这个词在不在"，不是"像不像"。
    """
    text = (query or "").strip()
    if not text:
        raise ValueError("查询不能为空")
    if k < 1:
        raise ValueError("k 必须 ≥ 1")
    if not index:
        return []

    scores = index.score(text)
    ranked = sorted(
        (
            (position, float(scores[position]))
            for position in range(len(scores))
            if scores[position] > 0
        ),
        # 同分按 chunk_id 升序：BM25 同分很常见（同词频同长度），
        # 不定序会让同一 query 两次跑出不同 top-k，指标失去意义。
        key=lambda item: (-item[1], index.ids[item[0]]),
    )

    hits: list[Hit] = []
    for position, score in ranked[:k]:
        chunk = index._chunks[position]  # noqa: SLF001 — 同模块内的索引视图
        locator = chunk.locator
        hits.append(
            Hit(
                chunk_id=chunk.chunk_id,
                paper_id=chunk.paper_id,
                score=score,
                rank=len(hits) + 1,
                chunk_index=chunk.chunk_index,
                page_from=getattr(locator, "page_from", None),
                page_to=getattr(locator, "page_to", None),
                text=chunk.text,
                routes=("bm25",),
                route_ranks=(("bm25", len(hits) + 1),),
            )
        )
    return hits


__all__ = [
    "B_DEFAULT",
    "K1_DEFAULT",
    "BM25Index",
    "bm25_search",
    "tokenize",
]
