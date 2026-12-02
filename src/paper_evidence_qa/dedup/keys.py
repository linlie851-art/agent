"""匹配键派生与候选分组（M4-1）。

**为什么不能复用 M2 的 ``canonical_key()``。** 那个函数只返回一个键，优先级是
DOI > arXiv ID > 标题+年份。这在同一份输入里没问题，但在跨源合并时会漏：

| 候选 | 来源 | 手上有什么 | ``canonical_key()`` 结果 |
| --- | --- | --- | --- |
| A | Crossref | DOI | ``doi:10.1234/abc`` |
| B | arXiv | arXiv ID | ``arxiv:2401.00001`` |
| C | OpenAlex | 只有标题 | ``title:...|2024`` |

A、B、C 明明是同一篇论文，却派生出三个互不相等的键——去重直接失效。
根因是它假设"一篇论文只有一个可用标识"，而真实的上游数据是**各源各给一部分**。

所以这里改成"一篇论文派生**一组**键"：能派生的全给出来，交给并查集按"共享任意
一个键即连通"来分组。键分两档，用途不同：

- **强键**（``doi:`` / ``arxiv:``）：唯一分配的标识，共享即同一篇。
- **弱键**（``title:`` + 年份）：只作补充，用于把"缺少强键的候选"吸附到强键簇上，
  或让两个都缺强键的候选互相合并。要求标题归一化后完全相等且年份相同，
  不做模糊匹配——宁漏勿错。

一条容易被忽略的安全底线：**强键冲突时绝不合并**。标题相同的论文太多了
（同名综述、同名不同领域），DOI 不同就是不同论文。并查集的传递性会让这条底线
失效（A—弱键—B—弱键—C 会把 A、C 并成一簇），所以弱候选"一对多"时保持独立。
"""

from __future__ import annotations

from collections.abc import Sequence

from paper_evidence_qa.schemas import PaperRecord
from paper_evidence_qa.sources.base import SourceCandidate
from paper_evidence_qa.sources.normalize import (
    normalize_arxiv_id,
    normalize_doi,
    normalize_title,
)

STRONG_KEY_PREFIXES = ("doi:", "arxiv:")
"""强键前缀。共享强键即视为同一篇论文。"""

WEAK_KEY_PREFIX = "title:"
"""弱键前缀。只用于补充连线，不能单独作为同一性证据。"""


def identity_keys(paper: PaperRecord) -> frozenset[str]:
    """派生一篇论文的**全部**可用匹配键。

    正常情况下返回 1~3 个键（DOI、arXiv ID、标题+年份），一个都没有时返回空集——
    空集是明确信号：这条记录无法参与去重，调用方必须自己决定是保留还是丢弃。
    """
    keys: set[str] = set()

    doi = normalize_doi(paper.doi)
    if doi:
        keys.add(f"doi:{doi}")

    arxiv_id = normalize_arxiv_id(paper.arxiv_id)
    if arxiv_id:
        keys.add(f"arxiv:{arxiv_id}")

    # 弱键要求年份已知。``|na`` 会把所有"年份缺失的同名文献"并成一簇，
    # 这种误合的代价（证据张冠李戴）比漏合（多一条记录）高得多。
    title = normalize_title(paper.title)
    if title and paper.year is not None:
        keys.add(f"{WEAK_KEY_PREFIX}{title}|{paper.year}")

    return frozenset(keys)


def is_strong_key(key: str) -> bool:
    """判断是否是强键。"""
    return key.startswith(STRONG_KEY_PREFIXES)


def group_candidates(
    candidates: Sequence[SourceCandidate],
) -> list[list[SourceCandidate]]:
    """把候选按同一性分组。组内顺序与输入顺序一致，组间按首次出现顺序排列。

    分三步，顺序不能颠倒：

    1. **强键建簇**：共享 DOI 或 arXiv ID 的直接并起来。这一步不受弱键干扰，
       标题撞车也拆不开它们。
    2. **弱候选吸附**：没有强键的候选，看它的弱键能对上几个已建立的簇。
       恰好一个 → 并入；一个都对不上 → 留待第三步；对上多个 → **歧义，保持独立**。
    3. **弱候选互连**：剩下的（都缺强键）按弱键互相合并。

    第 2 步的"一对多保持独立"是防止并查集传递性误合的关键：
    ``A(DOI-1) --标题-- B(无强键) --标题-- C(DOI-2)`` 若按边直接连通，
    A 与 C 会进同一簇，而它们的 DOI 明确冲突。
    """
    if not candidates:
        return []

    key_sets = [identity_keys(candidate.paper) for candidate in candidates]
    union_find = _UnionFind(len(candidates))

    # ---- 第 1 步：强键建簇
    strong_owner: dict[str, int] = {}
    for index, keys in enumerate(key_sets):
        for key in keys:
            if not is_strong_key(key):
                continue
            owner = strong_owner.setdefault(key, index)
            if owner != index:
                union_find.union(index, owner)

    # 弱键 → 用过这个弱键的"有强键候选"集合。第 2 步据此判断吸附目标。
    weak_owners: dict[str, set[int]] = {}
    for index, keys in enumerate(key_sets):
        if not any(is_strong_key(key) for key in keys):
            continue
        for key in keys:
            if not is_strong_key(key):
                weak_owners.setdefault(key, set()).add(index)

    # ---- 第 2 步：弱候选吸附
    loose: list[int] = []
    for index, keys in enumerate(key_sets):
        if any(is_strong_key(key) for key in keys):
            continue

        targets: set[int] = set()
        for key in keys:
            for owner in weak_owners.get(key, ()):
                targets.add(union_find.find(owner))

        if len(targets) == 1:
            union_find.union(index, targets.pop())
        elif not targets:
            loose.append(index)
        # len(targets) >= 2：歧义，保持独立，宁可漏合并。

    # ---- 第 3 步：弱候选互连
    weak_anchor: dict[str, int] = {}
    for index in loose:
        for key in key_sets[index]:
            owner = weak_anchor.setdefault(key, index)
            if owner != index:
                union_find.union(index, owner)

    # ---- 归并输出，保持输入顺序
    buckets: dict[int, list[SourceCandidate]] = {}
    for index, candidate in enumerate(candidates):
        buckets.setdefault(union_find.find(index), []).append(candidate)
    return list(buckets.values())


class _UnionFind:
    """并查集。固定"小下标做根"，让分组结果与输入顺序无关地稳定。

    不引第三方依赖：这里只有三四十行，自己写比引入 ``union-find`` 更好审。
    """

    __slots__ = ("_parent",)

    def __init__(self, size: int) -> None:
        self._parent = list(range(size))

    def find(self, index: int) -> int:
        root = index
        while self._parent[root] != root:
            root = self._parent[root]
        # 路径压缩：把沿途节点直接挂到根上，后续查询接近 O(1)
        while self._parent[index] != root:
            self._parent[index], index = root, self._parent[index]
        return root

    def union(self, left: int, right: int) -> None:
        left_root = self.find(left)
        right_root = self.find(right)
        if left_root == right_root:
            return
        if left_root > right_root:
            left_root, right_root = right_root, left_root
        self._parent[right_root] = left_root


__all__ = [
    "STRONG_KEY_PREFIXES",
    "WEAK_KEY_PREFIX",
    "group_candidates",
    "identity_keys",
    "is_strong_key",
]
