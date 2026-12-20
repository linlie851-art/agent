"""把 M6 的 Retriever 适配成 M11 评估协议。

评估器只认 ``retrieve_ids(query, k)``；真实 Retriever 返回的是 ``Hit`` 列表。
这层适配只抽 id、透传参数，不改变任何检索行为——保证"评估看到的排序"就是
"用户实际看到的排序"。
"""

from __future__ import annotations

from typing import Any


class RetrieverAdapter:
    def __init__(
        self, retriever: Any, *, mode: str = "hybrid", use_hyde: bool = False
    ) -> None:  # noqa: ANN401
        self._retriever = retriever
        self.mode = mode
        self.use_hyde = use_hyde

    def retrieve_ids(self, query: str, *, k: int) -> list[str]:
        hits = self._retriever.retrieve(
            query, mode=self.mode, k=k, use_hyde=self.use_hyde
        )
        return [hit.chunk_id for hit in hits]


__all__ = ["RetrieverAdapter"]
