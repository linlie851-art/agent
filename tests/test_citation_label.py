"""引用标签的可定位性测试。

同页多块的标签必须能区分——这是 M11"引用可定位率"的前提。旧实现只写到页码，
``[1]`` 和 ``[4]`` 同属一篇 p.6 时标签完全相同，读者分不清指的是哪一段。
"""

from __future__ import annotations

from paper_evidence_qa.retrieval.semantic import Hit


def make_hit(chunk_index: int, *, page: int = 6, authors=("Pipitone",)) -> Hit:  # noqa: ANN001
    return Hit(
        chunk_id=f"chk_{chunk_index:016d}",
        paper_id="ppr_same",
        score=0.5,
        rank=1,
        chunk_index=chunk_index,
        page_from=page,
        page_to=page,
        text="正文",
        title="同一篇论文",
        authors=authors,
        year=2024,
    )


def test_same_page_different_chunks_have_distinct_labels() -> None:
    first = make_hit(chunk_index=0)
    second = make_hit(chunk_index=3)
    assert first.citation_label != second.citation_label
    assert "块1" in first.citation_label
    assert "块4" in second.citation_label


def test_label_still_contains_page_and_author() -> None:
    label = make_hit(chunk_index=2).citation_label
    assert "Pipitone" in label
    assert "p.6" in label
    assert "(2024)" in label
