"""人选解析（discover/select.py）测试。

这层最容易出"静默错误"：少选几个序号不会报错，但实验数据就少了，
而报告上的数字看不出缺了哪几篇。所以主要测**报错路径**。
"""

from __future__ import annotations

import pytest

from paper_evidence_qa.discover.select import SelectionError, parse_selection


def test_single_and_range():
    assert parse_selection("1,3-5") == (1, 3, 4, 5)


def test_full_width_separators_accepted():
    """中文输入法下逗号常是全角，不该因此报错。"""
    assert parse_selection("1，3、5") == (1, 3, 5)


def test_duplicates_collapse_but_order_preserved():
    assert parse_selection("3,1,3,2") == (3, 1, 2)


def test_range_and_single_overlap_collapse():
    assert parse_selection("1-3,2,4") == (1, 2, 3, 4)


def test_whitespace_tolerated():
    assert parse_selection(" 1 , 2-4 ") == (1, 2, 3, 4)


def test_out_of_range_reports_all_offenders():
    with pytest.raises(SelectionError) as info:
        parse_selection("1,7,9", count=5)
    message = str(info.value)
    assert "7、9" in message
    assert "5 条候选" in message


def test_range_checked_at_upper_bound_only():
    assert parse_selection("5", count=5) == (5,)


def test_empty_spec_rejected():
    with pytest.raises(SelectionError, match="为空"):
        parse_selection("   ")


def test_empty_item_rejected():
    with pytest.raises(SelectionError, match="空项"):
        parse_selection("1,,3")


def test_reversed_range_rejected():
    with pytest.raises(SelectionError, match="起始大于结束"):
        parse_selection("5-3")


def test_zero_rejected():
    with pytest.raises(SelectionError, match="从 1 开始"):
        parse_selection("0-2")


def test_non_numeric_rejected():
    with pytest.raises(SelectionError, match="看不懂"):
        parse_selection("1,abc")


def test_decimal_rejected():
    with pytest.raises(SelectionError):
        parse_selection("1.5")


def test_count_not_given_skips_range_check():
    """语法校验与越界校验分开：联网前只能做前者。"""
    assert parse_selection("99") == (99,)


def test_zero_candidates_rejected_when_count_given():
    with pytest.raises(SelectionError, match="没有候选"):
        parse_selection("1", count=0)
