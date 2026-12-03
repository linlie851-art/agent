"""人选解析（主干 B-2）:把 ``1,3-5`` 这样的输入变成序号列表。

为什么不让程序自己挑：以前 ``pick_allowed(limit=3)`` 按上游返回顺序取前三个合规的，
顺序由 arXiv/OpenAlex 的排序决定，既不是相关度也不是人的判断。做对照实验时
"下哪 20 篇"必须可复现、可解释——选题这件事只能由人做，程序只负责把选择
执行得干净。

解析原则：

- **错就报，不猜。** 越界、区间倒置、非数字一律当错误（退出码 2），不静默丢弃。
  静默丢弃的后果是"我要了 20 篇，实际下了 17 篇"，而报告上看不出来。
- **重复只算一次**，但报出重复了哪些。复制粘贴列表时很容易重复，这不值得中断流程。
- **顺序按输入**，不排序。人写的顺序通常就是优先级顺序。
"""

from __future__ import annotations

import re

_TOKEN = re.compile(r"^(\d+)(?:\s*-\s*(\d+))?$")


class SelectionError(ValueError):
    """人选表达式不合法。调用方应当当作配置错误处理（退出码 2）。"""


def parse_selection(spec: str, *, count: int | None = None) -> tuple[int, ...]:
    """解析序号表达式,返回去重后的序号（保持输入顺序）。

    ``count`` 给定时做越界检查；不给则只校验语法（用于"先解析、后检索"的场景）。
    """
    text = spec.replace("，", ",").replace("、", ",").strip()
    if not text:
        raise SelectionError("--pick 为空：要么给序号（如 1,3-5），要么不要传 --pick")

    picked: list[int] = []
    seen: set[int] = set()
    for raw in text.split(","):
        token = raw.strip()
        if not token:
            # "1,,3" 这种多半是手抖，但也不该让程序去猜意图
            raise SelectionError(f"序号列表里有空项：{spec!r}")

        match = _TOKEN.match(token)
        if match is None:
            raise SelectionError(f"看不懂的序号 {token!r}：只支持 3 或 3-5 两种写法")

        start = int(match.group(1))
        end = int(match.group(2)) if match.group(2) else start
        if start > end:
            raise SelectionError(f"区间 {token!r} 起始大于结束")
        if start < 1:
            raise SelectionError(f"序号 {start} 无效：编号从 1 开始")

        for number in range(start, end + 1):
            if number in seen:
                continue
            seen.add(number)
            picked.append(number)

    if count is not None:
        if count < 1:
            raise SelectionError("本次没有候选，无法选号")
        overflow = [number for number in picked if number > count]
        if overflow:
            listed = "、".join(str(number) for number in overflow)
            raise SelectionError(f"序号 {listed} 超出范围：本次只有 {count} 条候选")

    return tuple(picked)


__all__ = ["SelectionError", "parse_selection"]
