"""给按内容寻址的 PDF 加一份可读名字。

为什么主文件名必须是 sha256、不能直接改成标题
--------------------------------------------
``data/files/{sha256}.pdf`` 是**内容寻址**：同一篇论文从两个源下到完全相同的字节，
文件名就相同，不会出现两份；反过来若用标题命名，上游标题里一个 ``/`` 就能把路径
拆成两层目录。``registered_files_in`` 也是拿 ``path.stem`` 当 sha256 去查登记表的，
改名等于把这条链路拆掉。

所以做法是加一层**硬链接**：``data/files/by-title/{标题}_{sha8}.pdf`` 与主文件指向
同一份数据（NTFS 同卷不占额外空间），用户打开目录能认出哪篇是哪篇，而内容寻址、
登记表、入库扫描全都不用动。

为什么失败要静默跳过
--------------------
硬链接在 FAT32/exFAT 分区、跨卷、或权限受限时不可用。这只是「多一个可读名字」的
便利功能，不能因为建不出链接就让一次已经成功的下载失败。返回 None 即可，主文件
和登记记录都是好的。
"""
from __future__ import annotations

import os
from pathlib import Path

# Windows 文件名禁用字符，外加全部控制字符
_UNSAFE = frozenset('<>:"/\\|?*') | frozenset(chr(code) for code in range(32))

# Windows 设备名不能做文件名（DOS 遗留），即使带扩展名也会失败
_RESERVED = frozenset(
    {"CON", "PRN", "AUX", "NUL"}
    | {f"COM{i}" for i in range(1, 10)}
    | {f"LPT{i}" for i in range(1, 10)}
)

READABLE_DIRNAME = "by-title"
DEFAULT_MAX_CHARS = 80


def readable_filename(
    title: str | None, sha256: str, *, max_chars: int = DEFAULT_MAX_CHARS
) -> str:
    """``标题_sha8.pdf``。

    尾缀保留哈希前 8 位，用来防两种撞名：不同论文标题相同（预印本与会议版经常
    只差一个副标题被截断掉），以及标题清洗后变成空串。
    """
    cleaned = "".join("_" if ch in _UNSAFE else ch for ch in (title or ""))
    cleaned = " ".join(cleaned.split())  # 折叠换行与连续空格
    cleaned = cleaned.strip(" .")  # Windows 不接受结尾的点和空格
    if not cleaned:
        cleaned = "untitled"
    if cleaned.split(".")[0].strip().upper() in _RESERVED:
        cleaned = f"_{cleaned}"
    stem = cleaned[:max_chars].rstrip(" .") or "untitled"
    return f"{stem}_{sha256[:8]}.pdf"


def ensure_readable_link(
    save_dir: Path | str,
    sha256: str,
    title: str | None,
    *,
    max_chars: int = DEFAULT_MAX_CHARS,
) -> Path | None:
    """给 ``save_dir/{sha256}.pdf`` 建一个可读名字的硬链接。

    幂等：目标已存在就直接返回（可能是上一轮建的，也可能标题没变）。
    返回 None 表示没建成（源文件不在、或文件系统不支持硬链接），调用方忽略即可。
    """
    source = Path(save_dir) / f"{sha256}.pdf"
    if not source.is_file():
        return None

    target_dir = Path(save_dir) / READABLE_DIRNAME
    try:
        target_dir.mkdir(parents=True, exist_ok=True)
    except OSError:
        return None

    target = target_dir / readable_filename(title, sha256, max_chars=max_chars)
    if target.exists():
        return target

    try:
        os.link(source, target)
    except OSError:
        # 跨卷 / FAT32 / 权限不足：退化成「没有可读名」，但主文件是好的。
        # 不复制——复制会让磁盘上出现两份同内容文件，之后改一份另一份不同步。
        return None
    return target


def backfill_readable_links(
    save_dir: Path | str, entries: list[tuple[str, str | None]]
) -> tuple[int, int]:
    """给已存在的 PDF 补可读名，用于 ``--relink-titles``。

    ``entries`` 是 ``(sha256, title)``。返回 ``(建成数, 跳过数)``——跳过包含
    源文件不在、标题为空、链接失败三种情况，不必区分：它们的结果都是「没有可读名」。
    """
    linked = 0
    skipped = 0
    for sha256, title in entries:
        if not sha256:
            skipped += 1
            continue
        if ensure_readable_link(save_dir, sha256, title) is None:
            skipped += 1
        else:
            linked += 1
    return linked, skipped
