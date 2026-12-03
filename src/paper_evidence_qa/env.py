"""``.env`` 读取（入口层）。

只在**命令入口**调用，核心模块仍然只认环境变量——这条边界是 M8 定的：
``resolve_api_key`` 不许去翻文件，因为它可能在一次跑批里被调用几百次，
翻文件既慢又让"密钥从哪来"变得不可解释。

为什么需要它：用户把密钥写进项目根的 ``.env``（已被 .gitignore 忽略），
但 ``$env:`` 设的变量只属于那个终端会话，子进程继承不到。结果就是
"明明配好了却读不到"，每次跑都要手动 export 一遍。

不引 ``python-dotenv``：需求只有"读 KEY=VALUE"，三十行够了，少一个依赖。
"""

from __future__ import annotations

import os
from pathlib import Path

DEFAULT_DOTENV = ".env"


def load_dotenv(
    path: Path | str = DEFAULT_DOTENV, *, override: bool = False
) -> dict[str, str]:
    """把 ``.env`` 里的键值注入 ``os.environ``，返回**实际注入**的那些。

    ``override=False`` 时已存在的环境变量优先——线上或 CI 里注入的密钥
    不该被一个本地文件悄悄顶掉。

    文件不存在、编码错误、格式怪异都当"没有"处理：入口层不该因为一个
    可选配置文件没写好就整个跑不起来。
    """
    file = Path(path)
    if not file.is_file():
        return {}

    try:
        content = file.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return {}

    injected: dict[str, str] = {}
    for raw in content.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].lstrip()
        if "=" not in line:
            continue

        key, _, value = line.partition("=")
        key = key.strip()
        if not key:
            continue

        value = _unquote(value.strip())
        if not override and key in os.environ:
            continue

        os.environ[key] = value
        injected[key] = value

    return injected


def _unquote(value: str) -> str:
    """去掉成对的引号。只去成对的——``sk-"abc`` 这种保留原样更安全。"""
    if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
        return value[1:-1]
    return value


__all__ = ["DEFAULT_DOTENV", "load_dotenv"]
