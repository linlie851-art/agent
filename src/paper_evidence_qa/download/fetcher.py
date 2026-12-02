"""下载执行器（M3-2）。带大小上限、%PDF 魔数校验、SHA256。

与 compliance.py 的分工：compliance 管"该不该下"（法律层面，下载前），
本模块管"下到的文件是不是好的"（技术层面，下载后）。任何失败抛
DownloadError（错误码明确、详情可定位），不静默截断、不落损坏文件。
"""

from __future__ import annotations

import hashlib

from paper_evidence_qa.download.errors import DownloadError
from paper_evidence_qa.schemas.common import ErrorCode

# 冻结常量（v1）：上限超限报错，不静默截断。
MAX_FILE_SIZE_BYTES = 50 * 1024 * 1024  # 50MB，单文件上限
DOWNLOAD_TIMEOUT_SECONDS = 30.0  # 真实客户端（httpx）构造时的超时参数
PDF_MAGIC = b"%PDF"  # PDF 文件头 4 字节；字节与字符串不可混比


class Fetcher:

    def __init__(self, http) -> None:
        self._http = http

    def fetch(self, url: str) -> tuple[bytes, str]:

        response = self._http.get(url)

        if response.status_code != 200:
            raise DownloadError(
                ErrorCode.DOWNLOAD_FAILED,
                f"下载失败，HTTP {response.status_code}",
                {"url": url},
            )

        data = response.content
        if len(data) > MAX_FILE_SIZE_BYTES:
            raise DownloadError(
                ErrorCode.DOWNLOAD_FAILED,
                f"文件 {len(data)} 字节，超过上限 {MAX_FILE_SIZE_BYTES}，不截断不落盘",
                {"url": url},
            )

        if not data.startswith(PDF_MAGIC):
            raise DownloadError(
                ErrorCode.UNSUPPORTED_FILE_TYPE,
                "下载内容不是 PDF（缺少 %PDF 魔数）",
                {"url": url},
            )

        digest = hashlib.sha256(data).hexdigest()
        return data, digest
