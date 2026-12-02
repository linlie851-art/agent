from __future__ import annotations

from paper_evidence_qa.schemas.common import ErrorCode


class DownloadError(Exception):
    """入库链路（解析/分块/编排）的确定性失败。"""

    def __init__(self, code: ErrorCode, message: str, details: dict | None = None) -> None:
        self.code = code
        self.message = message
        self.details = details or {}
        super().__init__(message)