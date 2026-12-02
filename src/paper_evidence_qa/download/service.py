"""下载编排服务（M3-3）。compliance -> fetch -> DownloadRecord。"""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

from paper_evidence_qa.download.compliance import decide
from paper_evidence_qa.download.errors import DownloadError
from paper_evidence_qa.download.fetcher import Fetcher
from paper_evidence_qa.ids import random_id
from paper_evidence_qa.schemas.common import ErrorCode
from paper_evidence_qa.schemas.domain import DownloadRecord, DownloadStatus
from paper_evidence_qa.sources.base import SourceCandidate


class DownloadService:
    def __init__(self, *, http, save_dir: Path | str | None = None) -> None:
        # 测试里传进来的是 FakeBinaryClient，真实环境传 httpx.Client()
        self._fetcher = Fetcher(http)
        self._save_dir = Path(save_dir) if save_dir is not None else None

    def download_candidate(self, candidate: SourceCandidate) -> DownloadRecord:
        paper = candidate.paper
        decision = decide(
            oa_status=paper.oa_status,
            license_value=candidate.license,
            oa_url=paper.oa_url,
        )

        if not decision.allowed:
            return DownloadRecord(
                download_id=random_id("dl"),
                paper_id=paper.paper_id,
                url=paper.oa_url,  # 此时 oa_url 可能为 None！见下方提醒
                status=DownloadStatus.SKIPPED_NOT_OPEN_ACCESS,
                checked_at=datetime.now(timezone.utc),
                failure_reason=decision.reason,  # 合规理由是审计证据
            )
        try:
            data, digest = self._fetcher.fetch(paper.oa_url)
        except DownloadError as exc:
            status = (DownloadStatus.REJECTED_FILE_TYPE
                      if exc.code is ErrorCode.UNSUPPORTED_FILE_TYPE
                      else DownloadStatus.FAILED)
            return DownloadRecord(
                download_id=random_id("dl"),
                paper_id=paper.paper_id,
                url=paper.oa_url,
                status=status,
                checked_at=datetime.now(timezone.utc),
                failure_reason=exc.message,  # fetcher 的错误信息进审计
            )

        if self._save_dir is not None:
            # 落盘失败（磁盘满、权限不足）会抛 OSError 向上传播——明确报错，不静默吞掉
            self._save_dir.mkdir(parents=True, exist_ok=True)
            (self._save_dir / f"{digest}.pdf").write_bytes(data)

        return DownloadRecord(
            download_id=random_id("dl"),
            paper_id=paper.paper_id,
            url=paper.oa_url,
            status=DownloadStatus.DOWNLOADED,
            checked_at=datetime.now(timezone.utc),
            file_type="pdf",
            file_size_bytes=len(data),
            sha256=digest,
        )


