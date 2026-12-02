"""下载命令行入口（M3-5 演示与验收用）。

用法：python -m paper_evidence_qa.download.cli <url> [--license cc-by] [--db kb.sqlite3]
注意：本入口不负责判定 OA（那是 M2 检索层的事），调用方需自行确认链接合法。
"""
from __future__ import annotations

import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path

import httpx

from paper_evidence_qa.download.service import DownloadService
from paper_evidence_qa.ids import random_id
from paper_evidence_qa.schemas.domain import (
    DownloadStatus, OAStatus, PaperRecord, SourceName,
)
from paper_evidence_qa.sources.base import SourceCandidate

USER_AGENT = "paper-evidence-qa/0.5 (research; contact: local)"


def _make_candidate(url: str, license_value: str | None) -> SourceCandidate:
    """CLI 没有上游元数据，只造一个最小合法的 M2 候选。"""
    now = datetime.now(timezone.utc)          # 必须带时区，否则 UtcDatetime 校验器拒绝
    paper = PaperRecord(
        paper_id=random_id("ppr"),            # 格式为 ppr_xxx，合规
        title=f"CLI 下载：{url}",              # 无元数据，用 URL 占位
        sources=[SourceName.ARXIV],           # 必填且至少 1 个
        oa_status=OAStatus.OPEN,              # OPEN 必须配 oa_url（契约铁律）
        oa_url=url,
        first_seen_at=now,
        last_refreshed_at=now,
    )
    return SourceCandidate(paper=paper, license=license_value)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="下载单篇开放获取 PDF（M3 演示入口）")
    parser.add_argument("url", help="已确认 OA 的 PDF 直链")
    parser.add_argument("--license", default="cc-by", help="许可证代号（默认 cc-by）")
    parser.add_argument("--db", type=Path, default=None, help="SQLite 路径；提供则落库")
    parser.add_argument(
        "--save-dir", type=Path, default=Path("data/files"),
        help="PDF 保存目录（默认 data/files；文件名用 sha256， 内容寻址天然去重）",
    )
    args = parser.parse_args(argv)

    # httpx.Response 天生有 .status_code 和 .content，正好满足 Fetcher 的鸭子类型
    with httpx.Client(timeout=30.0, follow_redirects=True, headers={"User-Agent": USER_AGENT}) as client:
        service = DownloadService(http=client, save_dir=args.save_dir)
        record = service.download_candidate(_make_candidate(args.url, args.license))

    print(f"download_id={record.download_id}  status={record.status.value}")
    print(f"url={record.url}")
    if record.sha256:
        print(f"sha256={record.sha256}  size={record.file_size_bytes} bytes")
    if record.failure_reason:
        print(f"原因：{record.failure_reason}", file=sys.stderr)

    if args.db is not None:
        from paper_evidence_qa.storage.download_store import DownloadStore

        # local_path 是存储层扩展列（DownloadRecord 契约没有此字段）；
        # 只有下载成功（有 sha256）才有文件落点，文件名规则与 service 落盘一致
        local_path = str(args.save_dir / f"{record.sha256}.pdf") if record.sha256 else None
        store = DownloadStore(args.db)
        try:
            store.save(record, paper_id=record.paper_id, license=args.license, local_path=local_path)
            message = f"已落库 → {args.db}"
            if local_path:
                message += f"（文件 {local_path}）"
            print(message)
        finally:
            store.close()

    return 0 if record.status is DownloadStatus.DOWNLOADED else 1


if __name__ == "__main__":
    raise SystemExit(main())
