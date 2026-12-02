"""下载记录 SQLite 存储测试（M3-4）。

下载记录是合规下载的审计证据：谁（URL）、何时、多大、什么许可证、
落到哪个路径、SHA256 多少，必须逐字段可查、可追溯。
全程使用临时库文件，不碰真实数据目录，零网络。
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import pytest

from paper_evidence_qa.schemas import DownloadRecord, DownloadStatus
from paper_evidence_qa.storage.download_store import DownloadStore
from paper_evidence_qa.storage.kb_store import KBStore

NOW = datetime(2026, 11, 30, 12, 0, 0, tzinfo=timezone.utc)
SHA = "a" * 64  # 合法 Sha256：64 位小写十六进制
PAPER_ID = "ppr_0000000000000001"


def make_record(**overrides):
    """构造一条合法 DownloadRecord，成功态默认字段齐全。"""
    data = {
        "download_id": "dl_0000000000000001",
        "paper_id": PAPER_ID,
        "url": "https://arxiv.org/pdf/2401.00001",
        "status": DownloadStatus.DOWNLOADED,
        "checked_at": NOW,
        "file_type": "pdf",
        "file_size_bytes": 1024,
        "sha256": SHA,
    }
    data.update(overrides)
    return DownloadRecord(**data)


def test_save_then_load_roundtrip(tmp_path: Path) -> None:
    """写入再读回：DownloadRecord 逐字段相等，local_path / license 不丢。"""
    store = DownloadStore(tmp_path / "kb.sqlite3")
    record = make_record()
    store.save(record, paper_id=PAPER_ID, license="cc-by", local_path="/data/paper.pdf")

    loaded = store.get("dl_0000000000000001")

    assert loaded is not None
    assert loaded["url"] == record.url
    assert loaded["status"] == DownloadStatus.DOWNLOADED.value
    assert loaded["sha256"] == SHA
    assert loaded["file_size_bytes"] == 1024
    assert loaded["file_type"] == "pdf"
    assert loaded["license"] == "cc-by"
    assert loaded["local_path"] == "/data/paper.pdf"
    assert loaded["paper_id"] == PAPER_ID
    store.close()


def test_save_skipped_record_with_reason(tmp_path: Path) -> None:
    """跳过记录也能落库，failure_reason 可查。"""
    store = DownloadStore(tmp_path / "kb.sqlite3")
    record = make_record(
        download_id="dl_0000000000000002",
        status=DownloadStatus.SKIPPED_NOT_OPEN_ACCESS,
        file_type=None, file_size_bytes=None, sha256=None,
        failure_reason="OA 状态为 unknown，未确认开放，不下载",
    )
    store.save(record, paper_id=PAPER_ID, license=None, local_path=None)

    loaded = store.get("dl_0000000000000002")
    assert loaded["status"] == DownloadStatus.SKIPPED_NOT_OPEN_ACCESS.value
    assert loaded["failure_reason"] == "OA 状态为 unknown，未确认开放，不下载"
    assert loaded["sha256"] is None
    store.close()


def test_duplicate_save_is_idempotent(tmp_path: Path) -> None:
    """同一 download_id 写两次（INSERT OR REPLACE）：行数不变，内容更新。"""
    store = DownloadStore(tmp_path / "kb.sqlite3")
    first = make_record(file_size_bytes=100)
    store.save(first, paper_id=PAPER_ID, license="cc-by", local_path=None)

    updated = make_record(file_size_bytes=200)
    store.save(updated, paper_id=PAPER_ID, license="cc-by", local_path=None)

    rows = store.list_all()
    assert len([r for r in rows if r["download_id"] == "dl_0000000000000001"]) == 1
    assert store.get("dl_0000000000000001")["file_size_bytes"] == 200
    store.close()


def test_data_survives_reopen(tmp_path: Path) -> None:
    """数据库关闭重开后仍能读回——持久化真实生效，不是内存态。"""
    db = tmp_path / "kb.sqlite3"
    store = DownloadStore(db)
    store.save(make_record(), paper_id=PAPER_ID, license="cc-by", local_path="/data/p.pdf")
    store.close()

    reopened = DownloadStore(db)
    loaded = reopened.get("dl_0000000000000001")
    assert loaded is not None
    assert loaded["sha256"] == SHA
    reopened.close()


def test_coexists_with_kb_store_in_same_db(tmp_path: Path) -> None:
    """下载表与 M5 知识库三表共用同一个库文件，互不破坏。"""
    db = tmp_path / "kb.sqlite3"
    kb = KBStore(db)           # M5 先建三表
    dl = DownloadStore(db)     # M3 再建下载表（同一文件）
    dl.save(make_record(), paper_id=PAPER_ID, license="cc-by", local_path=None)

    assert dl.get("dl_0000000000000001") is not None
    assert kb.list_papers() == []  # M5 的表仍在、可读，未被建表动作破坏
    kb.close()
    dl.close()


def test_list_by_paper_id(tmp_path: Path) -> None:
    """按 paper_id 查全部记录：一篇论文可有多条历史下载记录。"""
    store = DownloadStore(tmp_path / "kb.sqlite3")
    store.save(make_record(download_id="dl_0000000000000001"), paper_id=PAPER_ID,
               license="cc-by", local_path=None)
    store.save(make_record(download_id="dl_0000000000000002"), paper_id=PAPER_ID,
               license="cc-by", local_path=None)
    store.save(make_record(download_id="dl_0000000000000003"),
               paper_id="ppr_0000000000000009", license="cc-by", local_path=None)

    mine = store.list_by_paper(PAPER_ID)
    assert len(mine) == 2
    assert {r["download_id"] for r in mine} == {
        "dl_0000000000000001", "dl_0000000000000002"
    }
    store.close()
