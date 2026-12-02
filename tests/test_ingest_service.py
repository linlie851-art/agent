"""入库编排 IngestService 测试（M5）。

用假 Parser（协议注入）离线验证编排行为：
成功组装、失败隔离、确定性 chunk_id、KBVersion 参数回填。
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest
from pydantic import ValidationError

from paper_evidence_qa.ids import deterministic_id
from paper_evidence_qa.ingest.errors import IngestError
from paper_evidence_qa.ingest.models import IngestOptions, IngestRequest
from paper_evidence_qa.ingest.parser import Parser
from paper_evidence_qa.ingest.service import IngestService
from paper_evidence_qa.schemas.common import ErrorCode


class FakeParser:
    """假 Parser：按文件名返回固定解析结果；fail_names 中的文件抛解析错误。"""

    def __init__(
        self,
        pages_by_name: dict[str, list[list[str]]],
        fail_names: set[str] | None = None,
    ) -> None:
        self._pages_by_name = pages_by_name
        self._fail_names = fail_names or set()
        self.calls: list[Path] = []

    def parse(self, path: Path) -> tuple[list[list[str]], str, str]:
        self.calls.append(path)
        if path.name in self._fail_names:
            raise IngestError(
                ErrorCode.PARSE_FAILED, "无可提取文本", {"file": path.name}
            )
        pages = self._pages_by_name.get(path.name, ["第1段内容 " * 20])
        return pages, "fake", "0.1"


class BrokenParser:
    """始终抛解析错误的假 Parser，用于失败路径。"""

    def parse(self, path: Path) -> tuple[list[list[str]], str, str]:
        raise IngestError(
            ErrorCode.PARSE_FAILED, "无可提取文本", {"file": path.name}
        )


def _request(
    names: list[str], tmp_path: Path, paper_ids: dict[str, str] | None = None
) -> IngestRequest:
    return IngestRequest(
        files=[tmp_path / name for name in names],
        options=IngestOptions(chunk_size=200, chunk_overlap=50),
        paper_ids=paper_ids or {},
    )


def _touch(tmp_path: Path, name: str) -> Path:
    path = tmp_path / name
    path.write_bytes(b"%PDF-1.4 fake")
    return path


class TestSuccess:
    def test_ingest_produces_chunks_and_kb_version(self, tmp_path: Path) -> None:
        _touch(tmp_path, "a.pdf")
        service = IngestService(parser=FakeParser({"a.pdf": [["第一页 " * 30], ["第二页 " * 30]]}))
        result = service.process(_request(["a.pdf"], tmp_path))

        assert len(result.papers) == 1
        assert result.failures == []
        paper = result.papers[0]
        assert paper.chunk_count > 0
        assert result.kb_version.paper_count == 1
        assert result.kb_version.chunk_count == paper.chunk_count
        assert result.kb_version.chunk_strategy == "fixed-v1"
        assert result.kb_version.chunk_size == 200
        assert result.kb_version.chunk_overlap == 50

    def test_chunk_ids_deterministic_across_reingest(self, tmp_path: Path) -> None:
        _touch(tmp_path, "a.pdf")
        parser = FakeParser({"a.pdf": [["内容 " * 40]]})
        first = IngestService(parser=parser).process(_request(["a.pdf"], tmp_path))
        second = IngestService(parser=parser).process(_request(["a.pdf"], tmp_path))

        ids_first = {c.chunk_id for c in first.chunks}
        ids_second = {c.chunk_id for c in second.chunks}
        assert ids_first == ids_second
        assert len(ids_first) == len(first.chunks)

    def test_chunks_carry_locator_and_sha(self, tmp_path: Path) -> None:
        _touch(tmp_path, "a.pdf")
        service = IngestService(parser=FakeParser({"a.pdf": [["正文 " * 40]]}))
        result = service.process(_request(["a.pdf"], tmp_path))
        for chunk in result.chunks:
            assert chunk.locator.page_from is not None
            assert chunk.source_file_sha256 == result.papers[0].source_file_sha256
            assert chunk.paper_id == result.papers[0].paper_id


class TestFailureIsolation:
    def test_missing_file_isolated_as_failure(self, tmp_path: Path) -> None:
        _touch(tmp_path, "a.pdf")
        service = IngestService(parser=FakeParser({}))
        result = service.process(_request(["a.pdf", "missing.pdf"], tmp_path))

        assert len(result.papers) == 1
        assert len(result.failures) == 1
        assert result.failures[0].code is ErrorCode.FILE_NOT_FOUND

    def test_non_pdf_extension_rejected(self, tmp_path: Path) -> None:
        _touch(tmp_path, "a.pdf")
        _touch(tmp_path, "notes.txt")
        service = IngestService(parser=FakeParser({}))
        result = service.process(_request(["a.pdf", "notes.txt"], tmp_path))
        assert len(result.papers) == 1
        assert result.failures[0].code is ErrorCode.UNSUPPORTED_FILE_TYPE

    def test_parser_error_isolated_as_failure(self, tmp_path: Path) -> None:
        _touch(tmp_path, "a.pdf")
        _touch(tmp_path, "scan.pdf")
        service = IngestService(parser=FakeParser({}, fail_names={"scan.pdf"}))
        result = service.process(_request(["a.pdf", "scan.pdf"], tmp_path))
        assert len(result.papers) == 1
        assert result.failures[0].code is ErrorCode.PARSE_FAILED

    def test_all_files_failed_raises(self, tmp_path: Path) -> None:
        service = IngestService(parser=FakeParser({}))
        with pytest.raises(IngestError) as exc_info:
            service.process(_request(["missing.pdf"], tmp_path))
        assert exc_info.value.code is ErrorCode.FILE_NOT_FOUND


class TestExternalPaperId:
    """外部 paper_id 注入（M4 接线）。

    M5 自己只能按 PDF 的 sha256 派生 ID，但"这篇论文是谁"只有检索层知道
    （DOI / arXiv ID）。同一篇论文的两个 PDF 版本内容不同、哈希不同，
    各自派生会让库里出现两条论文记录——所以 ID 的权威来源必须是 M4。
    """

    def test_external_id_is_used_for_paper_and_chunks(self, tmp_path: Path) -> None:
        _touch(tmp_path, "a.pdf")
        paper_id = "ppr_0123456789abcdef"
        service = IngestService(parser=FakeParser({}))

        result = service.process(
            _request(["a.pdf"], tmp_path, paper_ids={str(tmp_path / "a.pdf"): paper_id})
        )

        assert result.papers[0].paper_id == paper_id
        assert all(chunk.paper_id == paper_id for chunk in result.chunks)

    def test_external_id_matches_regardless_of_path_spelling(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """调用方用相对路径做 key、服务收到绝对路径时也要能对上。

        同一个文件在不同层被写成 ``data/files/x.pdf`` 与 ``E:\\...\\x.pdf`` 是常态。
        若按字符串原样比对，会**静默**退回哈希 ID——不报错、最难排查。
        """
        _touch(tmp_path, "a.pdf")
        monkeypatch.chdir(tmp_path)
        paper_id = "ppr_0123456789abcdef"
        service = IngestService(parser=FakeParser({}))

        request = IngestRequest(
            files=[tmp_path / "a.pdf"],  # 绝对路径
            options=IngestOptions(chunk_size=200, chunk_overlap=50),
            paper_ids={"a.pdf": paper_id},  # 相对路径
        )

        assert service.process(request).papers[0].paper_id == paper_id

    def test_without_external_id_falls_back_to_pdf_digest(self, tmp_path: Path) -> None:
        """不传外部 ID 时保持原行为：PDF 内容哈希派生。M5 单独使用时不受影响。"""
        _touch(tmp_path, "a.pdf")
        service = IngestService(parser=FakeParser({}))

        result = service.process(_request(["a.pdf"], tmp_path))

        digest = hashlib.sha256((tmp_path / "a.pdf").read_bytes()).hexdigest()
        assert result.papers[0].paper_id == deterministic_id("ppr", digest)

    def test_malformed_external_id_is_rejected_at_contract_level(self, tmp_path: Path) -> None:
        """非法 ID 在构造请求时就报错，不要等到落库才发现主键格式不对。"""
        with pytest.raises(ValidationError) as exc_info:
            IngestRequest(
                files=[tmp_path / "a.pdf"],
                options=IngestOptions(),
                paper_ids={"a.pdf": "paper-1"},
            )

        # 断言失败原因确实是"格式不符"，而不是被别的字段校验顺带拦下
        assert exc_info.value.errors()[0]["type"] == "string_pattern_mismatch"
