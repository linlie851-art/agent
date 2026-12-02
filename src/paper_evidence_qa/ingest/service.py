
from __future__ import annotations

import hashlib
from datetime import UTC, datetime
from pathlib import Path

from paper_evidence_qa.ingest.chunker import chunk_document
from paper_evidence_qa.ingest.errors import IngestError
from paper_evidence_qa.ingest.models import (
    IngestOptions,
    IngestRequest,
    IngestResult,
    PaperIngestFailure,
    PaperIngestResult,
    ParsedDocument,
    ParsedPage,
)
from paper_evidence_qa.ids import deterministic_id
from paper_evidence_qa.schemas.common import ErrorCode
from paper_evidence_qa.schemas.domain import Chunk, KBVersion

CHUNK_STRATEGY = "fixed-v1"


class IngestService:

    def __init__(self, parser) -> None:  # noqa: ANN001 — 协议注入，保持宽松
        self._parser = parser

    def process(self, request: IngestRequest) -> IngestResult:
        papers: list[PaperIngestResult] = []
        failures: list[PaperIngestFailure] = []
        chunks: list[Chunk] = []
        parser_name = ""
        parser_version = ""

        # 外部 paper_id 的 key 做路径归一化：调用方可能给相对路径，服务手里是绝对路径。
        # 不归一化会静默退回哈希 ID——不报错，最难排查。
        external_ids = {
            Path(key).expanduser().resolve(): value
            for key, value in request.paper_ids.items()
        }

        for source_path in request.files:
            outcome = self._ingest_one(
                source_path,
                request.options,
                external_ids.get(source_path.expanduser().resolve()),
            )
            if isinstance(outcome, PaperIngestFailure):
                failures.append(outcome)
                continue
            papers.append(outcome["summary"])
            chunks.extend(outcome["chunks"])
            parser_name = parser_name or outcome["parser_name"]
            parser_version = parser_version or outcome["parser_version"]

        if not papers:
            last = failures[-1] if failures else None
            raise IngestError(
                last.code if last else ErrorCode.INDEX_FAILED,
                "全部文件入库失败" if last else "无文件可入库",
                {"failure_count": len(failures)},
            )

        # kb_version 确定性派生：同文件集 + 同参数 + 同解析器 = 同版本号，
        # 重复入库天然幂等（与"检索结果绑定版本、可复现"的承诺一致）
        kb_id = deterministic_id(
            "kb",
            CHUNK_STRATEGY,
            str(request.options.chunk_size),
            str(request.options.chunk_overlap),
            parser_name,
            parser_version,
            *sorted(p.source_file_sha256 for p in papers),
        )
        for chunk in chunks:
            chunk.kb_version = kb_id
        kb = KBVersion(
            kb_version=kb_id,
            built_at=datetime.now(UTC),
            paper_count=len(papers),
            chunk_count=len(chunks),
            parser_name=parser_name or "unknown",
            parser_version=parser_version or "0",
            chunk_strategy=CHUNK_STRATEGY,
            chunk_size=request.options.chunk_size,
            chunk_overlap=request.options.chunk_overlap,
        )
        return IngestResult(papers=papers, failures=failures, chunks=chunks, kb_version=kb)

    def _ingest_one(
        self,
        source_path: Path,
        options: IngestOptions,
        external_paper_id: str | None = None,
    ) -> dict | PaperIngestFailure:
        path = str(source_path)
        if not source_path.exists():
            return PaperIngestFailure(
                source_path=path, code=ErrorCode.FILE_NOT_FOUND, message="文件不存在"
            )
        if source_path.suffix.lower() != ".pdf":
            return PaperIngestFailure(
                source_path=path,
                code=ErrorCode.UNSUPPORTED_FILE_TYPE,
                message="只处理文本层 PDF",
            )

        data = source_path.read_bytes()
        digest = hashlib.sha256(data).hexdigest()

        try:
            page_blocks, parser_name, parser_version = self._parser.parse(source_path)
            parsed = ParsedDocument(
                pages=[
                    ParsedPage(page_no=i + 1, text="\n".join(blocks), section_path=[])
                    for i, blocks in enumerate(page_blocks)
                ],
                parser_name=parser_name,
                parser_version=parser_version,
                source_file_sha256=digest,
            )
            drafts = chunk_document(parsed, options)
        except IngestError as error:
            return PaperIngestFailure(
                source_path=path, code=error.code, message=error.message, details=error.details
            )

        # 外部（M4 合并后的）ID 优先：它承载 DOI/arXiv 层面的同一性，
        # 跨 PDF 版本保持一致；缺失时才退回内容哈希（M5 单独使用时走这条）。
        paper_id = external_paper_id or deterministic_id("ppr", digest)
        signature = f"{CHUNK_STRATEGY}:{options.chunk_size}:{options.chunk_overlap}"
        built = [
            Chunk(
                chunk_id=deterministic_id("chk", digest, signature, str(index)),
                paper_id=paper_id,
                kb_version="kb_placeholder",
                chunk_index=index,
                text=draft.text,
                locator={
                    "page_from": draft.page_from,
                    "page_to": draft.page_to,
                },
                char_start=draft.char_start,
                char_end=draft.char_end,
                source_file_sha256=digest,
            )
            for index, draft in enumerate(drafts)
        ]
        summary = PaperIngestResult(
            paper_id=paper_id,
            source_path=path,
            source_file_sha256=digest,
            page_count=len(parsed.pages),
            chunk_count=len(built),
        )
        return {
            "summary": summary,
            "chunks": built,
            "parser_name": parser_name,
            "parser_version": parser_version,
        }
