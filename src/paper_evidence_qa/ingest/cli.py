"""入库命令行入口（M5 演示与日常验证用）。

用法：
    python -m paper_evidence_qa.ingest.cli <pdf路径...> [--chunk-size N] [--chunk-overlap N]

输出每篇论文的分块摘要与每个 chunk 的页码定位，便于人工核对
"页码可回溯"这一验收要求。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from paper_evidence_qa.ingest.errors import IngestError
from paper_evidence_qa.ingest.models import IngestOptions, IngestRequest
from paper_evidence_qa.ingest.pypdf_parser import PypdfParser
from paper_evidence_qa.ingest.service import IngestService


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="本地 PDF 入库（解析 + 固定长度分块）")
    parser.add_argument("files", nargs="*", type=Path, help="PDF 文件路径")
    parser.add_argument("--chunk-size", type=int, default=1200)
    parser.add_argument("--chunk-overlap", type=int, default=150)
    parser.add_argument(
        "--parser", choices=("pypdf", "docling"), default="pypdf",
        help="解析器：pypdf 轻量文本层（默认）；docling 复杂版式（首次运行需下载模型）",
    )
    parser.add_argument(
        "--db", type=Path, default=None,
        help="SQLite 数据库路径；提供则把入库结果落库（幂等，可重复执行）",
    )
    parser.add_argument(
        "--skip-metadata", action="store_true",
        help="不提取论文元数据（标题/作者/年份）。默认提取并写入身份索引表",
    )
    parser.add_argument(
        "--metadata-only", action="store_true",
        help="只给库里已有论文补录元数据，不解析 PDF、不重新入库",
    )
    args = parser.parse_args(argv)

    if args.metadata_only:
        if args.db is None:
            print("[失败] --metadata-only 需要同时指定 --db", file=sys.stderr)
            return 1
        return _backfill_metadata(args.db)

    if not args.files:
        parser.error("需要至少一个 PDF 文件路径（或使用 --metadata-only）")

    if args.parser == "docling":
        from paper_evidence_qa.ingest.docling_parser import DoclingParser

        parser_impl = DoclingParser()
    else:
        parser_impl = PypdfParser()

    service = IngestService(parser=parser_impl)
    request = IngestRequest(
        files=args.files,
        options=IngestOptions(chunk_size=args.chunk_size, chunk_overlap=args.chunk_overlap),
    )
    try:
        result = service.process(request)
    except IngestError as error:
        print(f"[失败] {error.code.value}: {error.message}", file=sys.stderr)
        return 1

    kb = result.kb_version
    print(f"知识库版本 {kb.kb_version}  策略={kb.chunk_strategy}  "
          f"chunk_size={kb.chunk_size}  overlap={kb.chunk_overlap}")
    for paper in result.papers:
        print(f"\n[{paper.source_path}]")
        print(f"  paper_id={paper.paper_id}  页数={paper.page_count}  分块数={paper.chunk_count}")
    for failure in result.failures:
        print(f"\n[失败] {failure.source_path}: {failure.code.value} {failure.message}")
    print("\n分块明细（chunk_id | 页码 | 偏移 | 首行文本）：")
    for chunk in result.chunks:
        locator = chunk.locator
        first_line = chunk.text.strip().splitlines()[0][:40] if chunk.text.strip() else ""
        print(f"  {chunk.chunk_id} | p{locator.page_from}-{locator.page_to} "
              f"| {chunk.char_start}-{chunk.char_end} | {first_line}")
    if args.db is not None:
        from paper_evidence_qa.ingest.metadata import extract_metadata
        from paper_evidence_qa.storage.identity_store import IdentityStore
        from paper_evidence_qa.storage.kb_store import KBStore

        store = KBStore(args.db)
        store.save_ingest(result)
        store.close()
        print(f"\n已落库 → {args.db}（知识库版本 {kb.kb_version}）")

        if args.skip_metadata:
            return 0

        # 元数据写进身份索引表，与 papers/chunks 共用同一个库文件。
        # 提取失败（PDF 元数据为空、首行是页眉）只是少几行信息，不影响入库结果。
        identity = IdentityStore(args.db)
        try:
            print("\n论文元数据（引用展示用）：")
            for paper in result.papers:
                meta = extract_metadata(paper.source_path)
                if meta.is_empty():
                    print(f"  {paper.paper_id}  <未提取到元数据>")
                    continue
                identity.save_metadata(
                    paper.paper_id,
                    title=meta.title,
                    authors=meta.authors,
                    year=meta.year,
                    doi=meta.doi,
                    arxiv_id=meta.arxiv_id,
                )
                authors = "、".join(meta.authors) if meta.authors else "作者未提取"
                print(f"  {paper.paper_id}  {meta.title or '<标题未提取>'}")
                print(f"      {authors}  {meta.year or '年份未提取'}")
        finally:
            identity.close()
    return 0


def _backfill_metadata(db: Path) -> int:
    """给库里已有论文补录元数据，不重新解析 PDF。

    为什么不走正常入库流程：重复入库会生成新的 ``kb_version``，而向量表还挂在
    旧版本上，等于凭空多出一个没有任何向量的版本，检索层会直接查不到东西。
    补录只写身份索引表，与 ``chunks`` / ``chunk_embeddings`` 无关，可以反复跑。
    """
    from paper_evidence_qa.ingest.metadata import extract_metadata
    from paper_evidence_qa.storage.identity_store import IdentityStore
    from paper_evidence_qa.storage.kb_store import KBStore

    kb = KBStore(db)
    try:
        papers = kb.list_papers()
    finally:
        kb.close()

    if not papers:
        print(f"库里没有论文记录：{db}")
        return 0

    print(f"补录元数据 → {db}（共 {len(papers)} 篇）")
    filled = 0
    identity = IdentityStore(db)
    try:
        for paper in papers:
            paper_id = paper["paper_id"]
            path = paper.get("latest_source_path") or ""
            if not path or not Path(path).is_file():
                print(f"  {paper_id}  <源文件不存在：{path or '(空)'}>")
                continue

            meta = extract_metadata(path)
            if meta.is_empty():
                print(f"  {paper_id}  <未提取到任何字段>")
                continue

            identity.save_metadata(
                paper_id,
                title=meta.title,
                authors=meta.authors,
                year=meta.year,
                doi=meta.doi,
                arxiv_id=meta.arxiv_id,
            )
            filled += 1
            print(f"  {paper_id}  {meta.title or '<标题未提取>'}")
            print(
                f"      {'、'.join(meta.authors) if meta.authors else '作者未提取'}"
                f"  {meta.year if meta.year is not None else '年份未提取'}"
            )
    finally:
        identity.close()

    print(f"\n完成：{filled}/{len(papers)} 篇写入元数据")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
