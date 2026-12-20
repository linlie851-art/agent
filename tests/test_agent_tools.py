"""工具注册表的契约。

三个必须守住的不变式：
1. **异常不穿过工具层**。一个工具崩了，模型应该收到一句话然后换个做法，
   而不是整轮对话跟着崩。
2. **序号不能跨检索引用**。快照一换，旧编号必须作废——否则会下错论文
   （2026-12-03 真下错过 4 篇）。
3. **模型只能给语义参数**。它给编号、给检索词；paper_id 和 URL 由代码查。
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from paper_evidence_qa.agent.tools import (
    MAX_DOWNLOAD_PER_CALL,
    Tool,
    ToolArgumentError,
    ToolContext,
    ToolRegistry,
    ToolResult,
    _indices,
    _integer,
    _text,
)
from paper_evidence_qa.discover.service import DiscoveryRun
from paper_evidence_qa.discover.view import BlockerCode, CandidateView
from paper_evidence_qa.generation.chat import ToolCall


def view(index: int, *, title: str = "Chunking", blocker: BlockerCode | None = None) -> CandidateView:
    return CandidateView(
        index=index,
        paper_id=f"ppr_{index:016x}",
        title=title,
        year=2025,
        citation_count=index,
        blocker=blocker,
    )


def run_with(views: list[CandidateView], query: str = "chunk size") -> DiscoveryRun:
    return DiscoveryRun(
        query=query,
        views=views,
        kept=[],
        merged=[],
        families=[],
        paper_ids={},
        resolved_groups={},
        candidate_count=len(views),
    )


def context(tmp_path) -> ToolContext:
    return ToolContext(tmp_path / "kb.sqlite3", notify=lambda message: None)


class TestRegistryIsolation:
    def test_unknown_tool_lists_available_names(self, tmp_path) -> None:
        registry = ToolRegistry([Tool("alpha", "", {"type": "object"}, lambda **kw: ToolResult(True, "ok"))])

        result = registry.execute(ToolCall("c1", "beta", {}))

        assert not result.ok
        assert "alpha" in result.content

    def test_handler_exception_becomes_result(self) -> None:
        def boom(**kwargs):
            raise RuntimeError("磁盘满了")

        registry = ToolRegistry([Tool("boom", "", {"type": "object"}, boom)])

        result = registry.execute(ToolCall("c1", "boom", {}))

        assert not result.ok
        assert "磁盘满了" in result.content
        assert "RuntimeError" in result.content

    def test_bad_json_arguments_reported_without_calling_handler(self) -> None:
        called = []
        registry = ToolRegistry(
            [Tool("t", "", {"type": "object"}, lambda **kw: called.append(kw) or ToolResult(True, "x"))]
        )

        result = registry.execute(
            ToolCall("c1", "t", {}, "{oops", parse_error="参数不是合法 JSON")
        )

        assert not result.ok
        assert called == []

    def test_unexpected_keyword_is_reported_with_schema(self) -> None:
        registry = ToolRegistry(
            [Tool("t", "", {"type": "object", "properties": {"query": {}}}, lambda **kw: ToolResult(True, "x"))]
        )

        result = registry.execute(ToolCall("c1", "t", {"querry": "typo"}))

        assert not result.ok
        assert "query" in result.content

    def test_argument_error_is_prefixed_with_tool_name(self) -> None:
        def handler(**kwargs):
            raise ToolArgumentError("缺少必填参数 query")

        registry = ToolRegistry([Tool("search", "", {"type": "object"}, handler)])

        result = registry.execute(ToolCall("c1", "search", {}))

        assert not result.ok
        assert "search" in result.content and "query" in result.content


class TestArgumentCoercion:
    @pytest.mark.parametrize("raw", ["20", 20.0, 20, " 20 "])
    def test_numbers_as_strings_are_accepted(self, raw) -> None:
        """模型常把 20 写成 "20" 或 20.0，格式差异不该算失败。"""
        assert _integer({"n": raw}, "n", default=5, minimum=1, maximum=50) == 20

    def test_boolean_is_rejected_not_coerced_to_one(self) -> None:
        """``int(True) == 1``：不挡住就会静默变成"只取一条"。"""
        with pytest.raises(ToolArgumentError):
            _integer({"n": True}, "n", default=5, minimum=1, maximum=50)

    def test_out_of_range_is_rejected(self) -> None:
        with pytest.raises(ToolArgumentError):
            _integer({"n": 999}, "n", default=5, minimum=1, maximum=50)

    def test_missing_required_text_is_rejected(self) -> None:
        with pytest.raises(ToolArgumentError):
            _text({}, "query")

    def test_blank_required_text_is_rejected(self) -> None:
        with pytest.raises(ToolArgumentError):
            _text({"query": "   "}, "query")

    def test_optional_text_returns_default(self) -> None:
        assert _text({}, "note", required=False, default="无") == "无"

    @pytest.mark.parametrize(
        ("raw", "expected"),
        [
            ([3, 5], [3, 5]),
            (["3", "5"], [3, 5]),
            ("3,5", [3, 5]),
            ("3-5", [3, 4, 5]),
            ([5, 3], [5, 3]),
        ],
    )
    def test_indices_accept_four_spellings(self, raw, expected) -> None:
        assert _indices({"indices": raw}, count=20) == expected

    def test_duplicate_indices_download_once(self) -> None:
        """同一篇给两遍不该下两遍——白花时间和磁盘。"""
        assert _indices({"indices": [2, 2, 3]}, count=10) == [2, 3]

    def test_out_of_range_indices_name_the_bound(self) -> None:
        with pytest.raises(ToolArgumentError, match="1~3"):
            _indices({"indices": [4]}, count=3)

    def test_indices_required(self) -> None:
        with pytest.raises(ToolArgumentError):
            _indices({}, count=5)


class TestSearchSnapshot:
    """序号只在快照内有效。这条不守住，就会下错论文。"""

    def test_download_without_search_is_refused(self, tmp_path) -> None:
        from paper_evidence_qa.agent.tools import _download

        ctx = context(tmp_path)
        try:
            result = _download(ctx, indices=[1])
        finally:
            ctx.close()

        assert not result.ok
        assert "search_papers" in result.content

    def test_download_over_limit_is_refused_before_any_io(self, tmp_path) -> None:
        from paper_evidence_qa.agent.tools import _download

        ctx = context(tmp_path)
        try:
            ctx.last_run = run_with([view(i) for i in range(1, 30)])
            result = _download(ctx, indices=list(range(1, MAX_DOWNLOAD_PER_CALL + 3)))
        finally:
            ctx.close()

        assert not result.ok
        assert str(MAX_DOWNLOAD_PER_CALL) in result.content

    def test_all_blocked_selection_explains_reasons(self, tmp_path) -> None:
        from paper_evidence_qa.agent.tools import _download

        ctx = context(tmp_path)
        try:
            ctx.last_run = run_with(
                [view(1, blocker=BlockerCode.ALREADY_IN_LIBRARY),
                 view(2, blocker=BlockerCode.LICENSE_NOT_ALLOWED)]
            )
            result = _download(ctx, indices=[1, 2])
        finally:
            ctx.close()

        assert not result.ok
        assert "已在库中" in result.content
        assert "许可证" in result.content

    def test_new_search_replaces_snapshot(self, tmp_path, monkeypatch) -> None:
        """换一次检索，旧编号必须作废——这就是不按序号跨轮引用的机制保证。"""
        from paper_evidence_qa.agent import tools as tools_module

        first = run_with([view(1, title="第一篇")])
        second = run_with([view(1, title="完全不同的第一篇")])

        calls = iter([first, second])
        monkeypatch.setattr(tools_module, "run_discovery", lambda *a, **kw: next(calls))

        ctx = context(tmp_path)
        try:
            tools_module._search(ctx, query="a")
            assert ctx.last_run.views[0].title == "第一篇"
            tools_module._search(ctx, query="b")
            assert ctx.last_run.views[0].title == "完全不同的第一篇"
        finally:
            ctx.close()


class TestSearchOutput:
    """工具返回值就是模型输入。写得太省，模型会回头问一遍，白烧一轮 token。"""

    def test_default_table_lists_only_downloadable(self, tmp_path, monkeypatch) -> None:
        """默认表只留可下载的，且编号从 1 连续——用户看到的数字必须就是下载句柄。"""
        from paper_evidence_qa.agent import tools as tools_module

        views = [
            view(1, title="可下的第一篇"),
            view(4, title="下不了的", blocker=BlockerCode.LICENSE_NOT_ALLOWED),
            view(5, title="可下的第二篇"),
        ]
        monkeypatch.setattr(tools_module, "run_discovery", lambda *a, **kw: run_with(views))

        ctx = context(tmp_path)
        try:
            result = tools_module._search(ctx, query="chunk size")
            shown = list(ctx.last_run.views)
        finally:
            ctx.close()

        body = result.content
        assert "可下的第一篇" in body and "可下的第二篇" in body
        assert "下不了的" not in body
        assert "许可证不在允许清单 1" in body  # 不可下载的压成一行原因分布
        table = [line for line in body.splitlines() if "|" in line]
        assert [line.split("|")[0].strip() for line in table[1:]] == ["1", "2"]
        assert [v.index for v in shown] == [1, 2]
        assert [v.title for v in shown] == ["可下的第一篇", "可下的第二篇"]

    def test_reindex_keeps_views_and_kept_aligned(self) -> None:
        """重编号后，编号 2 必须同时指向第二篇的视图与它自己的原始候选。

        只改 views 不改 kept，``candidates_by_index`` 会拿第 2 个候选的 URL 配
        第 2 个视图的标题——下载下来的是另一篇论文，而且日志看不出异常。
        """
        from paper_evidence_qa.agent.tools import _reindex

        views = [
            view(1, title="A"),
            view(4, title="B", blocker=BlockerCode.MISSING_OA_URL),
            view(5, title="C"),
        ]
        sentinels = [SimpleNamespace(candidate=f"cand-{v.title}") for v in views]
        run = run_with(views)
        run.kept = sentinels

        shown = _reindex(run, include_blocked=False)

        assert [v.index for v in shown.views] == [1, 2]
        assert [v.title for v in shown.views] == ["A", "C"]
        candidates = shown.candidates_by_index
        # 错位的实现会给出 cand-B：编号 2 的标题是 C，URL 却来自 B
        assert candidates[1] == "cand-A"
        assert candidates[2] == "cand-C"

    def test_include_blocked_lists_everything_with_reason(self, tmp_path, monkeypatch) -> None:
        from paper_evidence_qa.agent import tools as tools_module

        target = CandidateView(
            index=2,
            paper_id="ppr_2",
            title="Financial Report Chunking",
            year=2024,
            citation_count=207,
            blocker=BlockerCode.LICENSE_NOT_ALLOWED,
            blocker_detail="license cc-by-nd-4.0 不在允许清单",
        )
        monkeypatch.setattr(
            tools_module, "run_discovery", lambda *a, **kw: run_with([target])
        )

        ctx = context(tmp_path)
        try:
            result = tools_module._search(ctx, query="chunk size", include_blocked=True)
        finally:
            ctx.close()

        body = result.content
        assert "编号" in body and "2024" in body and "207" in body
        assert "Financial Report Chunking" in body
        # 只说"许可证不在允许清单"模型无法解释，要带上依据
        assert "cc-by-nd" in body
        assert result.data["views"][0]["blocker_detail"].startswith("license")

    def test_all_blocked_still_explains_why(self, tmp_path, monkeypatch) -> None:
        """一篇都下不了时不能只回"没有结果"，否则模型只能让用户再搜一次。"""
        from paper_evidence_qa.agent import tools as tools_module

        monkeypatch.setattr(
            tools_module,
            "run_discovery",
            lambda *a, **kw: run_with(
                [view(1, blocker=BlockerCode.MISSING_OA_URL)]
            ),
        )

        ctx = context(tmp_path)
        try:
            result = tools_module._search(ctx, query="x")
        finally:
            ctx.close()

        assert result.ok
        assert "没有可下载" in result.content
        assert "没有开放获取链接 1" in result.content
        assert "include_blocked" in result.content

    def test_long_detail_is_truncated_to_one_line(self, tmp_path, monkeypatch) -> None:
        from paper_evidence_qa.agent import tools as tools_module

        target = CandidateView(
            index=1,
            paper_id="ppr_1",
            title="T",
            blocker=BlockerCode.LICENSE_NOT_ALLOWED,
            blocker_detail="原因很长" * 40,
        )
        monkeypatch.setattr(tools_module, "run_discovery", lambda *a, **kw: run_with([target]))

        ctx = context(tmp_path)
        try:
            result = tools_module._search(ctx, query="x", include_blocked=True)
        finally:
            ctx.close()

        table_lines = [line for line in result.content.splitlines() if "|" in line]
        assert table_lines
        assert all(len(line) < 200 for line in table_lines)


class TestPaperPreviewPayload:
    """每条检索结果都要带界面预览/链接所需的字段（作者/期刊/摘要/DOI/可点链接）。"""

    def test_views_payload_carries_preview_and_links(self, tmp_path, monkeypatch) -> None:
        from types import SimpleNamespace

        from paper_evidence_qa.agent import tools as tools_module

        full = CandidateView(
            index=1,
            paper_id="ppr_1",
            title="Chunking Matters",
            year=2024,
            venue="NeurIPS",
            first_author="Alice Zhang",
            author_count=3,
            citation_count=42,
            pdf_url="https://example.org/paper.pdf",
            abstract="We study chunk sizes.\n" * 10,
        )
        run = run_with([full])
        run.kept = [
            SimpleNamespace(
                paper=SimpleNamespace(doi="10.1234/abc", arxiv_id="2401.00001")
            )
        ]
        monkeypatch.setattr(tools_module, "run_discovery", lambda *a, **kw: run)

        ctx = context(tmp_path)
        try:
            result = tools_module._search(ctx, query="chunk")
        finally:
            ctx.close()

        entry = result.data["views"][0]
        assert entry["venue"] == "NeurIPS"
        assert entry["first_author"] == "Alice Zhang"
        assert entry["author_count"] == 3
        assert entry["doi"] == "10.1234/abc"
        assert entry["abstract"].startswith("We study chunk sizes.")
        assert [link["label"] for link in entry["links"]] == ["原文 PDF", "DOI", "arXiv"]
        assert [link["url"] for link in entry["links"]] == [
            "https://example.org/paper.pdf",
            "https://doi.org/10.1234/abc",
            "https://arxiv.org/abs/2401.00001",
        ]

    def test_non_http_links_are_dropped(self) -> None:
        """链接只收 http(s)：javascript: 等协议不能进界面 href。"""
        from paper_evidence_qa.agent.tools import _paper_links

        assert _paper_links(pdf_url="javascript:alert(1)", doi=None, arxiv_id=None) == []


class TestIngestBackfillsTitle:
    """入库必须把标题写进身份表，否则"指名提问"永远找不到它。

    2026-12-03 实测：对话里下了篇中文论文，入库回执 20 篇 / 932 块，
    ``chunks`` 里确实有那 8 块，但 ``paper_identities`` 少一行——于是
    ``ask_library`` 说"库里没有这篇"，检索又说"已在库中，不给重下"。

    根因不是入库失败，是入库只落了 chunks：命令行路径（``ingest/cli.py``）
    会 ``extract_metadata`` + ``save_metadata``，工具层路径一步都没有。
    """

    def _stub_ingest(self, monkeypatch, paper_id: str, path) -> None:
        """顶替真正的解析入库，只留下"入库完成后"这个状态。"""
        from paper_evidence_qa.discover.service import IngestOutcome

        outcome = IngestOutcome(
            version="kb_test",
            papers=1,
            chunks=3,
            files=1,
            result=SimpleNamespace(
                papers=[SimpleNamespace(paper_id=paper_id, source_path=str(path))]
            ),
        )
        monkeypatch.setattr(
            "paper_evidence_qa.agent.tools.ingest_registered", lambda *a, **kw: outcome
        )

    def _prepared(self, tmp_path):
        """建好 save_dir 里那份 PDF，并按下载成功后的状态登记 paper_files。"""
        save = tmp_path / "files"
        save.mkdir()
        pdf = save / ("a" * 64 + ".pdf")
        pdf.write_bytes(b"%PDF-1.4 fake")
        ctx = ToolContext(tmp_path / "kb.sqlite3", save, notify=lambda message: None)
        ctx.identity.save_file("ppr_new", sha256="a" * 64, local_path=pdf)
        return ctx, pdf

    def test_candidate_title_is_written_to_identity(self, tmp_path, monkeypatch) -> None:
        from paper_evidence_qa.agent.tools import _ingest

        ctx, pdf = self._prepared(tmp_path)
        try:
            self._stub_ingest(monkeypatch, "ppr_new", pdf)
            ctx.last_report = SimpleNamespace(
                downloaded=[SimpleNamespace(paper_id="ppr_new", file_path=pdf)],
                items=[
                    SimpleNamespace(
                        paper_id="ppr_new", title="深度强化学习在无人驾驶路径规划中的应用"
                    )
                ],
            )

            result = _ingest(ctx)
            meta = ctx.identity.load_metadata(["ppr_new"])
        finally:
            ctx.close()

        assert result.ok
        assert meta["ppr_new"].title == "深度强化学习在无人驾驶路径规划中的应用"

    def test_falls_back_to_pdf_metadata_when_candidate_has_no_title(
        self, tmp_path, monkeypatch
    ) -> None:
        """没有候选标题时（历史文件、重启后再入库）退到 PDF 里刮。"""
        from paper_evidence_qa.agent.tools import _ingest

        ctx, pdf = self._prepared(tmp_path)
        try:
            self._stub_ingest(monkeypatch, "ppr_new", pdf)
            monkeypatch.setattr(
                "paper_evidence_qa.ingest.metadata.extract_metadata",
                lambda path: SimpleNamespace(
                    title="Retrieval-Augmented Generation (RAG)",
                    authors=["Michael Klesel"],
                    year=2025,
                    doi=None,
                    arxiv_id=None,
                ),
            )
            ctx.last_report = None

            result = _ingest(ctx)
            meta = ctx.identity.load_metadata(["ppr_new"])
        finally:
            ctx.close()

        assert result.ok
        assert meta["ppr_new"].title == "Retrieval-Augmented Generation (RAG)"
        assert list(meta["ppr_new"].authors) == ["Michael Klesel"]

    def test_candidate_title_wins_over_pdf_header(self, tmp_path, monkeypatch) -> None:
        """中文期刊 PDF 的 /Title 常是页眉，不能盖掉检索候选给的真标题。

        ``ppr_f7b86f20…`` 实测刮出来是"智能城市应用·2025 第8卷 第4期"，
        拿它当标题等于给这篇论文改名，比没有标题更难查。
        """
        from paper_evidence_qa.agent.tools import _ingest

        ctx, pdf = self._prepared(tmp_path)
        try:
            self._stub_ingest(monkeypatch, "ppr_new", pdf)
            monkeypatch.setattr(
                "paper_evidence_qa.ingest.metadata.extract_metadata",
                lambda path: SimpleNamespace(
                    title="智能城市应用·2025 第8卷 第4期",
                    authors=[],
                    year=None,
                    doi=None,
                    arxiv_id=None,
                ),
            )
            ctx.last_report = SimpleNamespace(
                downloaded=[SimpleNamespace(paper_id="ppr_new", file_path=pdf)],
                items=[
                    SimpleNamespace(
                        paper_id="ppr_new", title="深度强化学习在无人驾驶路径规划中的应用"
                    )
                ],
            )

            _ingest(ctx)
            meta = ctx.identity.load_metadata(["ppr_new"])
        finally:
            ctx.close()

        assert meta["ppr_new"].title == "深度强化学习在无人驾驶路径规划中的应用"

    def test_pdf_header_is_not_taken_as_title(self, tmp_path, monkeypatch) -> None:
        """刮出的是页眉时不写标题，但作者年份照样留。

        造一个假标题比空着更坏：按它搜得到，搜到了内容却对不上，
        同期刊的几篇还会互相混淆。作者和年份是可靠的，没必要一起丢。
        """
        from paper_evidence_qa.agent.tools import _ingest

        ctx, pdf = self._prepared(tmp_path)
        try:
            self._stub_ingest(monkeypatch, "ppr_new", pdf)
            monkeypatch.setattr(
                "paper_evidence_qa.ingest.metadata.extract_metadata",
                lambda path: SimpleNamespace(
                    title="智能城市应用·2025 第8卷 第4期",
                    authors=["陈江涛"],
                    year=2025,
                    doi=None,
                    arxiv_id=None,
                ),
            )
            ctx.last_report = None

            _ingest(ctx)
            meta = ctx.identity.load_metadata(["ppr_new"])
        finally:
            ctx.close()

        assert not meta["ppr_new"].title
        assert list(meta["ppr_new"].authors) == ["陈江涛"]
        assert meta["ppr_new"].year == 2025

    def test_existing_title_is_not_overwritten(self, tmp_path, monkeypatch) -> None:
        """重复入库整批时，已入过库的论文不该被 PDF 里的脏标题洗掉。"""
        from paper_evidence_qa.agent.tools import _ingest

        ctx, pdf = self._prepared(tmp_path)
        try:
            ctx.identity.save_metadata(
                "ppr_new", title="Dense X Retrieval", authors=["Tong Chen"], year=2023
            )
            self._stub_ingest(monkeypatch, "ppr_new", pdf)
            monkeypatch.setattr(
                "paper_evidence_qa.ingest.metadata.extract_metadata",
                lambda path: SimpleNamespace(
                    title="页眉文字",
                    authors=[],
                    year=None,
                    doi=None,
                    arxiv_id=None,
                ),
            )
            ctx.last_report = None

            _ingest(ctx)
            meta = ctx.identity.load_metadata(["ppr_new"])
        finally:
            ctx.close()

        assert meta["ppr_new"].title == "Dense X Retrieval"


class TestStatus:
    def test_empty_library_says_how_to_start(self, tmp_path) -> None:
        from paper_evidence_qa.agent.tools import _status

        ctx = context(tmp_path)
        try:
            result = _status(ctx)
        finally:
            ctx.close()

        assert result.ok
        assert "空" in result.content
        assert "search_papers" in result.content


def stub_status_ctx(titles: list[str]) -> SimpleNamespace:
    """``_status`` 只用 kb/identity 的四个读方法，用桩比造整个库快得多。"""
    papers = [{"paper_id": f"ppr_{i:04d}"} for i in range(len(titles))]
    meta = {
        f"ppr_{i:04d}": SimpleNamespace(title=title, year=2025, authors=[])
        for i, title in enumerate(titles)
    }
    return SimpleNamespace(
        latest_version=lambda: "kb_test",
        kb=SimpleNamespace(
            list_papers=lambda: papers,
            load_kb=lambda version: (None, [object() for _ in papers]),
        ),
        identity=SimpleNamespace(
            load_files=lambda: [object() for _ in papers],
            load_metadata=lambda ids: {pid: meta[pid] for pid in ids if pid in meta},
        ),
    )


class TestStatusListing:
    """工具返回值是模型关于"库里有什么"的唯一事实来源。

    2026-12-03 实测：库里 20 篇，``library_status`` 只列前 15 条，用户说"全部列出来"，
    模型只能回答"我拿不到剩下 5 篇的名字，也不能自己编"。展示层省下的那 5 行，
    换来的是一次无法完成的请求——用户没有办法把清单要全，模型也没有第二条路。
    """

    def test_lists_every_paper_not_just_first_fifteen(self) -> None:
        from paper_evidence_qa.agent.tools import _status

        titles = [f"Paper number {i}" for i in range(20)]
        result = _status(stub_status_ctx(titles))

        assert result.ok
        for title in titles:
            assert title in result.content
        assert "另有" not in result.content, "不该再出现'…另有 N 篇'这种断了出路的省略"

    def test_long_title_is_not_cut_at_seventy_chars(self) -> None:
        """标题被砍到 70 字后无法辨认，也没法当 ``ask_library(paper=…)`` 的检索词。"""
        from paper_evidence_qa.agent.tools import _status

        title = "A Reality Check on Context Utilisation for Retrieval-Augmented Generation"
        assert len(title) > 70
        result = _status(stub_status_ctx([title]))

        assert title in result.content

    def test_offset_lists_the_remainder(self) -> None:
        from paper_evidence_qa.agent.tools import _status

        titles = [f"Paper number {i}" for i in range(20)]
        result = _status(stub_status_ctx(titles), offset=15)

        assert result.ok
        assert "Paper number 19" in result.content
        assert "Paper number 0" not in result.content

    def test_offset_beyond_end_fails_with_real_total(self) -> None:
        from paper_evidence_qa.agent.tools import _status

        result = _status(stub_status_ctx(["Only one"]), offset=5)

        assert not result.ok
        assert "1" in result.content


class TestEncodeNotice:
    """编码进度提示要说清"待编码块数 + 旧块复用 + 进度可追踪"，不报假时间。

    2026-12-19 实测：启用 GPU 后单块编码从 0.8 秒降到 0.003 秒（快 260 倍），
    同一份代码在不同设备上差两个数量级，任何单一常数都会在部分设备上骗人。
    再加上跨版本复用后待编码数远小于整版块数——旧的"N 块约 M 分钟、期间没有输出"
    提示既夸大块数又夸大时间，已淘汰。真实进度走 /chat/progress 实时推送。
    """

    def test_reports_pending_and_total(self) -> None:
        from paper_evidence_qa.agent.tools import encode_notice

        note = encode_notice(pending=4, total=1504)

        assert "4" in note  # 真正要编码的块数
        assert "1504" in note  # 全版块数
        assert "复用" in note  # 说明旧块不用重编码

    def test_does_not_hardcode_misleading_time(self) -> None:
        """不报"20分钟/没有输出/别关窗口"这类与设备绑定的假预期。"""
        from paper_evidence_qa.agent.tools import encode_notice

        note = encode_notice(pending=4, total=1504)

        assert "分钟" not in note
        assert "没有输出" not in note
        assert "别关窗口" not in note

    def test_points_to_live_progress(self) -> None:
        """提示要告诉用户进度是实时可见的。"""
        from paper_evidence_qa.agent.tools import encode_notice

        assert "进度" in encode_notice(pending=4, total=1504)


class TestToolSpecs:
    def test_all_five_tools_have_valid_schema_shape(self, tmp_path) -> None:
        """schema 写错不会报错，只会让模型"总是漏一个参数"，很难查。"""
        from paper_evidence_qa.agent.tools import build_tools

        ctx = context(tmp_path)
        try:
            specs = {tool.name: tool.to_spec() for tool in build_tools(ctx)}
        finally:
            ctx.close()

        assert set(specs) == {
            "library_status",
            "search_papers",
            "download_papers",
            "ingest_papers",
            "ask_library",
            "compare_papers",
        }
        for name, spec in specs.items():
            assert spec.parameters["type"] == "object", name
            assert isinstance(spec.parameters.get("properties"), dict), name
            assert spec.description, name

    def test_required_fields_exist_in_properties(self, tmp_path) -> None:
        from paper_evidence_qa.agent.tools import build_tools

        ctx = context(tmp_path)
        try:
            for tool in build_tools(ctx):
                spec = tool.to_spec()
                props = spec.parameters.get("properties", {})
                for field_name in spec.parameters.get("required", []):
                    assert field_name in props, f"{tool.name}.{field_name} 不在 properties 里"
        finally:
            ctx.close()


class TestAskHyDE:
    """ask_library 的 HyDE 开关：默认关闭；显式开启时把假设段落透传给检索器并留痕。"""

    def _setup(self, tmp_path, monkeypatch):
        from paper_evidence_qa.agent.tools import _ask

        monkeypatch.setattr(
            "paper_evidence_qa.retrieval.index_chunks",
            lambda *a, **kw: SimpleNamespace(is_noop=True, embedded=0),
        )
        chunks = [SimpleNamespace(chunk_id="chk_a1", paper_id="ppr_a")]
        ordered = [_hit("ppr_a", 1)]

        class _Generator:
            def answer(self, question, hits):
                return SimpleNamespace(
                    answer=SimpleNamespace(
                        refused=False, summary="ok", claims=[], refusal_reason=None
                    ),
                    evidence=[],
                    used_hits=list(hits),
                    model="fake",
                    prompt_tokens=1,
                    completion_tokens=1,
                )

        ctx = context(tmp_path)
        ctx._kb = _FakeKB(["ppr_a"], chunks)
        ctx._identity = _FakeIdentity({"ppr_a": "Dense X Retrieval"})
        retriever = _FakeRetriever(ordered)
        ctx._retriever = retriever
        ctx._embedder = SimpleNamespace(model_name="fake")
        ctx._vector = SimpleNamespace()
        ctx._chat = SimpleNamespace(close=lambda: None)
        ctx._generator = _Generator()
        return _ask, ctx, retriever

    def test_schema_advertises_use_hyde(self, tmp_path) -> None:
        from paper_evidence_qa.agent.tools import build_tools

        ctx = context(tmp_path)
        try:
            specs = {tool.name: tool.to_spec() for tool in build_tools(ctx)}
        finally:
            ctx.close()

        prop = specs["ask_library"].parameters["properties"]["use_hyde"]
        assert prop["type"] == "boolean"

    def test_default_does_not_enable_hyde(self, tmp_path, monkeypatch) -> None:
        monkeypatch.delenv("PAPER_QA_HYDE", raising=False)
        ask, ctx, ordered = self._setup(tmp_path, monkeypatch)
        try:
            result = ask(ctx, question="主要研究什么", k=5)
        finally:
            ctx.close()

        assert result.ok
        assert ordered.hyde_calls == [False]
        assert result.data["hyde"] is None
        assert "HyDE" not in result.content

    def test_enabled_forwards_hypothesis_and_reports_it(self, tmp_path, monkeypatch) -> None:
        monkeypatch.delenv("PAPER_QA_HYDE", raising=False)
        ask, ctx, ordered = self._setup(tmp_path, monkeypatch)
        try:
            result = ask(ctx, question="主要研究什么", k=5, use_hyde=True)
        finally:
            ctx.close()

        assert result.ok
        assert ordered.hyde_calls == [True]
        assert result.data["hyde"] == "假设性的论文段落。"
        assert "HyDE" in result.content

    def test_non_boolean_use_hyde_rejected(self, tmp_path, monkeypatch) -> None:
        from paper_evidence_qa.agent.tools import ToolArgumentError

        ask, ctx, _ = self._setup(tmp_path, monkeypatch)
        try:
            with pytest.raises(ToolArgumentError):
                ask(ctx, question="主要研究什么", use_hyde="yes")
        finally:
            ctx.close()


class _FakeKB:
    """只提供 _ask 走到检索前需要的那几个方法。"""

    def __init__(self, paper_ids, chunks=(), version="kb_test") -> None:
        self._paper_ids = list(paper_ids)
        self._chunks = list(chunks)
        self._version = version

    def list_papers(self):
        return [{"paper_id": pid} for pid in self._paper_ids]

    def list_kb_versions(self):
        return [self._version]

    def load_kb(self, version):
        return version, self._chunks

    def close(self) -> None:
        pass


class _FakeIdentity:
    def __init__(self, titles) -> None:
        self._titles = dict(titles)

    def load_metadata(self, ids):
        return {
            pid: SimpleNamespace(title=self._titles[pid])
            for pid in ids
            if pid in self._titles
        }

    def close(self) -> None:
        pass


class _FakeRetriever:
    """按传入顺序原样返回，用来观察 _ask 怎么调用它、怎么过滤。"""

    kb_version = "kb_test"

    def __init__(self, hits) -> None:
        self._hits = list(hits)
        self.calls = []

    def retrieve(self, question, *, mode, k, use_hyde=False, on_hypothesis=None):
        self.calls.append((question, mode, k))
        self.hyde_calls = getattr(self, "hyde_calls", [])
        self.hyde_calls.append(use_hyde)
        if use_hyde and on_hypothesis is not None:
            on_hypothesis("假设性的论文段落。")
        return list(self._hits)


def _hit(paper_id: str, index: int):
    return SimpleNamespace(
        paper_id=paper_id,
        chunk_id=f"chk_{paper_id}_{index}",
        citation_label=f"{paper_id} p.1",
        page_from=1,
        page_to=1,
        text="x",
        score=0.9,
        rank=index,
        routes=(),
        route_ranks=(),
    )


class TestPaperScopedAsk:
    """针对单篇论文问答：先按标题片段定位，再只在这一篇里取证据。"""

    def test_partial_title_matches_case_insensitively(self, tmp_path) -> None:
        from paper_evidence_qa.agent.tools import _match_papers

        ctx = context(tmp_path)
        try:
            ctx._kb = _FakeKB(["ppr_a", "ppr_b"])
            ctx._identity = _FakeIdentity(
                {
                    "ppr_a": "Lost in the Middle: How Language Models Use Long Contexts",
                    "ppr_b": "Dense X Retrieval",
                }
            )
            matches = _match_papers(ctx, "  lost IN the middle ")
        finally:
            ctx.close()

        assert [pid for pid, _ in matches] == ["ppr_a"]

    def test_unknown_title_lists_what_is_in_the_library(self, tmp_path) -> None:
        from paper_evidence_qa.agent.tools import _ask

        ctx = context(tmp_path)
        try:
            ctx._kb = _FakeKB(["ppr_a"])
            ctx._identity = _FakeIdentity({"ppr_a": "Dense X Retrieval"})
            result = _ask(ctx, question="讲了什么", paper="完全不存在")
        finally:
            ctx.close()

        assert not result.ok
        assert "Dense X Retrieval" in result.content

    def test_ambiguous_title_asks_for_a_longer_fragment(self, tmp_path) -> None:
        from paper_evidence_qa.agent.tools import _ask

        ctx = context(tmp_path)
        try:
            ctx._kb = _FakeKB(["ppr_a", "ppr_b"])
            ctx._identity = _FakeIdentity(
                {"ppr_a": "RAG for Education", "ppr_b": "RAG in Healthcare"}
            )
            result = _ask(ctx, question="讲了什么", paper="RAG")
        finally:
            ctx.close()

        assert not result.ok
        assert "2 篇" in result.content

    def test_scoped_ask_retrieves_whole_library_then_filters(self, tmp_path, monkeypatch) -> None:
        """单篇检索必须"全库排序后过滤"，不能只取 k 条再过滤。

        只取 k 条时，这篇的块可能整体排在别人后面，过滤完一条不剩——
        看起来像"这篇里没有相关内容"，其实是取数方式错了。
        """
        from paper_evidence_qa.agent.tools import _ask

        monkeypatch.setattr(
            "paper_evidence_qa.retrieval.index_chunks",
            lambda *a, **kw: SimpleNamespace(is_noop=True, embedded=0),
        )

        chunks = [
            SimpleNamespace(chunk_id="chk_a1", paper_id="ppr_a"),
            SimpleNamespace(chunk_id="chk_a2", paper_id="ppr_a"),
            SimpleNamespace(chunk_id="chk_b1", paper_id="ppr_b"),
            SimpleNamespace(chunk_id="chk_b2", paper_id="ppr_b"),
            SimpleNamespace(chunk_id="chk_b3", paper_id="ppr_b"),
        ]
        ordered = [_hit("ppr_b", 1), _hit("ppr_a", 2), _hit("ppr_b", 3), _hit("ppr_a", 4)]
        seen: list = []

        class _Generator:
            def answer(self, question, hits):
                seen.extend(hits)
                return SimpleNamespace(
                    answer=SimpleNamespace(
                        refused=False, summary="ok", claims=[], refusal_reason=None
                    ),
                    evidence=[],
                    used_hits=list(hits),
                    model="fake",
                    prompt_tokens=1,
                    completion_tokens=1,
                )

        ctx = context(tmp_path)
        try:
            ctx._kb = _FakeKB(["ppr_a", "ppr_b"], chunks)
            ctx._identity = _FakeIdentity({"ppr_a": "Dense X Retrieval"})
            ctx._retriever = _FakeRetriever(ordered)
            # _ask 会先问"还有几块没向量"来估算耗时，桩要给得出答案。
            ctx._embedder = SimpleNamespace(model_name="fake")
            ctx._vector = SimpleNamespace(pending_chunk_ids=lambda *a, **kw: [])
            ctx._chat = SimpleNamespace(close=lambda: None)
            ctx._generator = _Generator()

            result = _ask(ctx, question="主要研究什么", paper="Dense X", k=5)
        finally:
            ctx.close()

        assert result.ok
        assert ctx._retriever.calls[0][2] == len(chunks)  # 要了全库，不是 k
        assert [hit.paper_id for hit in seen] == ["ppr_a", "ppr_a"]
        assert result.data["paper_id"] == "ppr_a"
        assert "单篇" in result.content


class _FakeKB:
    """只提供 _ask 走到检索前需要的那几个方法。"""

    def __init__(self, paper_ids, chunks=(), version="kb_test") -> None:
        self._paper_ids = list(paper_ids)
        self._chunks = list(chunks)
        self._version = version

    def list_papers(self):
        return [{"paper_id": pid} for pid in self._paper_ids]

    def list_kb_versions(self):
        return [self._version]

    def load_kb(self, version):
        return version, self._chunks

    def close(self) -> None:
        pass


class _FakeIdentity:
    def __init__(self, titles) -> None:
        self._titles = dict(titles)

    def load_metadata(self, ids):
        return {
            pid: SimpleNamespace(title=self._titles[pid])
            for pid in ids
            if pid in self._titles
        }

    def close(self) -> None:
        pass


class _FakeRetriever:
    """按传入顺序原样返回，用来观察 _ask 怎么调用它、怎么过滤。"""

    kb_version = "kb_test"

    def __init__(self, hits) -> None:
        self._hits = list(hits)
        self.calls = []

    def retrieve(self, question, *, mode, k, use_hyde=False, on_hypothesis=None):
        self.calls.append((question, mode, k))
        self.hyde_calls = getattr(self, "hyde_calls", [])
        self.hyde_calls.append(use_hyde)
        if use_hyde and on_hypothesis is not None:
            on_hypothesis("假设性的论文段落。")
        return list(self._hits)


def _hit(paper_id: str, index: int):
    return SimpleNamespace(
        paper_id=paper_id,
        chunk_id=f"chk_{paper_id}_{index}",
        citation_label=f"{paper_id} p.1",
        page_from=1,
        page_to=1,
        text="x",
        score=0.9,
        rank=index,
        routes=(),
        route_ranks=(),
    )


class TestPaperScopedAsk:
    """针对单篇论文问答：先按标题片段定位，再只在这一篇里取证据。"""

    def test_partial_title_matches_case_insensitively(self, tmp_path) -> None:
        from paper_evidence_qa.agent.tools import _match_papers

        ctx = context(tmp_path)
        try:
            ctx._kb = _FakeKB(["ppr_a", "ppr_b"])
            ctx._identity = _FakeIdentity(
                {
                    "ppr_a": "Lost in the Middle: How Language Models Use Long Contexts",
                    "ppr_b": "Dense X Retrieval",
                }
            )
            matches = _match_papers(ctx, "  lost IN the middle ")
        finally:
            ctx.close()

        assert [pid for pid, _ in matches] == ["ppr_a"]

    def test_unknown_title_lists_what_is_in_the_library(self, tmp_path) -> None:
        from paper_evidence_qa.agent.tools import _ask

        ctx = context(tmp_path)
        try:
            ctx._kb = _FakeKB(["ppr_a"])
            ctx._identity = _FakeIdentity({"ppr_a": "Dense X Retrieval"})
            result = _ask(ctx, question="讲了什么", paper="完全不存在")
        finally:
            ctx.close()

        assert not result.ok
        assert "Dense X Retrieval" in result.content

    def test_ambiguous_title_asks_for_a_longer_fragment(self, tmp_path) -> None:
        from paper_evidence_qa.agent.tools import _ask

        ctx = context(tmp_path)
        try:
            ctx._kb = _FakeKB(["ppr_a", "ppr_b"])
            ctx._identity = _FakeIdentity(
                {"ppr_a": "RAG for Education", "ppr_b": "RAG in Healthcare"}
            )
            result = _ask(ctx, question="讲了什么", paper="RAG")
        finally:
            ctx.close()

        assert not result.ok
        assert "2 篇" in result.content

    def test_scoped_ask_retrieves_whole_library_then_filters(self, tmp_path, monkeypatch) -> None:
        """单篇检索必须"全库排序后过滤"，不能只取 k 条再过滤。

        只取 k 条时，这篇的块可能整体排在别人后面，过滤完一条不剩——
        看起来像"这篇里没有相关内容"，其实是取数方式错了。
        """
        from paper_evidence_qa.agent.tools import _ask

        monkeypatch.setattr(
            "paper_evidence_qa.retrieval.index_chunks",
            lambda *a, **kw: SimpleNamespace(is_noop=True, embedded=0),
        )

        chunks = [
            SimpleNamespace(chunk_id="chk_a1", paper_id="ppr_a"),
            SimpleNamespace(chunk_id="chk_a2", paper_id="ppr_a"),
            SimpleNamespace(chunk_id="chk_b1", paper_id="ppr_b"),
            SimpleNamespace(chunk_id="chk_b2", paper_id="ppr_b"),
            SimpleNamespace(chunk_id="chk_b3", paper_id="ppr_b"),
        ]
        ordered = [_hit("ppr_b", 1), _hit("ppr_a", 2), _hit("ppr_b", 3), _hit("ppr_a", 4)]
        seen: list = []

        class _Generator:
            def answer(self, question, hits):
                seen.extend(hits)
                return SimpleNamespace(
                    answer=SimpleNamespace(
                        refused=False, summary="ok", claims=[], refusal_reason=None
                    ),
                    evidence=[],
                    used_hits=list(hits),
                    model="fake",
                    prompt_tokens=1,
                    completion_tokens=1,
                )

        ctx = context(tmp_path)
        try:
            ctx._kb = _FakeKB(["ppr_a", "ppr_b"], chunks)
            ctx._identity = _FakeIdentity({"ppr_a": "Dense X Retrieval"})
            ctx._retriever = _FakeRetriever(ordered)
            # _ask 会先问"还有几块没向量"来估算耗时，桩要给得出答案。
            ctx._embedder = SimpleNamespace(model_name="fake")
            ctx._vector = SimpleNamespace(pending_chunk_ids=lambda *a, **kw: [])
            ctx._chat = SimpleNamespace(close=lambda: None)
            ctx._generator = _Generator()

            result = _ask(ctx, question="主要研究什么", paper="Dense X", k=5)
        finally:
            ctx.close()

        assert result.ok
        assert ctx._retriever.calls[0][2] == len(chunks)  # 要了全库，不是 k
        assert [hit.paper_id for hit in seen] == ["ppr_a", "ppr_a"]
        assert result.data["paper_id"] == "ppr_a"
        assert "单篇" in result.content


class TestSearchHeadReadsLikeAFunnel:
    """「可下载 2 篇」会被读成"只搜到 2 篇"，必须同时给出候选总数。

    实测：用户搜"强化学习"，模型译成 reinforcement learning，69 条候选里
    20 篇可展示、2 篇可下载；工具只写了"可下载 2 篇"，用户以为检索坏了。
    """

    def _search(self, monkeypatch, tmp_path, views):
        from paper_evidence_qa.agent import tools as tools_module

        monkeypatch.setattr(tools_module, "run_discovery", lambda *a, **kw: run_with(views))
        ctx = context(tmp_path)
        try:
            return tools_module._search(ctx, query="x")
        finally:
            ctx.close()

    def test_head_states_total_and_downloadable(self, monkeypatch, tmp_path) -> None:
        views = [
            view(1, title="可下"),
            view(2, title="不可下", blocker=BlockerCode.LICENSE_NOT_ALLOWED),
            view(3, title="也不可下", blocker=BlockerCode.MISSING_OA_URL),
        ]

        result = self._search(monkeypatch, tmp_path, views)

        assert "共 3 篇" in result.content
        assert "1 篇可下载" in result.content
        # 不能只留一句"可下载 1 篇"——那正是引起误会的写法
        assert "→ 可下载 1 篇" not in result.content

    def test_blocked_note_comes_before_the_table(self, monkeypatch, tmp_path) -> None:
        """原因分布必须在表格之前：它解释"为什么只有这么几篇"，
        放表格后面会被当成脚注略过。"""
        views = [
            view(1, title="可下"),
            view(2, title="不可下", blocker=BlockerCode.LICENSE_NOT_ALLOWED),
        ]

        body = self._search(monkeypatch, tmp_path, views).content
        note_at = body.index("另有 1 篇不可下载")
        table_at = body.index("编号 | 年")

        assert note_at < table_at

    def test_all_downloadable_says_so(self, monkeypatch, tmp_path) -> None:
        body = self._search(monkeypatch, tmp_path, [view(1), view(2)]).content
        assert "共 2 篇，全部可下载" in body

    def test_search_asks_pipeline_to_verify_links(self, monkeypatch, tmp_path) -> None:
        """列表直接贴给人看，"可下载"必须先探测过链接；否则会标可下却 404/403。"""
        from paper_evidence_qa.agent import tools as tools_module

        captured: dict = {}

        def fake_discovery(*args, **kwargs):
            captured.update(kwargs)
            return run_with([view(1)])

        monkeypatch.setattr(tools_module, "run_discovery", fake_discovery)
        ctx = context(tmp_path)
        try:
            tools_module._search(ctx, query="x")
        finally:
            ctx.close()

        assert captured.get("check_links") is True

    def test_search_defaults_to_oa_only_and_larger_limit(self, monkeypatch, tmp_path) -> None:
        """中文查询默认只取开放获取 + 多取候选。

        上一轮实测：中文「神经网络」默认(limit=20, oa_only=False)只有 4 篇可下载，
        其中 14 篇卡在"没有 OA 链接"。让上游一开始就只返回有开放链接的、并多取
        候选，可下载从 4 → 18（oa_only=True + limit=40）。这是数据验证过的默认值。
        """
        from paper_evidence_qa.agent import tools as tools_module

        captured: dict = {}

        def fake_discovery(*args, **kwargs):
            captured.update(kwargs)
            return run_with([view(1)])

        monkeypatch.setattr(tools_module, "run_discovery", fake_discovery)
        ctx = context(tmp_path)
        try:
            tools_module._search(ctx, query="神经网络")
        finally:
            ctx.close()

        assert captured.get("oa_only") is True, "默认应只取开放获取候选"
        assert captured.get("limit") == 40, "默认候选数应放宽到 40"

    def test_search_explicit_args_override_oa_defaults(self, monkeypatch, tmp_path) -> None:
        """显式传值必须盖过默认值——用户要看全部/只要少量时不能被默认绑住。"""
        from paper_evidence_qa.agent import tools as tools_module

        captured: dict = {}

        def fake_discovery(*args, **kwargs):
            captured.update(kwargs)
            return run_with([view(1)])

        monkeypatch.setattr(tools_module, "run_discovery", fake_discovery)
        ctx = context(tmp_path)
        try:
            tools_module._search(ctx, query="x", oa_only=False, limit=10)
        finally:
            ctx.close()

        assert captured.get("oa_only") is False
        assert captured.get("limit") == 10

    def test_link_unreachable_is_reported_in_blocked_note(self, monkeypatch, tmp_path) -> None:
        views = [
            view(1, title="可下"),
            view(2, title="死链", blocker=BlockerCode.LINK_UNREACHABLE),
        ]

        body = self._search(monkeypatch, tmp_path, views).content

        assert "链接打不开 1" in body



class _ScopedRetriever:
    """记录是否收到 paper_scope 的检索替身（用于类别范围测试）。"""

    kb_version = "kb_test"

    def __init__(self, hits) -> None:
        self._hits = list(hits)
        self.calls: list[dict] = []

    def retrieve(
        self, question, *, mode, k, use_hyde=False, on_hypothesis=None, paper_scope=None
    ):
        self.calls.append({"question": question, "mode": mode, "k": k, "paper_scope": paper_scope})
        return list(self._hits)


class _ScopedGenerator:
    def answer(self, question, hits):
        return SimpleNamespace(
            answer=SimpleNamespace(refused=False, summary="ok", claims=[], refusal_reason=None),
            evidence=[],
            used_hits=list(hits),
            model="fake",
            prompt_tokens=1,
            completion_tokens=1,
        )


class TestAskCollectionScope:
    """类别范围：界面选的类别/自定义词是请求级约束，模型不能用 collection 改掉。"""

    def _setup(self, tmp_path, monkeypatch, hits=None):
        import sqlite3

        from paper_evidence_qa.storage.category_store import CategoryStore

        db = tmp_path / "kb.sqlite3"
        conn = sqlite3.connect(db)
        conn.executescript(
            """
            CREATE TABLE kb_versions (kb_version TEXT, built_at TEXT);
            INSERT INTO kb_versions VALUES ('kb_test', '2026-12-19T00:00:00+00:00');
            CREATE TABLE papers (paper_id TEXT PRIMARY KEY);
            INSERT INTO papers VALUES ('ppr_a'), ('ppr_b');
            CREATE TABLE chunks (
                kb_version TEXT, chunk_index INTEGER, chunk_id TEXT, paper_id TEXT, text TEXT
            );
            INSERT INTO chunks VALUES ('kb_test', 0, 'chk_a1', 'ppr_a', 'chunk size 与检索质量');
            INSERT INTO chunks VALUES ('kb_test', 0, 'chk_b1', 'ppr_b', '具身智能 具身 机器人 具身智能');
            CREATE TABLE paper_identities (paper_id TEXT PRIMARY KEY, title TEXT, year INTEGER);
            INSERT INTO paper_identities VALUES ('ppr_a', 'Paper A', 2024);
            INSERT INTO paper_identities VALUES ('ppr_b', 'Dense X Retrieval', 2023);
            """
        )
        conn.commit()
        conn.close()

        store = CategoryStore(db)
        try:
            store.register_seed("类别A", ["aliasA"], position=1)
            store.register_seed("类别B", position=2)
            store.register_seed("空类别", position=3)
            store.assign_papers(["ppr_a"], "类别A")
            store.assign_papers(["ppr_b"], "类别B")
        finally:
            store.close()

        monkeypatch.setattr(
            "paper_evidence_qa.retrieval.index_chunks",
            lambda *a, **kw: SimpleNamespace(is_noop=True, embedded=0),
        )
        ctx = context(tmp_path)
        ctx._kb = _FakeKB(["ppr_a", "ppr_b"], [SimpleNamespace(chunk_id="chk_a1", paper_id="ppr_a")])
        ctx._identity = _FakeIdentity({"ppr_a": "Paper A", "ppr_b": "Dense X Retrieval"})
        retriever = _ScopedRetriever(hits if hits is not None else [_hit("ppr_a", 1)])
        ctx._retriever = retriever
        ctx._embedder = SimpleNamespace(model_name="fake")
        ctx._vector = SimpleNamespace()
        ctx._chat = SimpleNamespace(close=lambda: None)
        ctx._generator = _ScopedGenerator()
        return ctx, retriever

    def test_ui_selected_category_limits_retrieval(self, tmp_path, monkeypatch) -> None:
        from paper_evidence_qa.agent.tools import _ask

        ctx, retriever = self._setup(tmp_path, monkeypatch)
        try:
            ctx.set_scope(category="类别A")
            result = _ask(ctx, question="主要研究什么", k=5)
        finally:
            ctx.close()

        assert result.ok
        assert retriever.calls[0]["paper_scope"] == ("ppr_a",)
        assert result.data["collection"] == {
            "kind": "category", "label": "类别A", "papers": 1,
        }
        assert "类别A" in result.content

    def test_alias_selected_category_resolves_to_label(self, tmp_path, monkeypatch) -> None:
        from paper_evidence_qa.agent.tools import _ask

        ctx, retriever = self._setup(tmp_path, monkeypatch)
        try:
            ctx.set_scope(category="aliasA")
            result = _ask(ctx, question="主要研究什么", k=5)
        finally:
            ctx.close()

        assert result.ok
        assert result.data["collection"]["label"] == "类别A"
        assert retriever.calls[0]["paper_scope"] == ("ppr_a",)

    def test_tool_collection_argument_used_when_no_ui_scope(self, tmp_path, monkeypatch) -> None:
        from paper_evidence_qa.agent.tools import _ask

        ctx, retriever = self._setup(tmp_path, monkeypatch, hits=[_hit("ppr_b", 1)])
        try:
            result = _ask(ctx, question="主要研究什么", k=5, collection="类别B")
        finally:
            ctx.close()

        assert result.ok
        assert retriever.calls[0]["paper_scope"] == ("ppr_b",)
        assert result.data["collection"]["label"] == "类别B"

    def test_unknown_collection_lists_available(self, tmp_path, monkeypatch) -> None:
        from paper_evidence_qa.agent.tools import _ask

        ctx, retriever = self._setup(tmp_path, monkeypatch)
        try:
            result = _ask(ctx, question="主要研究什么", collection="不存在的类别")
        finally:
            ctx.close()

        assert not result.ok
        assert "没有类别" in result.content and "类别A" in result.content
        assert retriever.calls == []

    def test_ui_scope_cannot_be_overridden_by_tool_argument(self, tmp_path, monkeypatch) -> None:
        from paper_evidence_qa.agent.tools import _ask

        ctx, retriever = self._setup(tmp_path, monkeypatch)
        try:
            ctx.set_scope(category="类别A")
            result = _ask(ctx, question="主要研究什么", collection="类别B")
        finally:
            ctx.close()

        assert not result.ok
        assert "不能改成" in result.content
        assert retriever.calls == []

    def test_custom_keyword_becomes_temporary_scope(self, tmp_path, monkeypatch) -> None:
        from paper_evidence_qa.agent.tools import _ask

        ctx, retriever = self._setup(tmp_path, monkeypatch, hits=[_hit("ppr_b", 1)])
        try:
            ctx.set_scope(custom="具身智能")
            result = _ask(ctx, question="主要研究什么", k=5)
        finally:
            ctx.close()

        assert result.ok
        assert retriever.calls[0]["paper_scope"] == ("ppr_b",)
        assert result.data["collection"] == {
            "kind": "custom", "label": "自定义「具身智能」", "papers": 1,
        }
        assert "自定义「具身智能」" in result.content

    def test_custom_keyword_without_match_is_refused_not_fallback(self, tmp_path, monkeypatch) -> None:
        from paper_evidence_qa.agent.tools import _ask

        ctx, retriever = self._setup(tmp_path, monkeypatch)
        try:
            ctx.set_scope(custom="量子通信")
            result = _ask(ctx, question="主要研究什么", k=5)
        finally:
            ctx.close()

        assert result.ok
        assert result.data["refused"] is True
        assert result.data["reason"] == "empty_custom_scope"
        assert retriever.calls == []

    def test_empty_category_refused(self, tmp_path, monkeypatch) -> None:
        from paper_evidence_qa.agent.tools import _ask

        ctx, retriever = self._setup(tmp_path, monkeypatch)
        try:
            ctx.set_scope(category="空类别")
            result = _ask(ctx, question="主要研究什么", k=5)
        finally:
            ctx.close()

        assert result.ok
        assert result.data["refused"] is True
        assert result.data["reason"] == "empty_category"
        assert retriever.calls == []

    def test_paper_outside_scope_rejected(self, tmp_path, monkeypatch) -> None:
        from paper_evidence_qa.agent.tools import _ask

        ctx, retriever = self._setup(tmp_path, monkeypatch)
        try:
            ctx.set_scope(category="类别A")
            result = _ask(ctx, question="主要研究什么", paper="Dense X")
        finally:
            ctx.close()

        assert not result.ok
        assert "不在当前检索范围" in result.content
        assert retriever.calls == []

    def test_schema_advertises_collection(self, tmp_path) -> None:
        from paper_evidence_qa.agent.tools import build_tools

        ctx = context(tmp_path)
        try:
            specs = {tool.name: tool.to_spec() for tool in build_tools(ctx)}
        finally:
            ctx.close()

        prop = specs["ask_library"].parameters["properties"]["collection"]
        assert prop["type"] == "string"


# ---------------------------------------------------------------- compare_papers


def _field_hit(paper_id: str, chunk_id: str, text: str, label: str, page: int):
    return SimpleNamespace(
        paper_id=paper_id,
        chunk_id=chunk_id,
        citation_label=label,
        page_from=page,
        page_to=page,
        text=text,
        score=0.9,
        rank=1,
        routes=(),
        route_ranks=(),
    )


class _CompareRetriever:
    """对任何问题都返回全库命中；_ask 自己会按论文过滤。"""

    kb_version = "kb_test"

    def __init__(self, hits) -> None:
        self._hits = list(hits)
        self.calls = []

    def retrieve(self, question, *, mode, k, use_hyde=False, on_hypothesis=None, paper_scope=None):
        self.calls.append((question, mode, k))
        return list(self._hits)


class _FieldGenerator:
    """按 (论文, 字段) 返回脚本化的回答：正常断言 / 拒答 / 无引用断言。"""

    def __init__(self, script) -> None:
        self.script = dict(script)
        self.calls: list[tuple[str, list[str]]] = []

    def answer(self, question, hits):
        from paper_evidence_qa.ids import deterministic_id

        self.calls.append((question, [hit.paper_id for hit in hits]))
        hit = hits[0]
        field = question[len("这篇论文的"): question.rindex("是什么？")]
        action = self.script.get((hit.paper_id, field), "REFUSE")
        if action == "REFUSE":
            return SimpleNamespace(
                answer=SimpleNamespace(
                    refused=True, summary=None, claims=[], refusal_reason="原文没有提到这一点"
                ),
                evidence=(),
                used_hits=tuple(hits),
                model="fake",
                prompt_tokens=1,
                completion_tokens=1,
            )
        if action == "UNCITED":
            claim = SimpleNamespace(text="凭空结论", evidence_ids=["evd_missing"])
            return SimpleNamespace(
                answer=SimpleNamespace(
                    refused=False, summary="ok", claims=[claim], refusal_reason=None
                ),
                evidence=(),
                used_hits=tuple(hits),
                model="fake",
                prompt_tokens=1,
                completion_tokens=1,
            )
        if isinstance(action, list):
            claims = []
            evidence_by_id = {}
            for text, index in action:
                cited = hits[index - 1]
                evidence = SimpleNamespace(
                    evidence_id=deterministic_id("evd", cited.chunk_id),
                    quote=cited.text,
                )
                evidence_by_id[evidence.evidence_id] = evidence
                claims.append(SimpleNamespace(text=text, evidence_ids=[evidence.evidence_id]))
            return SimpleNamespace(
                answer=SimpleNamespace(
                    refused=False, summary="ok", claims=claims, refusal_reason=None
                ),
                evidence=tuple(evidence_by_id.values()),
                used_hits=tuple(hits),
                model="fake",
                prompt_tokens=1,
                completion_tokens=1,
            )
        text, index = action
        cited = hits[index - 1]
        evidence = SimpleNamespace(
            evidence_id=deterministic_id("evd", cited.chunk_id),
            quote=cited.text,
        )
        claim = SimpleNamespace(text=text, evidence_ids=[evidence.evidence_id])
        return SimpleNamespace(
            answer=SimpleNamespace(
                refused=False, summary="ok", claims=[claim], refusal_reason=None
            ),
            evidence=(evidence,),
            used_hits=tuple(hits),
            model="fake",
            prompt_tokens=1,
            completion_tokens=1,
        )


class TestComparePapers:
    """多篇论文对比表：每格来自该篇自己的断言，答不出记 —，引用逐字可查。"""

    TITLES = {
        "ppr_a": "Lost in the Middle: How Language Models Use Long Contexts",
        "ppr_b": "Dense X Retrieval: What Retrieval Granularity Should We Use?",
    }

    def _setup(self, tmp_path, monkeypatch, script, *, hits=None):
        monkeypatch.setattr(
            "paper_evidence_qa.retrieval.index_chunks",
            lambda *a, **kw: SimpleNamespace(is_noop=True, embedded=0),
        )
        chunks = [
            SimpleNamespace(chunk_id="chk_a01", paper_id="ppr_a"),
            SimpleNamespace(chunk_id="chk_a02", paper_id="ppr_a"),
            SimpleNamespace(chunk_id="chk_b01", paper_id="ppr_b"),
            SimpleNamespace(chunk_id="chk_b02", paper_id="ppr_b"),
        ]
        default_hits = [
            _field_hit("ppr_a", "chk_a01", "U-shaped accuracy curve on long contexts.", "Ashish 等 (2024) p.3 块1", 3),
            _field_hit("ppr_a", "chk_a02", "Evaluated on 500 internal documents.", "Ashish 等 (2024) p.5 块2", 5),
            _field_hit("ppr_b", "chk_b01", "Proposition-level indexing beats passage.", "Chen 等 (2023) p.2 块1", 2),
            _field_hit("ppr_b", "chk_b02", "Retrieval units should be small and self-contained.", "Chen 等 (2023) p.4 块2", 4),
        ]
        ctx = context(tmp_path)
        ctx._kb = _FakeKB(["ppr_a", "ppr_b"], chunks)
        ctx._identity = _FakeIdentity(dict(self.TITLES))
        retriever = _CompareRetriever(hits if hits is not None else default_hits)
        generator = _FieldGenerator(script)
        ctx._retriever = retriever
        ctx._embedder = SimpleNamespace(model_name="fake")
        ctx._vector = SimpleNamespace()
        ctx._chat = SimpleNamespace(close=lambda: None)
        ctx._generator = generator
        return ctx, retriever, generator, default_hits

    def test_multi_paper_table_cells_and_global_citations(self, tmp_path, monkeypatch) -> None:
        from paper_evidence_qa.agent.tools import _compare

        script = {
            ("ppr_a", "方法"): ("递归分割 + 固定长度对照", 1),
            ("ppr_a", "数据集"): ("内部 500 篇论文", 2),
            ("ppr_a", "主要结果"): "REFUSE",
            ("ppr_b", "方法"): ("命题级索引优于段落级", 1),
            ("ppr_b", "数据集"): "REFUSE",
            ("ppr_b", "主要结果"): ("小块且自包含的检索单元更好", 1),
        }
        ctx, retriever, generator, hits = self._setup(tmp_path, monkeypatch, script)
        try:
            result = _compare(
                ctx,
                papers=["Lost in the Middle", "Dense X"],
                fields=["方法", "数据集", "主要结果"],
            )
        finally:
            ctx.close()

        assert result.ok
        # 每篇 × 每字段各问一次，且每次模型只看得到那一篇的块
        assert len(generator.calls) == 6
        assert generator.calls[0][0] == "这篇论文的方法是什么？"
        assert all(pids and set(pids) == {"ppr_a"} for _, pids in generator.calls[:3])
        assert all(set(pids) == {"ppr_b"} for _, pids in generator.calls[3:])
        assert len(retriever.calls) == 6

        body = result.content
        table_lines = [line for line in body.splitlines() if line.startswith("|")]
        assert table_lines[0] == "| 论文 | 方法 | 数据集 | 主要结果 |"
        assert len(table_lines) == 4  # 表头 + 分隔行 + 2 篇
        assert all(line.count("|") == 5 for line in table_lines)

        cells = {(cell["paper_id"], cell["field"]): cell for cell in result.data["cells"]}
        assert len(cells) == 6

        a_method = cells[("ppr_a", "方法")]
        assert a_method["text"] == "递归分割 + 固定长度对照[1]"
        assert a_method["citations"] == [1]
        assert a_method["claims"][0]["evidence_ids"]
        assert a_method["reason"] is None

        # 同一篇的两个字段引不同块 → 全局编号 [1] / [2]
        assert cells[("ppr_a", "数据集")]["citations"] == [2]
        # 另一篇的块接着编号，不重新从 1 开始
        assert cells[("ppr_b", "方法")]["citations"] == [3]
        # 同一块被同篇另一字段再次引用 → 复用 [3]，不再占新号
        assert cells[("ppr_b", "主要结果")]["citations"] == [3]

        # 缺字段的格子：—，有原因，且没有引用、没有任何别篇内容
        for key in (("ppr_a", "主要结果"), ("ppr_b", "数据集")):
            cell = cells[key]
            assert cell["text"] == "—"
            assert cell["citations"] == []
            assert cell["claims"] == []
            assert "原文没有提到" in cell["reason"]
            assert cell["text"] != a_method["text"]

        # 未答出的格子单列原因
        unanswered = {(item["paper_id"], item["field"]): item for item in result.data["unanswered"]}
        assert set(unanswered) == {("ppr_a", "主要结果"), ("ppr_b", "数据集")}
        assert "未答出的格子" in body and "—" in body

        # 引用清单：[n] 标签 + 逐字摘录；每个非 — 格子的编号都在清单里
        citations = result.data["citations"]
        assert [item["number"] for item in citations] == [1, 2, 3]
        assert citations[0]["quote"] == hits[0].text
        assert citations[0]["citation_label"] == "Ashish 等 (2024) p.3 块1"
        assert citations[0]["page_from"] == 3
        listed_numbers = {item["number"] for item in citations}
        for cell in result.data["cells"]:
            if cell["text"] != "—":
                assert cell["citations"] and set(cell["citations"]) <= listed_numbers
        for item in citations:
            assert f"[{item['number']}] {item['citation_label']}「{item['quote']}」" in body

        # 表格结构化投影与列一致
        assert result.data["table"]["columns"] == ["论文", "方法", "数据集", "主要结果"]
        assert len(result.data["table"]["rows"]) == 2
        assert result.data["fields"] == ["方法", "数据集", "主要结果"]

    def test_uncited_claim_is_dash_and_never_enters_table(self, tmp_path, monkeypatch) -> None:
        from paper_evidence_qa.agent.tools import _compare

        ctx, *_ = self._setup(
            tmp_path,
            monkeypatch,
            {("ppr_a", "方法"): "UNCITED"},
        )
        try:
            result = _compare(ctx, papers=["Lost in the Middle"], fields=["方法"])
        finally:
            ctx.close()

        assert result.ok
        cell = result.data["cells"][0]
        assert cell["text"] == "—"
        assert cell["citations"] == []
        assert "引用" in cell["reason"]
        assert "凭空结论" not in result.content
        assert result.data["unanswered"][0]["field"] == "方法"
        assert result.data["citations"] == []

    def test_cell_is_exactly_one_claim(self, tmp_path, monkeypatch) -> None:
        """一条字段问答经常返回 5~9 条断言；表格每格只取第一条带引用断言，否则会宽成一堵墙。"""
        from paper_evidence_qa.agent.tools import _compare

        ctx, *_ = self._setup(
            tmp_path,
            monkeypatch,
            {
                ("ppr_a", "方法"): [
                    ("第一条核心结论", 1),
                    ("第二条细节补充", 2),
                    ("第三条补充", 1),
                ]
            },
        )
        try:
            result = _compare(ctx, papers=["Lost in the Middle"], fields=["方法"])
        finally:
            ctx.close()

        assert result.ok
        cell = result.data["cells"][0]
        assert cell["text"] == "第一条核心结论[1]"
        assert "；" not in cell["text"]
        assert cell["citations"] == [1]
        assert len(cell["claims"]) == 1
        assert cell["claims"][0]["evidence_ids"]
        # 只为真正进表的那条断言分配引用号；没进表的断言不占号
        assert [item["number"] for item in result.data["citations"]] == [1]
        assert "第二条细节补充" not in result.content
        assert "第三条补充" not in result.content

    def test_default_fields_used_when_omitted(self, tmp_path, monkeypatch) -> None:
        from paper_evidence_qa.agent.tools import DEFAULT_COMPARE_FIELDS, _compare

        ctx, _, generator, _ = self._setup(
            tmp_path,
            monkeypatch,
            {("ppr_a", "方法"): ("x", 1)},
        )
        try:
            result = _compare(ctx, papers=["Lost in the Middle"])
        finally:
            ctx.close()

        assert result.ok
        assert result.data["fields"] == list(DEFAULT_COMPARE_FIELDS) == ["方法", "数据集", "主要结果"]
        assert len(generator.calls) == 3

    def test_ambiguous_title_fails_and_asks_for_more_specific_fragment(
        self, tmp_path, monkeypatch
    ) -> None:
        from paper_evidence_qa.agent.tools import _compare

        ctx, retriever, generator, _ = self._setup(tmp_path, monkeypatch, {})
        ctx._kb = _FakeKB(["ppr_a", "ppr_b"])
        ctx._identity = _FakeIdentity(
            {"ppr_a": "RAG for Education", "ppr_b": "RAG in Healthcare"}
        )
        try:
            result = _compare(ctx, papers=["RAG"])
        finally:
            ctx.close()

        assert not result.ok
        assert "2 篇" in result.content and "更具体" in result.content
        assert generator.calls == []
        assert retriever.calls == []

    def test_unknown_title_lists_library_titles(self, tmp_path, monkeypatch) -> None:
        from paper_evidence_qa.agent.tools import _compare

        ctx, *_ = self._setup(tmp_path, monkeypatch, {})
        try:
            result = _compare(ctx, papers=["完全不存在"])
        finally:
            ctx.close()

        assert not result.ok
        assert "Dense X Retrieval" in result.content

    def test_empty_library_fails_with_clear_message(self, tmp_path) -> None:
        from paper_evidence_qa.agent.tools import _compare

        ctx = context(tmp_path)
        try:
            result = _compare(ctx, papers=["Lost in the Middle"])
        finally:
            ctx.close()

        assert not result.ok
        assert "知识库是空的" in result.content

    def test_duplicate_paper_is_rejected(self, tmp_path, monkeypatch) -> None:
        from paper_evidence_qa.agent.tools import ToolArgumentError, _compare

        ctx, *_ = self._setup(tmp_path, monkeypatch, {})
        try:
            with pytest.raises(ToolArgumentError):
                _compare(ctx, papers=["Lost in the Middle", "lost in the middle"])
        finally:
            ctx.close()

    def test_argument_validation(self, tmp_path, monkeypatch) -> None:
        from paper_evidence_qa.agent.tools import (
            MAX_COMPARE_FIELDS,
            MAX_COMPARE_PAPERS,
            ToolArgumentError,
            _compare,
        )

        ctx, *_ = self._setup(tmp_path, monkeypatch, {})
        try:
            for bad in (
                {},
                {"papers": "Lost in the Middle"},
                {"papers": []},
                {"papers": ["x"] * (MAX_COMPARE_PAPERS + 1)},
                {"papers": ["Lost in the Middle"], "fields": []},
                {"papers": ["Lost in the Middle"], "fields": [f"字段{i}" for i in range(MAX_COMPARE_FIELDS + 1)]},
            ):
                with pytest.raises(ToolArgumentError):
                    _compare(ctx, **bad)
        finally:
            ctx.close()

    def test_registered_readonly_schema_and_not_gated(self, tmp_path) -> None:
        from paper_evidence_qa.agent.chat_loop import GATED_TOOLS
        from paper_evidence_qa.agent.tools import build_tools

        ctx = context(tmp_path)
        try:
            specs = {tool.to_spec().name: tool.to_spec() for tool in build_tools(ctx)}
        finally:
            ctx.close()

        spec = specs["compare_papers"]
        assert "compare_papers" not in GATED_TOOLS
        assert spec.parameters["required"] == ["papers"]
        props = spec.parameters["properties"]
        assert set(props) == {"papers", "fields", "k", "mode"}
        assert props["papers"]["type"] == "array"
        assert props["fields"]["type"] == "array"
        # 模型只能给标题片段，schema 里没有 paper_id / 路径
        assert "paper_id" not in props and "path" not in props

    def test_registry_executes_tool_and_rejects_id_parameter(self, tmp_path) -> None:
        from paper_evidence_qa.agent.tools import ToolRegistry, build_tools

        ctx = context(tmp_path)
        try:
            registry = ToolRegistry(build_tools(ctx))
            ok_call = registry.execute(
                ToolCall("c1", "compare_papers", {"papers": ["Lost in the Middle"]})
            )
            bad_call = registry.execute(
                ToolCall("c2", "compare_papers", {"paper_ids": ["ppr_a"]})
            )
        finally:
            ctx.close()

        # 空库时是业务失败（ok=False）而不是"没有这个工具"
        assert not ok_call.ok
        assert "知识库是空的" in ok_call.content
        assert not bad_call.ok
        assert "paper_ids" in bad_call.content and "papers" in bad_call.content
