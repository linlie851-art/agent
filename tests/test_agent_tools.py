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
            "library_status", "search_papers", "download_papers", "ingest_papers", "ask_library"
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
