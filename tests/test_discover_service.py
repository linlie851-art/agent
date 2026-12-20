"""发现管线（``discover.service``）的契约。

这个文件的存在理由是一个真实的漏网 bug：把检索管线抽成 ``service.py`` 之后，
``finally`` 里把关掉的客户端变量名写成了 ``owns_http``（定义处叫 ``owned_http``），
于是**每一次** ``run_discovery`` 都会在收尾时抛 ``NameError``——而全部测试都通过，
因为：
- CLI 测试 monkeypatch 掉了 ``run_discovery``；
- Agent 测试也 monkeypatch 掉了它；
- M2 的检索测试直接测适配器，不经过这一层。

结果两个命令行入口同时废掉，直到真机跑对话才发现。教训：**共用的编排函数
必须有一条走真实代码路径的测试**，"每一层都测了"不等于"拼起来能跑"。
"""

from __future__ import annotations

import pytest

from paper_evidence_qa.discover.service import ingest_registered, run_discovery

from tests.fakes import FakeHttpClient, default_routes


class FakeStore:
    """记录是否被关闭的假存储。真实现里 close() 之后再查会抛错，这里只记一笔。"""

    def __init__(self) -> None:
        self.closed = False
        self.papers: list[dict] = []
        self.files: dict = {}

    def list_papers(self):
        return self.papers

    def load_known(self):
        return []

    def load_files(self):
        return dict(self.files)

    def close(self) -> None:
        self.closed = True


def http() -> FakeHttpClient:
    return FakeHttpClient(default_routes())


class TestRunDiscovery:
    def test_full_pipeline_runs_offline(self) -> None:
        """回归：收尾分支不能再抛 NameError。"""
        client = http()

        run = run_discovery("chunk size retrieval", limit=10, http=client)

        assert run.views, "四源样本里应该有候选"
        assert run.candidate_count > 0
        assert [view.index for view in run.views] == list(range(1, len(run.views) + 1))
        assert client.calls, "应该真的向四个源发过请求"

    def test_record_store_receives_retrieval_records(self) -> None:
        """M10：给 record_store 时，每源一条检索记录要落进去。"""
        class Recorder:
            def __init__(self) -> None:
                self.batches: list[list] = []

            def save_many(self, records) -> int:  # noqa: ANN001, ANN201
                self.batches.append(list(records))
                return len(records)

        recorder = Recorder()
        run_discovery("chunk size retrieval", limit=10, http=http(), record_store=recorder)

        assert recorder.batches, "应该落过至少一批检索记录"
        all_records = [r for batch in recorder.batches for r in batch]
        assert all_records
        assert all(r.source_name for r in all_records)

    def test_injected_http_is_not_closed(self) -> None:
        """谁打开谁关闭：注入进来的客户端由调用方负责，这里不能擅自关掉。"""
        client = http()
        client.closed = False

        run_discovery("x", http=client, limit=3)

        assert not getattr(client, "closed", False)

    def test_owned_http_is_closed(self, monkeypatch) -> None:
        created: list[FakeHttpClient] = []

        class Recorder(FakeHttpClient):
            def __init__(self, **kwargs) -> None:
                super().__init__(default_routes())
                self.closed = False
                created.append(self)

            def close(self) -> None:
                self.closed = True

        monkeypatch.setattr("paper_evidence_qa.sources.http.HttpxHttpClient", Recorder)

        run_discovery("x", limit=3)

        assert created and created[0].closed

    def test_injected_stores_are_left_open(self) -> None:
        identity, kb = FakeStore(), FakeStore()

        run_discovery("x", http=http(), identity=identity, kb=kb, limit=3)

        assert not identity.closed and not kb.closed

    def test_owned_stores_are_closed(self, monkeypatch, tmp_path) -> None:
        from paper_evidence_qa.storage import identity_store, kb_store

        made: list[FakeStore] = []

        def factory(path: str) -> FakeStore:
            store = FakeStore()
            made.append(store)
            return store

        monkeypatch.setattr(identity_store, "IdentityStore", factory)
        monkeypatch.setattr(kb_store, "KBStore", factory)

        run_discovery("x", db=str(tmp_path / "kb.sqlite3"), http=http(), limit=3)

        assert len(made) == 2
        assert all(store.closed for store in made)

    def test_library_ids_come_from_kb(self) -> None:
        kb = FakeStore()
        kb.papers = [{"paper_id": "ppr_known"}]

        run = run_discovery("x", http=http(), kb=kb, limit=5)

        assert run.library_ids == {"ppr_known"}

    def test_no_candidates_returns_empty_run_with_warnings(self, monkeypatch) -> None:
        """检索到 0 条要有话说：模型下一步靠这句话决定换词还是放弃。"""
        from tests.fakes import empty_routes

        run = run_discovery("nonsense", http=FakeHttpClient(empty_routes()), limit=5)

        assert run.views == []
        assert run.candidate_count == 0
        assert isinstance(run.warnings, tuple)

    def test_summary_line_mentions_downloadable_count(self) -> None:
        run = run_discovery("chunk size", http=http(), limit=20)

        line = run.summary_line()

        assert "可下载" in line and "已在库" in line


class TestIngestRegistered:
    def test_no_files_reports_no_version(self, tmp_path) -> None:
        """没有可解析的文件时返回 None，而不是造一个空的版本号。"""
        from paper_evidence_qa.storage.identity_store import IdentityStore

        identity = IdentityStore(tmp_path / "kb.sqlite3")
        try:
            outcome = ingest_registered(
                tmp_path / "kb.sqlite3", tmp_path / "files", identity
            )
        finally:
            identity.close()

        assert outcome.version is None
        assert outcome.files == 0


class TestFakesSanity:
    """假的存储别太假：真实现的方法名写错，测试会假装通过。"""

    def test_fake_store_matches_real_interface(self) -> None:
        from paper_evidence_qa.storage.identity_store import IdentityStore
        from paper_evidence_qa.storage.kb_store import KBStore

        for name in ("list_papers", "load_known", "load_files", "close"):
            assert hasattr(FakeStore(), name)
        assert hasattr(IdentityStore, "load_known")
        assert hasattr(KBStore, "list_papers")


@pytest.mark.parametrize("limit", [1, 5, None])
def test_limit_is_respected(limit) -> None:
    run = run_discovery("chunk size", http=http(), limit=limit)

    if limit is None:
        assert len(run.views) > 1
    else:
        assert len(run.views) <= limit
