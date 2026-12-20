"""运行轨迹落库（M9-4）。

存的是**整段轨迹**，不只是最终答案。用户问"为什么这轮没结果"时，最终
答案只会说"失败"，轨迹才说得出是哪一步：第一次召回就空、第二轮的查询
没带来新块、还是 token 用完了。

列的取舍：

- ``stop_reason`` 单独成列——要能按它聚合出"预算不够占多少"，这条是
  M11 归因失败的直接依据；
- 每一步的细节整段塞进 JSON——这些字段会随 M9/M10 演进，拆成列意味着
  每加一个字段就一次迁移。

与 ``AnswerStore`` 并存而不是合并：一次运行可能包含多次作答（每轮一次），
而 ``answers`` 表记录的是"某一版答案"。两者的主键粒度不同，硬合会让
"这次运行答了几轮"变成一个需要 count 的派生量。
"""

from __future__ import annotations

import json
import sqlite3
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from paper_evidence_qa.ids import random_id

if TYPE_CHECKING:  # pragma: no cover - 仅类型检查用
    from paper_evidence_qa.agent.graph import RunOutcome

_SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    run_id       TEXT PRIMARY KEY,
    question     TEXT NOT NULL,
    kb_version   TEXT,
    mode         TEXT,
    stop_reason  TEXT NOT NULL,
    rounds       INTEGER NOT NULL,
    tool_calls   INTEGER NOT NULL,
    tokens       INTEGER NOT NULL,
    refused      INTEGER NOT NULL,
    answer_json  TEXT,
    trace_json   TEXT NOT NULL,
    created_at   TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_runs_question ON runs(question);
CREATE INDEX IF NOT EXISTS idx_runs_created  ON runs(created_at);
CREATE INDEX IF NOT EXISTS idx_runs_stop     ON runs(stop_reason);
"""

RUN_ID_PREFIX = "run"
"""``run_`` 前缀，与既有前缀（ppr/chk/evd/clm/kb/rcd/ans）区分。"""


class RunStore:
    """运行轨迹的持久化。与 ``KBStore`` / ``AnswerStore`` 共用一个库文件。"""

    def __init__(self, db_path: Path | str) -> None:
        # 跨线程复用：FastAPI 线程池会让同一会话的上下文落在不同线程上，
        # 默认 check_same_thread=True 会抛 ProgrammingError（sqlite3.threadsafety==3 可安全共享）。
        self._conn = sqlite3.connect(str(db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.executescript(_SCHEMA)
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> "RunStore":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    def save(
        self,
        outcome: "RunOutcome",
        *,
        kb_version: str | None = None,
        mode: str | None = None,
        created_at: datetime | None = None,
    ) -> str:
        run_id = random_id(RUN_ID_PREFIX)
        state = outcome.state
        answer = outcome.answer
        stamp = (created_at or datetime.now(UTC)).astimezone(UTC)

        with self._conn:
            self._conn.execute(
                """
                INSERT INTO runs
                    (run_id, question, kb_version, mode, stop_reason, rounds,
                     tool_calls, tokens, refused, answer_json, trace_json, created_at)
                VALUES (?,?,?,?,?,?,?,?,?,?,?,?)
                """,
                (
                    run_id,
                    state.question,
                    kb_version,
                    mode,
                    outcome.stop_reason.value,
                    state.rounds_started,
                    state.tool_calls,
                    state.tokens_used,
                    1 if (answer is not None and answer.refused) else 0,
                    answer.model_dump_json() if answer is not None else None,
                    _dump_trace(outcome),
                    stamp.isoformat(),
                ),
            )
        return run_id

    def load(self, run_id: str) -> dict[str, Any]:
        row = self._conn.execute(
            "SELECT * FROM runs WHERE run_id = ?", (run_id,)
        ).fetchone()
        if row is None:
            raise KeyError(f"没有这次运行记录：{run_id}")
        return dict(row)

    def list_recent(self, limit: int = 20) -> list[dict[str, Any]]:
        rows = self._conn.execute(
            "SELECT * FROM runs ORDER BY created_at DESC, rowid DESC LIMIT ?",
            (limit,),
        ).fetchall()
        return [dict(row) for row in rows]

    def count(self) -> int:
        return int(self._conn.execute("SELECT COUNT(*) FROM runs").fetchone()[0])


def _dump_trace(outcome: "RunOutcome") -> str:
    state = outcome.state
    payload = {
        "budget": {
            "max_rounds": state.budget.max_rounds,
            "max_tool_calls": state.budget.max_tool_calls,
            "max_tokens": state.budget.max_tokens,
        },
        "steps": [asdict(step) for step in state.steps],
        "judgments": [item.model_dump(mode="json") for item in outcome.judgments],
    }
    return json.dumps(payload, ensure_ascii=False)


__all__ = ["RUN_ID_PREFIX", "RunStore"]
