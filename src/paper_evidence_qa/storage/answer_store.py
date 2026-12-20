"""回答落库（M8）。

为什么必须落库而不是只返回内存对象：M11 要复算"引用可定位率"，M10 要回答
"上周那个问题当时是怎么答的"。内存对象跑完就没了，评估报告就失去了对照基准。

为什么存 JSON 而不拆成列：``Answer`` 契约会随 M9 演进（加多轮、加预算字段）。
拆列意味着每加一个字段就要一次迁移；整段 JSON 保真存下来，读取时按当前契约
反序列化即可，向量化的部分（question / kb_version / mode）才单独成列供检索。

重复提问会存两条，不是"更新"。同一个问题答两次得到不同结果，本身就是
需要被发现的现象（温度、模型版本、库版本变化），覆盖掉就再也看不见了。
"""

from __future__ import annotations

import json
import sqlite3
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from paper_evidence_qa.ids import random_id

if TYPE_CHECKING:  # pragma: no cover - 仅类型检查用
    from paper_evidence_qa.generation.service import AnswerResult

_SCHEMA = """
CREATE TABLE IF NOT EXISTS answers (
    answer_id         TEXT PRIMARY KEY,
    question          TEXT NOT NULL,
    kb_version        TEXT,
    mode              TEXT,
    refused           INTEGER NOT NULL,
    answer_json       TEXT NOT NULL,
    evidence_json     TEXT NOT NULL,
    model             TEXT,
    prompt_tokens     INTEGER NOT NULL DEFAULT 0,
    completion_tokens INTEGER NOT NULL DEFAULT 0,
    created_at        TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_answers_question ON answers(question);
CREATE INDEX IF NOT EXISTS idx_answers_created  ON answers(created_at);
"""

ANSWER_ID_PREFIX = "ans"
"""``Answer`` 在 M1 契约里没有自己的标识（它是返回值而非实体）。落库时才需要主键，
用 ``ans_`` 前缀与既有前缀（ppr/chk/evd/clm/kb/rcd）区分。"""


class AnswerStore:
    """回答的持久化。与 ``KBStore`` 共用一个库文件，各管各的表。"""

    def __init__(self, db_path: Path | str) -> None:
        # 跨线程复用：FastAPI 线程池会让同一会话的上下文落在不同线程上，
        # 默认 check_same_thread=True 会抛 ProgrammingError（sqlite3.threadsafety==3 可安全共享）。
        self._conn = sqlite3.connect(str(db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.executescript(_SCHEMA)
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> "AnswerStore":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    def save(
        self,
        result: "AnswerResult",
        *,
        kb_version: str | None = None,
        mode: str | None = None,
        asked_at: datetime | None = None,
    ) -> str:
        """写入一次问答，返回 ``answer_id``。

        ``asked_at`` 用 ``AnswerResult.asked_at`` 即可；单独开放这个参数是为了
        让历史数据回放时能写入真实时间而不是导入时间。
        """
        answer_id = random_id(ANSWER_ID_PREFIX)
        created_at = (asked_at or result.asked_at or datetime.now(UTC)).astimezone(UTC)
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO answers
                    (answer_id, question, kb_version, mode, refused, answer_json,
                     evidence_json, model, prompt_tokens, completion_tokens, created_at)
                VALUES (?,?,?,?,?,?,?,?,?,?,?)
                """,
                (
                    answer_id,
                    result.answer.question,
                    kb_version,
                    mode,
                    1 if result.answer.refused else 0,
                    result.answer.model_dump_json(),
                    _dump_evidence(result),
                    result.model,
                    result.prompt_tokens,
                    result.completion_tokens,
                    created_at.isoformat(),
                ),
            )
        return answer_id

    def load(self, answer_id: str) -> dict[str, Any]:
        row = self._conn.execute(
            "SELECT * FROM answers WHERE answer_id = ?", (answer_id,)
        ).fetchone()
        if row is None:
            raise KeyError(f"没有这个回答记录：{answer_id}")
        return dict(row)

    def list_recent(self, limit: int = 20) -> list[dict[str, Any]]:
        rows = self._conn.execute(
            "SELECT * FROM answers ORDER BY created_at DESC, rowid DESC LIMIT ?",
            (limit,),
        ).fetchall()
        return [dict(row) for row in rows]

    def count(self) -> int:
        return int(self._conn.execute("SELECT COUNT(*) FROM answers").fetchone()[0])


def _dump_evidence(result: "AnswerResult") -> str:
    return json.dumps(
        [item.model_dump(mode="json") for item in result.evidence],
        ensure_ascii=False,
    )


__all__ = ["ANSWER_ID_PREFIX", "AnswerStore"]
