"""SQLite persistence for objectives, task runs, plans and events."""

from __future__ import annotations

import asyncio
import json
import sqlite3
from pathlib import Path
from typing import Any

from .events import Event
from .models import Objective, ObjectiveStatus, Plan, TaskRun, Usage

SCHEMA = """
CREATE TABLE IF NOT EXISTS objectives (
    id TEXT PRIMARY KEY,
    prompt TEXT NOT NULL,
    context TEXT NOT NULL DEFAULT '{}',
    status TEXT NOT NULL,
    plan_version INTEGER NOT NULL DEFAULT 0,
    replan_count INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    finished_at TEXT,
    usage TEXT NOT NULL DEFAULT '{}',
    deliverable_path TEXT,
    error TEXT
);
CREATE TABLE IF NOT EXISTS plans (
    objective_id TEXT NOT NULL,
    version INTEGER NOT NULL,
    payload TEXT NOT NULL,
    created_at TEXT NOT NULL,
    PRIMARY KEY (objective_id, version)
);
CREATE TABLE IF NOT EXISTS task_runs (
    objective_id TEXT NOT NULL,
    task_id TEXT NOT NULL,
    capability TEXT NOT NULL,
    agent_id TEXT,
    status TEXT NOT NULL,
    attempts INTEGER NOT NULL DEFAULT 0,
    score REAL,
    error TEXT,
    payload TEXT NOT NULL,
    PRIMARY KEY (objective_id, task_id)
);
CREATE TABLE IF NOT EXISTS events (
    id TEXT PRIMARY KEY,
    objective_id TEXT NOT NULL,
    seq INTEGER,
    type TEXT NOT NULL,
    at TEXT NOT NULL,
    task_id TEXT,
    agent_id TEXT,
    message TEXT,
    data TEXT NOT NULL DEFAULT '{}'
);
CREATE INDEX IF NOT EXISTS events_objective ON events (objective_id, at);
CREATE INDEX IF NOT EXISTS runs_objective ON task_runs (objective_id);
"""


class Store:
    """Thin synchronous SQLite layer, awaited from the engine via threads."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = asyncio.Lock()
        with self._connect() as conn:
            conn.executescript(SCHEMA)

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.path, timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        return conn

    # ------------------------------------------------------------ objectives

    def save_objective_sync(self, objective: Objective) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO objectives (id, prompt, context, status, plan_version,
                    replan_count, created_at, updated_at, finished_at, usage,
                    deliverable_path, error)
                VALUES (?,?,?,?,?,?,?,?,?,?,?,?)
                ON CONFLICT(id) DO UPDATE SET
                    status=excluded.status,
                    plan_version=excluded.plan_version,
                    replan_count=excluded.replan_count,
                    updated_at=excluded.updated_at,
                    finished_at=excluded.finished_at,
                    usage=excluded.usage,
                    deliverable_path=excluded.deliverable_path,
                    error=excluded.error
                """,
                (
                    objective.id,
                    objective.prompt,
                    json.dumps(objective.context, default=str),
                    objective.status.value,
                    objective.plan_version,
                    objective.replan_count,
                    objective.created_at.isoformat(),
                    objective.updated_at.isoformat(),
                    objective.finished_at.isoformat() if objective.finished_at else None,
                    objective.usage.model_dump_json(),
                    objective.deliverable_path,
                    objective.error,
                ),
            )

    async def save_objective(self, objective: Objective) -> None:
        async with self._lock:
            await asyncio.to_thread(self.save_objective_sync, objective)

    def get_objective_sync(self, objective_id: str) -> Objective | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM objectives WHERE id = ?", (objective_id,)
            ).fetchone()
        return _row_to_objective(row) if row else None

    async def get_objective(self, objective_id: str) -> Objective | None:
        return await asyncio.to_thread(self.get_objective_sync, objective_id)

    def list_objectives_sync(self, limit: int = 50) -> list[Objective]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM objectives ORDER BY created_at DESC LIMIT ?", (limit,)
            ).fetchall()
        return [_row_to_objective(r) for r in rows]

    async def list_objectives(self, limit: int = 50) -> list[Objective]:
        return await asyncio.to_thread(self.list_objectives_sync, limit)

    # ----------------------------------------------------------------- plans

    async def save_plan(self, plan: Plan) -> None:
        def _write() -> None:
            with self._connect() as conn:
                conn.execute(
                    "INSERT OR REPLACE INTO plans (objective_id, version, payload, created_at) "
                    "VALUES (?,?,?,?)",
                    (
                        plan.objective_id,
                        plan.version,
                        plan.model_dump_json(),
                        plan.created_at.isoformat(),
                    ),
                )

        async with self._lock:
            await asyncio.to_thread(_write)

    async def latest_plan(self, objective_id: str) -> Plan | None:
        def _read() -> Plan | None:
            with self._connect() as conn:
                row = conn.execute(
                    "SELECT payload FROM plans WHERE objective_id = ? "
                    "ORDER BY version DESC LIMIT 1",
                    (objective_id,),
                ).fetchone()
            return Plan.model_validate_json(row["payload"]) if row else None

        return await asyncio.to_thread(_read)

    # ------------------------------------------------------------- task runs

    async def save_runs(self, objective_id: str, runs: dict[str, TaskRun]) -> None:
        def _write() -> None:
            with self._connect() as conn:
                conn.executemany(
                    """
                    INSERT OR REPLACE INTO task_runs (objective_id, task_id, capability,
                        agent_id, status, attempts, score, error, payload)
                    VALUES (?,?,?,?,?,?,?,?,?)
                    """,
                    [
                        (
                            objective_id,
                            run.task_id,
                            run.capability,
                            run.agent_id,
                            run.status.value,
                            run.attempt_count,
                            run.evaluation.score if run.evaluation else None,
                            run.error,
                            run.model_dump_json(),
                        )
                        for run in runs.values()
                    ],
                )

        async with self._lock:
            await asyncio.to_thread(_write)

    async def get_runs(self, objective_id: str) -> dict[str, TaskRun]:
        def _read() -> dict[str, TaskRun]:
            with self._connect() as conn:
                rows = conn.execute(
                    "SELECT payload FROM task_runs WHERE objective_id = ?", (objective_id,)
                ).fetchall()
            runs = [TaskRun.model_validate_json(r["payload"]) for r in rows]
            return {r.task_id: r for r in runs}

        return await asyncio.to_thread(_read)

    # ---------------------------------------------------------------- events

    async def append_event(self, event: Event) -> None:
        def _write() -> None:
            with self._connect() as conn:
                conn.execute(
                    "INSERT OR REPLACE INTO events (id, objective_id, type, at, task_id, "
                    "agent_id, message, data) VALUES (?,?,?,?,?,?,?,?)",
                    (
                        event.id,
                        event.objective_id,
                        event.type.value,
                        event.at.isoformat(),
                        event.task_id,
                        event.agent_id,
                        event.message,
                        json.dumps(event.data, default=str),
                    ),
                )

        async with self._lock:
            await asyncio.to_thread(_write)

    async def get_events(self, objective_id: str, limit: int = 2000) -> list[dict[str, Any]]:
        def _read() -> list[dict[str, Any]]:
            with self._connect() as conn:
                rows = conn.execute(
                    "SELECT * FROM events WHERE objective_id = ? ORDER BY at LIMIT ?",
                    (objective_id, limit),
                ).fetchall()
            return [
                {
                    "id": r["id"],
                    "type": r["type"],
                    "at": r["at"],
                    "task_id": r["task_id"],
                    "agent_id": r["agent_id"],
                    "message": r["message"],
                    "data": json.loads(r["data"]),
                }
                for r in rows
            ]

        return await asyncio.to_thread(_read)


def _row_to_objective(row: sqlite3.Row) -> Objective:
    from datetime import datetime

    return Objective(
        id=row["id"],
        prompt=row["prompt"],
        context=json.loads(row["context"] or "{}"),
        status=ObjectiveStatus(row["status"]),
        plan_version=row["plan_version"],
        replan_count=row["replan_count"],
        created_at=datetime.fromisoformat(row["created_at"]),
        updated_at=datetime.fromisoformat(row["updated_at"]),
        finished_at=datetime.fromisoformat(row["finished_at"]) if row["finished_at"] else None,
        usage=Usage.model_validate_json(row["usage"] or "{}"),
        deliverable_path=row["deliverable_path"],
        error=row["error"],
    )
