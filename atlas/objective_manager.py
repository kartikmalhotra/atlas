"""Objective lifecycle.

Accepts natural-language objectives, creates the execution record, tracks
status and holds the execution context that survives a process restart.
"""

from __future__ import annotations

from typing import Any

from .config import Settings
from .events import Event, EventBus, EventType
from .models import (
    Objective,
    ObjectiveStatus,
    Plan,
    TERMINAL_OBJECTIVE_STATUS,
    TaskRun,
    Usage,
    new_id,
    now,
)
from .store import Store


class ObjectiveManager:
    def __init__(self, settings: Settings, bus: EventBus, store: Store | None = None) -> None:
        self.settings = settings
        self.bus = bus
        self.store = store or Store(settings.db_path)
        self.bus.add_subscriber(self._persist_event)

    async def _persist_event(self, event: Event) -> None:
        await self.store.append_event(event)

    async def create(self, prompt: str, context: dict[str, Any] | None = None) -> Objective:
        prompt = (prompt or "").strip()
        if len(prompt) < 12:
            raise ValueError("an objective needs at least a sentence of detail")
        objective = Objective(id=new_id("obj"), prompt=prompt, context=context or {})
        await self.store.save_objective(objective)
        await self.bus.emit(
            Event(
                objective_id=objective.id,
                type=EventType.OBJECTIVE_CREATED,
                message=prompt[:200],
                data={"context": objective.context},
            )
        )
        return objective

    async def get(self, objective_id: str) -> Objective | None:
        return await self.store.get_objective(objective_id)

    async def list(self, limit: int = 50) -> list[Objective]:
        return await self.store.list_objectives(limit)

    async def set_status(
        self, objective: Objective, status: ObjectiveStatus, error: str | None = None
    ) -> Objective:
        updated = objective.model_copy(
            update={
                "status": status,
                "error": error or objective.error,
                "updated_at": now(),
                "finished_at": now() if status in TERMINAL_OBJECTIVE_STATUS else None,
            }
        )
        await self.store.save_objective(updated)
        await self.bus.emit(
            Event(
                objective_id=objective.id,
                type=EventType.OBJECTIVE_STATUS,
                message=status.value,
                data={"error": error} if error else {},
            )
        )
        return updated

    async def checkpoint(
        self,
        objective: Objective,
        *,
        plan: Plan | None = None,
        runs: dict[str, TaskRun] | None = None,
        usage: Usage | None = None,
    ) -> None:
        """Persist the externally visible state of a run."""
        if usage is not None:
            objective = objective.model_copy(update={"usage": usage, "updated_at": now()})
        await self.store.save_objective(objective)
        if plan is not None:
            await self.store.save_plan(plan)
        if runs:
            await self.store.save_runs(objective.id, runs)

    async def events(self, objective_id: str, limit: int = 2000) -> list[dict[str, Any]]:
        return await self.store.get_events(objective_id, limit)

    async def runs(self, objective_id: str) -> dict[str, TaskRun]:
        return await self.store.get_runs(objective_id)

    async def plan(self, objective_id: str) -> Plan | None:
        return await self.store.latest_plan(objective_id)
