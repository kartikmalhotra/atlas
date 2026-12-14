"""Execution event stream: one append-only log per objective."""

from __future__ import annotations

import asyncio
from collections import defaultdict
from datetime import datetime
from enum import Enum
from typing import Any, Awaitable, Callable

from pydantic import BaseModel, Field

from .models import Usage, new_id, now


class EventType(str, Enum):
    OBJECTIVE_CREATED = "objective.created"
    OBJECTIVE_STATUS = "objective.status"
    OBJECTIVE_FINISHED = "objective.finished"
    PLAN_STARTED = "plan.started"
    PLAN_READY = "plan.ready"
    PLAN_REJECTED = "plan.rejected"
    REPLAN_STARTED = "replan.started"
    SCHEDULE_WAVE = "schedule.wave"
    TASK_DISPATCHED = "task.dispatched"
    TASK_STARTED = "task.started"
    TASK_RETRY = "task.retry"
    TASK_SUCCEEDED = "task.succeeded"
    TASK_DEGRADED = "task.degraded"
    TASK_FAILED = "task.failed"
    TASK_SKIPPED = "task.skipped"
    TASK_BLOCKED = "task.blocked"
    EVALUATION = "task.evaluated"
    ARTIFACT_WRITTEN = "artifact.written"
    LLM_CALL = "llm.call"
    BUDGET_WARNING = "budget.warning"
    ENGINE_ERROR = "engine.error"
    DELIVERABLE_READY = "deliverable.ready"


class Event(BaseModel):
    id: str = Field(default_factory=lambda: new_id("evt"))
    objective_id: str
    type: EventType
    at: datetime = Field(default_factory=now)
    task_id: str | None = None
    agent_id: str | None = None
    message: str = ""
    data: dict[str, Any] = Field(default_factory=dict)
    usage: Usage | None = None

    def line(self) -> str:
        stamp = self.at.strftime("%H:%M:%S")
        who = f" [{self.task_id}]" if self.task_id else ""
        return f"{stamp} {self.type.value}{who} {self.message}".rstrip()


Subscriber = Callable[[Event], Awaitable[None] | None]


class EventBus:
    """Fan-out of events to live subscribers plus an in-memory replay log.

    Subscribers never block the engine: a slow consumer drops frames rather
    than stalling task execution.
    """

    def __init__(self, history_limit: int = 5000) -> None:
        self._log: dict[str, list[Event]] = defaultdict(list)
        self._queues: dict[str, list[asyncio.Queue[Event | None]]] = defaultdict(list)
        self._subscribers: list[Subscriber] = []
        self._history_limit = history_limit
        self._lock = asyncio.Lock()

    def add_subscriber(self, fn: Subscriber) -> None:
        self._subscribers.append(fn)

    async def emit(self, event: Event) -> None:
        async with self._lock:
            log = self._log[event.objective_id]
            log.append(event)
            if len(log) > self._history_limit:
                del log[: len(log) - self._history_limit]
            queues = list(self._queues.get(event.objective_id, ()))
        for q in queues:
            try:
                q.put_nowait(event)
            except asyncio.QueueFull:
                pass
        for fn in self._subscribers:
            try:
                result = fn(event)
                if asyncio.iscoroutine(result):
                    await result
            except Exception:
                pass

    def history(self, objective_id: str) -> list[Event]:
        return list(self._log.get(objective_id, ()))

    async def subscribe(self, objective_id: str, replay: bool = True) -> asyncio.Queue[Event | None]:
        q: asyncio.Queue[Event | None] = asyncio.Queue(maxsize=512)
        async with self._lock:
            if replay:
                for ev in self._log.get(objective_id, ()):
                    try:
                        q.put_nowait(ev)
                    except asyncio.QueueFull:
                        break
            self._queues[objective_id].append(q)
        return q

    async def unsubscribe(self, objective_id: str, q: asyncio.Queue[Event | None]) -> None:
        async with self._lock:
            if q in self._queues.get(objective_id, []):
                self._queues[objective_id].remove(q)

    async def close(self, objective_id: str) -> None:
        async with self._lock:
            queues = list(self._queues.get(objective_id, ()))
        for q in queues:
            try:
                q.put_nowait(None)
            except asyncio.QueueFull:
                pass


class Reporter:
    """Convenience wrapper so engine code emits events in one line."""

    def __init__(self, bus: EventBus, objective_id: str) -> None:
        self.bus = bus
        self.objective_id = objective_id

    async def __call__(
        self,
        type: EventType,
        message: str = "",
        *,
        task_id: str | None = None,
        agent_id: str | None = None,
        usage: Usage | None = None,
        **data: Any,
    ) -> Event:
        event = Event(
            objective_id=self.objective_id,
            type=type,
            message=message,
            task_id=task_id,
            agent_id=agent_id,
            usage=usage,
            data=data,
        )
        await self.bus.emit(event)
        return event
