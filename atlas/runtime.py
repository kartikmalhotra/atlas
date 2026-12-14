"""Runtime facade.

Assembles the model client, the agent registry, the orchestration graph, the
objective manager and durable checkpointing, and exposes the three things a
caller needs: submit an objective, execute it, resume it.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Any, AsyncIterator, Awaitable, Callable

from .config import Settings, has_credentials
from .deliverable import Deliverable
from .engine import AtlasEngine, AtlasState
from .events import Event, EventBus
from .llm import LLM, build_llm
from .models import Objective, ObjectiveStatus, Plan, TaskRun, Usage
from .objective_manager import ObjectiveManager
from .registry import AgentRegistry, build_registry

RECURSION_LIMIT = 240


@dataclass(slots=True)
class RunResult:
    objective: Objective
    status: ObjectiveStatus
    plan: Plan | None = None
    runs: dict[str, TaskRun] = field(default_factory=dict)
    deliverable: Deliverable | None = None
    usage: Usage = field(default_factory=Usage)
    halt_reason: str = ""

    @property
    def report_path(self) -> str | None:
        return self.deliverable.path if self.deliverable else None

    def summary(self) -> str:
        counts: dict[str, int] = {}
        for run in self.runs.values():
            counts[run.status.value] = counts.get(run.status.value, 0) + 1
        tally = ", ".join(f"{v} {k}" for k, v in sorted(counts.items()))
        return (
            f"{self.status.value}: {tally or 'no tasks'}; "
            f"{self.usage.calls} model calls; ${self.usage.cost_usd:.2f}"
        )


class AtlasRuntime:
    def __init__(
        self,
        settings: Settings | None = None,
        *,
        pack: str = "market_intel",
        llm: LLM | None = None,
        bus: EventBus | None = None,
    ) -> None:
        self.settings = settings or Settings.from_env()
        self.settings.ensure_dirs()
        if llm is None and not self.settings.offline and not has_credentials():
            raise RuntimeError(
                "No Anthropic credentials found. Export ANTHROPIC_API_KEY, or run with "
                "--offline to exercise the orchestration engine without a model."
            )
        self.llm: LLM = llm or build_llm(self.settings.offline)
        self.bus = bus or EventBus()
        self.registry: AgentRegistry = build_registry(self.llm, self.settings, pack)
        self.manager = ObjectiveManager(self.settings, self.bus)
        self.engine = AtlasEngine(
            llm=self.llm, registry=self.registry, settings=self.settings, bus=self.bus
        )

    # ------------------------------------------------------------- lifecycle

    async def submit(self, prompt: str, context: dict[str, Any] | None = None) -> Objective:
        return await self.manager.create(prompt, context)

    async def execute(
        self,
        objective: Objective,
        *,
        on_event: Callable[[Event], Awaitable[None] | None] | None = None,
        durable: bool = True,
    ) -> RunResult:
        if on_event is not None:
            self.bus.add_subscriber(on_event)

        objective = await self.manager.set_status(objective, ObjectiveStatus.PLANNING)
        initial: AtlasState = {"objective": objective}
        return await self._drive(objective, initial, durable=durable)

    async def resume(self, objective_id: str, *, durable: bool = True) -> RunResult:
        objective = await self.manager.get(objective_id)
        if objective is None:
            raise KeyError(f"unknown objective {objective_id}")
        return await self._drive(objective, None, durable=durable)

    # ----------------------------------------------------------------- inner

    @asynccontextmanager
    async def _checkpointer(self, durable: bool) -> AsyncIterator[Any]:
        if not durable:
            yield None
            return
        from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

        async with AsyncSqliteSaver.from_conn_string(str(self.settings.checkpoint_path)) as saver:
            yield saver

    async def _drive(
        self, objective: Objective, initial: AtlasState | None, *, durable: bool
    ) -> RunResult:
        config = {
            "configurable": {"thread_id": objective.id},
            "recursion_limit": RECURSION_LIMIT,
        }
        final: dict[str, Any] = {}

        async with self._checkpointer(durable) as saver:
            app = self.engine.compile(checkpointer=saver)
            try:
                async for snapshot in app.astream(initial, config, stream_mode="values"):
                    final = snapshot
                    await self._persist(snapshot)
            except Exception as exc:  # noqa: BLE001 - surfaced as a failed objective
                failed = await self.manager.set_status(
                    final.get("objective", objective),
                    ObjectiveStatus.FAILED,
                    error=f"{type(exc).__name__}: {exc}",
                )
                return RunResult(
                    objective=failed,
                    status=ObjectiveStatus.FAILED,
                    plan=final.get("plan"),
                    runs=final.get("runs") or {},
                    usage=final.get("usage") or Usage(),
                    halt_reason=str(exc),
                )

        result_objective: Objective = final.get("objective") or objective
        result = RunResult(
            objective=result_objective,
            status=result_objective.status,
            plan=final.get("plan"),
            runs=final.get("runs") or {},
            deliverable=final.get("deliverable"),
            usage=final.get("usage") or Usage(),
            halt_reason=final.get("halt_reason") or "",
        )
        await self._persist(final)
        return result

    async def _persist(self, snapshot: dict[str, Any]) -> None:
        objective = snapshot.get("objective")
        if objective is None:
            return
        await self.manager.checkpoint(
            objective,
            plan=snapshot.get("plan"),
            runs=snapshot.get("runs"),
            usage=snapshot.get("usage"),
        )

    # ------------------------------------------------------------ inspection

    async def plan_only(self, prompt: str, context: dict[str, Any] | None = None) -> Plan:
        """Produce and validate a plan without executing it."""
        objective = Objective(prompt=prompt, context=context or {})
        plan, usage, _ = await self.engine.planner.plan(objective)
        return plan

    def agent_catalogue(self) -> str:
        return self.registry.catalog()
