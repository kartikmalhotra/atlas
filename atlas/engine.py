"""Orchestration engine.

A LangGraph state machine drives the run:

    plan -> schedule -> (run_task x N in parallel) -> reconcile -> ...
                 ^                                        |
                 +------------- more work ----------------+
                 |                                        |
              replan <---------- failure ------------------
                                                          |
                                                    synthesize -> END

`schedule` is the only place that decides what may run: it resolves
dependencies, evaluates conditions, expands fan-out, applies priority and
concurrency limits, and resolves every task input against the blackboard so
each dispatched task is self-contained. `reconcile` is the only place that
decides what happens next.
"""

from __future__ import annotations

import time
from datetime import datetime, timezone
from typing import Annotated, Any, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.types import Send

from .base_agent import AgentContext, AgentInputError
from .blackboard import Blackboard, MissingReference, evaluate_condition
from .config import Settings
from .deliverable import Deliverable, compose_deliverable
from .evaluator import Decision, Evaluator, decide, decide_after_error
from .events import EventBus, EventType, Reporter
from .llm import LLM
from .models import (
    Attempt,
    Evaluation,
    FailurePolicy,
    InputBinding,
    Objective,
    ObjectiveStatus,
    Plan,
    SATISFIED_TASK_STATUS,
    TaskRun,
    TaskSpec,
    TaskStatus,
    Usage,
    now,
)
from .planner import PlanRejected, Planner
from .registry import AgentRegistry, UnknownCapability


def merge_runs(left: dict[str, TaskRun] | None, right: dict[str, TaskRun] | None) -> dict[str, TaskRun]:
    merged = dict(left or {})
    merged.update(right or {})
    return merged


def merge_boards(left: Blackboard | None, right: Blackboard | None) -> Blackboard:
    if left is None:
        return right or Blackboard()
    if right is None:
        return left
    merged = Blackboard(
        artifacts={**left.artifacts, **right.artifacts},
        outputs={**left.outputs, **right.outputs},
    )
    return merged


def add_usage(left: Usage | None, right: Usage | None) -> Usage:
    return (left or Usage()) + (right or Usage())


class AtlasState(TypedDict, total=False):
    objective: Objective
    plan: Plan | None
    runs: Annotated[dict[str, TaskRun], merge_runs]
    board: Annotated[Blackboard, merge_boards]
    usage: Annotated[Usage, add_usage]
    wave: list[str]
    wave_inputs: dict[str, dict[str, Any]]
    replan_reason: str
    halt_reason: str
    deliverable: Deliverable | None
    status: ObjectiveStatus
    started_at: float


class TaskDispatch(TypedDict):
    objective: Objective
    task: TaskSpec
    inputs: dict[str, Any]
    quality_bar: float


class AtlasEngine:
    """Builds and runs the orchestration graph for one agent pack."""

    def __init__(
        self,
        *,
        llm: LLM,
        registry: AgentRegistry,
        settings: Settings,
        bus: EventBus | None = None,
    ) -> None:
        self.llm = llm
        self.registry = registry
        self.settings = settings
        self.bus = bus or EventBus()
        self.planner = Planner(llm, registry, settings)
        self.evaluator = Evaluator(llm, settings)
        self.graph = self._build()

    # ------------------------------------------------------------------ graph

    def _build(self) -> Any:
        builder: StateGraph = StateGraph(AtlasState)
        builder.add_node("plan", self._plan)
        builder.add_node("schedule", self._schedule)
        builder.add_node("run_task", self._run_task, input_schema=TaskDispatch)
        builder.add_node("reconcile", self._reconcile)
        builder.add_node("replan", self._replan)
        builder.add_node("synthesize", self._synthesize)

        builder.add_edge(START, "plan")
        builder.add_conditional_edges("plan", self._after_plan, ["schedule", "synthesize"])
        builder.add_conditional_edges(
            "schedule", self._dispatch, ["run_task", "reconcile"]
        )
        builder.add_edge("run_task", "reconcile")
        builder.add_conditional_edges(
            "reconcile", self._after_reconcile, ["schedule", "replan", "synthesize"]
        )
        builder.add_conditional_edges("replan", self._after_plan, ["schedule", "synthesize"])
        builder.add_edge("synthesize", END)
        return builder

    def compile(self, checkpointer: Any = None) -> Any:
        return self.graph.compile(checkpointer=checkpointer)

    def reporter(self, objective_id: str) -> Reporter:
        return Reporter(self.bus, objective_id)

    # ------------------------------------------------------------------ nodes

    async def _plan(self, state: AtlasState) -> dict[str, Any]:
        objective = state["objective"]
        report = self.reporter(objective.id)
        await report(EventType.PLAN_STARTED, f"decomposing: {objective.prompt[:120]}")

        board = Blackboard()
        board.put("objective", objective.prompt, producer="system", tags=["objective"])
        for key, value in (objective.context or {}).items():
            board.put(f"context.{key}", value, producer="system", tags=["context"])

        try:
            plan, usage, _ = await self.planner.plan(objective)
        except PlanRejected as exc:
            await report(EventType.PLAN_REJECTED, str(exc), faults=exc.faults)
            return {
                "status": ObjectiveStatus.FAILED,
                "halt_reason": f"planning failed: {exc}",
                "board": board,
                "started_at": time.monotonic(),
            }

        runs = {
            task.id: TaskRun(
                task_id=task.id, objective_id=objective.id, capability=task.capability
            )
            for task in plan.tasks
        }
        objective = objective.model_copy(
            update={"status": ObjectiveStatus.RUNNING, "plan_version": plan.version, "updated_at": now()}
        )
        await report(
            EventType.PLAN_READY,
            f"{len(plan.tasks)} tasks, {len(_roots(plan.tasks))} can start immediately",
            usage=usage,
            tasks=[t.id for t in plan.tasks],
            criteria=plan.success_criteria,
        )
        return {
            "objective": objective,
            "plan": plan,
            "runs": runs,
            "board": board,
            "usage": usage,
            "status": ObjectiveStatus.RUNNING,
            "started_at": time.monotonic(),
        }

    async def _schedule(self, state: AtlasState) -> dict[str, Any]:
        plan: Plan | None = state.get("plan")
        if plan is None:
            return {"wave": [], "halt_reason": "no plan"}

        objective = state["objective"]
        board = state.get("board") or Blackboard()
        runs = dict(state.get("runs") or {})
        report = self.reporter(objective.id)

        updates: dict[str, TaskRun] = {}
        new_tasks: list[TaskSpec] = []

        for _ in range(2):  # second pass picks up freshly expanded fan-out children
            specs = {t.id: t for t in plan.tasks + new_tasks}
            candidates: list[TaskSpec] = []

            for task_id, run in runs.items():
                if run.status is not TaskStatus.PENDING or task_id not in specs:
                    continue
                spec = specs[task_id]
                verdict = _dependency_verdict(spec, runs)
                if verdict == "blocked":
                    updates[task_id] = _finish(
                        run, TaskStatus.BLOCKED, error="an upstream task failed"
                    )
                    await report(EventType.TASK_BLOCKED, "upstream failure", task_id=task_id)
                    continue
                if verdict == "waiting":
                    continue
                if spec.condition and not evaluate_condition(
                    board, spec.condition.ref, spec.condition.op, spec.condition.value
                ):
                    updates[task_id] = _finish(run, TaskStatus.SKIPPED, error="condition not met")
                    await report(
                        EventType.TASK_SKIPPED,
                        f"condition {spec.condition.ref} {spec.condition.op} not met",
                        task_id=task_id,
                    )
                    continue
                candidates.append(spec)

            runs.update(updates)
            expanded = False
            for spec in list(candidates):
                if not spec.fanout_over:
                    continue
                children, parent_run, error = self._expand_fanout(spec, board, runs[spec.id])
                if error:
                    updates[spec.id] = _finish(runs[spec.id], TaskStatus.FAILED, error=error)
                    runs[spec.id] = updates[spec.id]
                    await report(EventType.TASK_FAILED, error, task_id=spec.id)
                    candidates.remove(spec)
                    continue
                new_tasks.extend(children)
                for child in children:
                    runs[child.id] = TaskRun(
                        task_id=child.id,
                        objective_id=objective.id,
                        capability=child.capability,
                    )
                    updates[child.id] = runs[child.id]
                updates[spec.id] = parent_run
                runs[spec.id] = parent_run
                candidates.remove(spec)
                expanded = True
                await report(
                    EventType.SCHEDULE_WAVE,
                    f"fan-out {spec.id} -> {len(children)} parallel tasks",
                    task_id=spec.id,
                    children=[c.id for c in children],
                )
            if not expanded:
                break

        if new_tasks:
            plan = plan.model_copy(update={"tasks": plan.tasks + new_tasks})

        candidates.sort(key=lambda t: (-t.priority, t.id))
        wave: list[str] = []
        wave_inputs: dict[str, dict[str, Any]] = {}
        group_used: dict[str, int] = {}
        running = sum(1 for r in runs.values() if r.status is TaskStatus.RUNNING and not _is_parent(r, plan))

        for spec in candidates:
            if len(wave) + running >= self.settings.max_concurrency:
                break
            group_cap = self.settings.limit_for(spec.concurrency_group)
            if group_used.get(spec.concurrency_group, 0) >= group_cap:
                continue
            try:
                resolved = self._resolve_inputs(spec, board, objective)
            except MissingReference as exc:
                message = (
                    f"input '{exc.args[0] if exc.args else '?'}' could not be resolved from the "
                    f"blackboard"
                )
                updates[spec.id] = _finish(runs[spec.id], TaskStatus.FAILED, error=message)
                await report(EventType.TASK_FAILED, message, task_id=spec.id)
                continue
            if not self.registry.has_capability(spec.capability):
                message = f"no agent provides capability '{spec.capability}'"
                updates[spec.id] = _finish(runs[spec.id], TaskStatus.FAILED, error=message)
                await report(EventType.TASK_FAILED, message, task_id=spec.id)
                continue

            wave.append(spec.id)
            wave_inputs[spec.id] = resolved
            group_used[spec.concurrency_group] = group_used.get(spec.concurrency_group, 0) + 1
            agent = self.registry.resolve(spec.capability)
            updates[spec.id] = runs[spec.id].model_copy(
                update={
                    "status": TaskStatus.RUNNING,
                    "agent_id": agent.id,
                    "started_at": runs[spec.id].started_at or now(),
                }
            )
            await report(
                EventType.TASK_DISPATCHED,
                f"{spec.capability} -> {agent.id}",
                task_id=spec.id,
                agent_id=agent.id,
            )

        if wave:
            await report(
                EventType.SCHEDULE_WAVE,
                f"dispatching {len(wave)} task(s): {', '.join(wave)}",
                wave=wave,
            )

        return {
            "plan": plan,
            "runs": updates,
            "wave": wave,
            "wave_inputs": wave_inputs,
        }

    async def _run_task(self, payload: TaskDispatch) -> dict[str, Any]:
        objective = payload["objective"]
        spec = payload["task"]
        report = self.reporter(objective.id)

        try:
            agent = self.registry.resolve(spec.capability)
        except UnknownCapability as exc:
            run = TaskRun(
                task_id=spec.id, objective_id=objective.id, capability=spec.capability
            )
            return {"runs": {spec.id: _finish(run, TaskStatus.FAILED, error=str(exc))}}

        agent_spec = self.registry.spec(agent.id)
        run = TaskRun(
            task_id=spec.id,
            objective_id=objective.id,
            capability=spec.capability,
            agent_id=agent.id,
            status=TaskStatus.RUNNING,
            started_at=now(),
        )
        board = Blackboard()
        total = Usage()
        critique: Evaluation | None = None

        for attempt_no in range(1, spec.max_attempts + 1):
            started = now()
            await report(
                EventType.TASK_STARTED,
                f"attempt {attempt_no}/{spec.max_attempts}",
                task_id=spec.id,
                agent_id=agent.id,
            )
            ctx = AgentContext(
                objective=objective,
                task=spec,
                inputs=payload["inputs"],
                board=board,
                attempt=attempt_no,
                critique=critique,
                llm=self.llm,
            )
            try:
                result = await agent.run(ctx)
            except Exception as exc:  # noqa: BLE001 - classified by policy
                total = total + Usage()
                run.attempts.append(
                    Attempt(
                        number=attempt_no,
                        agent_id=agent.id,
                        started_at=started,
                        finished_at=now(),
                        error=f"{type(exc).__name__}: {exc}",
                    )
                )
                action = decide_after_error(spec, run, exc)
                await report(
                    EventType.TASK_RETRY if action is Decision.RETRY else EventType.TASK_FAILED,
                    f"{type(exc).__name__}: {exc}",
                    task_id=spec.id,
                    agent_id=agent.id,
                )
                if action is Decision.RETRY:
                    critique = Evaluation(
                        score=0.0,
                        reasoning="the previous attempt raised an error",
                        issues=[f"{type(exc).__name__}: {exc}"],
                        suggestions=["Avoid whatever caused the error and complete the task."],
                        evaluated_by="runtime",
                    )
                    continue
                status = TaskStatus.DEGRADED if action is Decision.DEGRADE else TaskStatus.FAILED
                run.usage = total
                return {
                    "runs": {spec.id: _finish(run, status, error=f"{type(exc).__name__}: {exc}")},
                    "usage": total,
                }

            payload_json = result.payload()
            total = total + result.usage

            evaluation, eval_usage = await self.evaluator.evaluate(
                objective=objective,
                task=spec,
                spec=agent_spec,
                payload=payload_json,
                citations=result.citations,
            )
            total = total + eval_usage
            run.attempts.append(
                Attempt(
                    number=attempt_no,
                    agent_id=agent.id,
                    started_at=started,
                    finished_at=now(),
                    evaluation=evaluation,
                    usage=result.usage + eval_usage,
                )
            )
            await report(
                EventType.EVALUATION,
                f"score {evaluation.score:.2f} vs bar {spec.quality_bar:.2f} "
                f"({evaluation.evaluated_by})",
                task_id=spec.id,
                agent_id=agent.id,
                score=evaluation.score,
                issues=evaluation.issues,
            )

            action = decide(spec, run, evaluation)
            if action is Decision.RETRY:
                critique = evaluation
                await report(
                    EventType.TASK_RETRY,
                    f"below quality bar, revising: {'; '.join(evaluation.issues[:2])}",
                    task_id=spec.id,
                    agent_id=agent.id,
                )
                continue

            if action is Decision.FAIL:
                run.usage = total
                run.evaluation = evaluation
                await report(
                    EventType.TASK_FAILED,
                    f"quality bar not met after {attempt_no} attempts",
                    task_id=spec.id,
                    agent_id=agent.id,
                )
                return {
                    "runs": {
                        spec.id: _finish(
                            run,
                            TaskStatus.FAILED,
                            error=f"quality {evaluation.score:.2f} < bar {spec.quality_bar:.2f}: "
                            f"{'; '.join(evaluation.issues[:3])}",
                        )
                    },
                    "usage": total,
                }

            status = TaskStatus.SUCCEEDED if action is Decision.ACCEPT else TaskStatus.DEGRADED
            key = board.put_task_output(spec.id, payload_json)
            if result.citations:
                board.put(
                    f"sources.{spec.id}",
                    result.citations,
                    producer=spec.id,
                    tags=["sources"],
                )
            run.usage = total
            run.output = payload_json
            run.output_key = key
            run.evaluation = evaluation
            await report(
                EventType.TASK_SUCCEEDED if action is Decision.ACCEPT else EventType.TASK_DEGRADED,
                f"{agent.id} finished in {attempt_no} attempt(s)",
                task_id=spec.id,
                agent_id=agent.id,
                usage=total,
                score=evaluation.score,
            )
            return {
                "runs": {spec.id: _finish(run, status)},
                "board": board,
                "usage": total,
            }

        run.usage = total
        return {
            "runs": {spec.id: _finish(run, TaskStatus.FAILED, error="attempts exhausted")},
            "usage": total,
        }

    async def _reconcile(self, state: AtlasState) -> dict[str, Any]:
        plan: Plan | None = state.get("plan")
        objective = state["objective"]
        runs = dict(state.get("runs") or {})
        board = state.get("board") or Blackboard()
        usage = state.get("usage") or Usage()
        report = self.reporter(objective.id)
        updates: dict[str, TaskRun] = {}
        board_update = Blackboard()

        if plan is None:
            return {"halt_reason": state.get("halt_reason") or "no plan"}

        specs = plan.by_id()

        for task_id, spec in specs.items():
            if not spec.fanout_over:
                continue
            run = runs.get(task_id)
            if run is None or run.status is not TaskStatus.RUNNING:
                continue
            children = [t for t in plan.tasks if t.parent_task == task_id]
            child_runs = [runs[c.id] for c in children if c.id in runs]
            if not child_runs or any(r.status not in _TERMINAL for r in child_runs):
                continue
            good = [r for r in child_runs if r.status in SATISFIED_TASK_STATUS]
            aggregate = {
                "items": [r.output for r in good],
                "count": len(good),
                "failed": [r.task_id for r in child_runs if r.status not in SATISFIED_TASK_STATUS],
            }
            key = board_update.put_task_output(task_id, aggregate)
            status = TaskStatus.SUCCEEDED if good else TaskStatus.FAILED
            if good and len(good) < len(child_runs):
                status = TaskStatus.DEGRADED
            merged = run.model_copy(
                update={
                    "output": aggregate,
                    "output_key": key,
                    "usage": _sum_usage(child_runs),
                }
            )
            updates[task_id] = _finish(
                merged,
                status,
                error=None if good else "every fan-out child failed",
            )
            await report(
                EventType.TASK_SUCCEEDED if good else EventType.TASK_FAILED,
                f"fan-out complete: {len(good)}/{len(child_runs)} children succeeded",
                task_id=task_id,
            )

        runs.update(updates)
        merged_board = merge_boards(board, board_update)

        halt = self._budget_halt(state, usage, runs)
        if halt:
            await report(EventType.BUDGET_WARNING, halt)
            return {
                "runs": updates,
                "board": board_update,
                "halt_reason": halt,
                "status": ObjectiveStatus.DEGRADED,
            }

        pending = [tid for tid, r in runs.items() if r.status is TaskStatus.PENDING]
        running = [tid for tid, r in runs.items() if r.status is TaskStatus.RUNNING]
        failed_critical = [
            tid
            for tid, r in runs.items()
            if r.status is TaskStatus.FAILED
            and specs.get(tid)
            and specs[tid].critical
            and specs[tid].failure_policy is FailurePolicy.REPLAN
        ]

        result: dict[str, Any] = {"runs": updates, "board": board_update}

        if failed_critical and objective.replan_count < self.settings.max_replans:
            reasons = "; ".join(
                f"{tid}: {runs[tid].error}" for tid in failed_critical[:4]
            )
            result["replan_reason"] = f"critical tasks failed -> {reasons}"
            return result

        if pending:
            runnable = any(
                _dependency_verdict(specs[tid], runs) != "waiting"
                for tid in pending
                if tid in specs
            )
            if runnable or running:
                return result
            blocked = ", ".join(pending[:6])
            result["halt_reason"] = f"deadlock: {len(pending)} task(s) can never run ({blocked})"
            result["status"] = ObjectiveStatus.DEGRADED
            return result

        if running:
            return result

        return result

    async def _replan(self, state: AtlasState) -> dict[str, Any]:
        objective = state["objective"]
        plan: Plan = state["plan"]  # type: ignore[assignment]
        runs = dict(state.get("runs") or {})
        board = state.get("board") or Blackboard()
        report = self.reporter(objective.id)
        reason = state.get("replan_reason") or "unspecified"

        await report(EventType.REPLAN_STARTED, reason, attempt=objective.replan_count + 1)
        try:
            revised, usage, _ = await self.planner.replan(objective, board, runs, reason)
        except PlanRejected as exc:
            await report(EventType.PLAN_REJECTED, str(exc), faults=exc.faults)
            return {
                "halt_reason": f"replanning failed: {exc}",
                "status": ObjectiveStatus.DEGRADED,
                "replan_reason": "",
            }

        keep = {
            tid: run
            for tid, run in runs.items()
            if run.status in SATISFIED_TASK_STATUS
        }
        completed_specs = [t for t in plan.tasks if t.id in keep]
        merged_plan = plan.model_copy(
            update={
                "version": revised.version,
                "rationale": revised.rationale,
                "success_criteria": revised.success_criteria or plan.success_criteria,
                "tasks": completed_specs + revised.tasks,
            }
        )
        fresh_runs = {
            task.id: TaskRun(
                task_id=task.id, objective_id=objective.id, capability=task.capability
            )
            for task in revised.tasks
        }
        # Anything the revision did not carry forward is retired, so it cannot
        # sit PENDING forever and look like a deadlock.
        revised_ids = {t.id for t in revised.tasks}
        retired = {
            tid: _finish(run, TaskStatus.SKIPPED, error="dropped by replanning")
            for tid, run in runs.items()
            if tid not in keep
            and tid not in revised_ids
            and run.status in {TaskStatus.PENDING, TaskStatus.BLOCKED}
        }
        objective = objective.model_copy(
            update={
                "replan_count": objective.replan_count + 1,
                "plan_version": revised.version,
                "status": ObjectiveStatus.RUNNING,
                "updated_at": now(),
            }
        )
        await report(
            EventType.PLAN_READY,
            f"revision {revised.version}: {len(revised.tasks)} new task(s), "
            f"{len(retired)} retired, {len(keep)} kept",
            usage=usage,
            tasks=[t.id for t in revised.tasks],
        )
        return {
            "objective": objective,
            "plan": merged_plan,
            "runs": {**{tid: runs[tid] for tid in keep}, **retired, **fresh_runs},
            "usage": usage,
            "replan_reason": "",
            "status": ObjectiveStatus.RUNNING,
        }

    async def _synthesize(self, state: AtlasState) -> dict[str, Any]:
        objective = state["objective"]
        plan: Plan | None = state.get("plan")
        runs = state.get("runs") or {}
        board = state.get("board") or Blackboard()
        usage = state.get("usage") or Usage()
        report = self.reporter(objective.id)

        await report(EventType.OBJECTIVE_STATUS, "composing deliverable")
        deliverable, extra_usage = await compose_deliverable(
            objective=objective,
            plan=plan,
            runs=runs,
            board=board,
            usage=usage,
            registry=self.registry,
            llm=self.llm,
            settings=self.settings,
            halt_reason=state.get("halt_reason") or "",
        )
        total = usage + extra_usage

        failed = [r for r in runs.values() if r.status is TaskStatus.FAILED]
        degraded = [r for r in runs.values() if r.status is TaskStatus.DEGRADED]
        produced_something = any(r.status in SATISFIED_TASK_STATUS for r in runs.values())

        if state.get("status") is ObjectiveStatus.FAILED or not produced_something:
            status = ObjectiveStatus.FAILED
        elif failed or degraded or state.get("halt_reason"):
            status = ObjectiveStatus.DEGRADED
        else:
            status = ObjectiveStatus.COMPLETED

        objective = objective.model_copy(
            update={
                "status": status,
                "usage": total,
                "finished_at": now(),
                "updated_at": now(),
                "deliverable_path": deliverable.path,
                "error": state.get("halt_reason") or None,
            }
        )
        await report(
            EventType.DELIVERABLE_READY,
            f"{deliverable.word_count} words, {len(deliverable.sections)} sections",
            path=deliverable.path,
        )
        await report(
            EventType.OBJECTIVE_FINISHED,
            f"{status.value}: {len(runs)} tasks, {total.calls} model calls, "
            f"${total.cost_usd:.2f}",
            usage=total,
            status=status.value,
        )
        await self.bus.close(objective.id)
        return {
            "objective": objective,
            "deliverable": deliverable,
            "status": status,
            "usage": extra_usage,
        }

    # ----------------------------------------------------------------- routing

    def _after_plan(self, state: AtlasState) -> str:
        if state.get("status") is ObjectiveStatus.FAILED or state.get("halt_reason"):
            return "synthesize"
        return "schedule"

    def _dispatch(self, state: AtlasState) -> list[Send] | str:
        wave = state.get("wave") or []
        if not wave:
            return "reconcile"
        objective = state["objective"]
        plan: Plan = state["plan"]  # type: ignore[assignment]
        specs = plan.by_id()
        inputs = state.get("wave_inputs") or {}
        return [
            Send(
                "run_task",
                TaskDispatch(
                    objective=objective,
                    task=specs[tid],
                    inputs=inputs.get(tid, {}),
                    quality_bar=specs[tid].quality_bar,
                ),
            )
            for tid in wave
            if tid in specs
        ]

    def _after_reconcile(self, state: AtlasState) -> str:
        if state.get("halt_reason"):
            return "synthesize"
        if state.get("replan_reason"):
            return "replan"
        runs = state.get("runs") or {}
        if any(r.status in {TaskStatus.PENDING, TaskStatus.RUNNING} for r in runs.values()):
            return "schedule"
        return "synthesize"

    # ----------------------------------------------------------------- helpers

    def _resolve_inputs(
        self, spec: TaskSpec, board: Blackboard, objective: Objective
    ) -> dict[str, Any]:
        local = Blackboard(artifacts=dict(board.artifacts), outputs=dict(board.outputs))
        local.put("objective", objective.prompt, producer="system")
        resolved: dict[str, Any] = {}
        for key, template in spec.input_map().items():
            resolved[key] = local.resolve(template)
        if "objective" not in resolved:
            resolved["objective"] = objective.prompt
        return resolved

    def _expand_fanout(
        self, spec: TaskSpec, board: Blackboard, run: TaskRun
    ) -> tuple[list[TaskSpec], TaskRun, str | None]:
        try:
            items = board.resolve(spec.fanout_over or "")
        except MissingReference:
            return [], run, f"fan-out source '{spec.fanout_over}' is not on the blackboard"
        if isinstance(items, dict) and "items" in items:
            items = items["items"]
        if not isinstance(items, (list, tuple)):
            return [], run, f"fan-out source '{spec.fanout_over}' is not a list"
        items = list(items)[: spec.fanout_limit]
        if not items:
            return [], run, f"fan-out source '{spec.fanout_over}' is empty"

        children: list[TaskSpec] = []
        for index, item in enumerate(items):
            item_key = f"fanout.{spec.id}.{index}"
            board.put(item_key, item, producer=spec.id, tags=["fanout-item"])
            bindings = [
                InputBinding(key=b.key, value=b.value.replace("{{item}}", f"{{{{{item_key}}}}}"))
                for b in spec.inputs
            ]
            label = _item_label(item) or f"item {index + 1}"
            children.append(
                spec.model_copy(
                    update={
                        "id": f"{spec.id}::{index}",
                        "title": f"{spec.title} - {label}",
                        "inputs": bindings,
                        "fanout_over": None,
                        "parent_task": spec.id,
                        "fanout_index": index,
                        "depends_on": list(spec.depends_on),
                    }
                )
            )
        return children, run.model_copy(update={"status": TaskStatus.RUNNING, "started_at": now()}), None

    def _budget_halt(
        self, state: AtlasState, usage: Usage, runs: dict[str, TaskRun]
    ) -> str | None:
        if usage.cost_usd >= self.settings.cost_ceiling_usd:
            return (
                f"cost ceiling reached: ${usage.cost_usd:.2f} of "
                f"${self.settings.cost_ceiling_usd:.2f}"
            )
        started = state.get("started_at")
        if started and (time.monotonic() - started) > self.settings.max_wall_clock_s:
            return f"wall-clock limit of {self.settings.max_wall_clock_s:.0f}s reached"
        if len(runs) > self.settings.max_total_tasks * 2:
            return f"task ceiling reached: {len(runs)} task runs"
        return None


_TERMINAL = {
    TaskStatus.SUCCEEDED,
    TaskStatus.DEGRADED,
    TaskStatus.FAILED,
    TaskStatus.SKIPPED,
    TaskStatus.BLOCKED,
}


def _finish(run: TaskRun, status: TaskStatus, error: str | None = None) -> TaskRun:
    return run.model_copy(
        update={
            "status": status,
            "error": error if error is not None else run.error,
            "finished_at": now(),
        }
    )


def _dependency_verdict(spec: TaskSpec, runs: dict[str, TaskRun]) -> str:
    """One of 'ready', 'waiting', 'blocked'."""
    for dep in spec.depends_on:
        run = runs.get(dep)
        if run is None:
            return "blocked"
        if run.status in SATISFIED_TASK_STATUS:
            continue
        if run.status in {TaskStatus.FAILED, TaskStatus.SKIPPED, TaskStatus.BLOCKED}:
            return "blocked"
        return "waiting"
    return "ready"


def _roots(tasks: list[TaskSpec]) -> list[TaskSpec]:
    return [t for t in tasks if not t.depends_on]


def _is_parent(run: TaskRun, plan: Plan | None) -> bool:
    if plan is None:
        return False
    spec = plan.by_id().get(run.task_id)
    return bool(spec and spec.fanout_over)


def _sum_usage(runs: list[TaskRun]) -> Usage:
    total = Usage()
    for run in runs:
        total = total + run.usage
    return total


def _item_label(item: Any) -> str:
    if isinstance(item, dict):
        for key in ("name", "company", "company_name", "title", "id"):
            value = item.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()[:60]
    if isinstance(item, str):
        return item.strip()[:60]
    return ""
