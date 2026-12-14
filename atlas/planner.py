"""Planner agent: objective -> validated task DAG.

The planner is the only component that decides what work exists. It never
names an agent; it names a capability and lets the registry bind it. Its
output is machine-checked before the engine will run it, and rejected plans
are handed back with the exact faults so it can repair them.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from .blackboard import REF_PATTERN, Blackboard
from .config import Settings
from .llm import LLM
from .models import (
    Condition,
    ConditionOp,
    ExecutionLimits,
    FailurePolicy,
    InputBinding,
    ModelConfig,
    Objective,
    Plan,
    TaskRun,
    TaskSpec,
    TaskStatus,
    Usage,
)
from .registry import AgentRegistry

PLANNER_SYSTEM = """You are the planner of a multi-agent orchestration system.

You receive one high-level objective and decompose it into a directed acyclic
graph of concrete tasks, each assigned to a CAPABILITY from the catalogue
below. You never name an agent; the runtime binds capabilities to agents.

Agent catalogue:
{catalogue}

Rules you must follow:

1. Every task names a capability from the catalogue, exactly as spelled.
2. `depends_on` lists task ids this task needs. The graph must be acyclic.
   Tasks with no dependencies run first and run in parallel.
3. `inputs` wires data between tasks. Each entry is a key the receiving agent
   expects (see "expects inputs" in the catalogue) and a value that is either
   literal text or a reference:
     - `{{objective}}` - the original objective text
     - `{{task.<task_id>}}` - the whole output of an upstream task
     - `{{task.<task_id>.<field>}}` - one field of it, dotted paths and
       `[0]` indexing allowed
   Only reference tasks that this task depends on, directly or transitively.
4. Put work that can happen at the same time at the same depth. Do not chain
   tasks that have no real data dependency: parallelism is free, latency is not.
5. When one task produces a list and the next must process each element, set
   `fanout_over` on the downstream task to a reference to that list, and bind
   its inputs using `{{item}}` for the element. The runtime expands it into one
   task per element and runs them concurrently. Use this instead of writing out
   twenty near-identical tasks.
6. `concurrency_group` throttles related tasks. Put search-heavy tasks in
   "research".
7. Mark a task `critical: false` when the objective can still be met without
   it. Non-critical failures degrade the result instead of stopping the run.
8. `quality_bar` is the score from 0 to 1 a reviewer must give the task's
   output before it is accepted. Use 0.8 for work the final deliverable rests
   on, 0.6 for exploratory work.
9. Set `condition_ref` only for genuinely optional branches; leave it empty
   otherwise.
10. Finish with exactly one task whose capability composes the final
    deliverable, depending on everything the deliverable needs.

Plan the smallest graph that fully satisfies the objective. Do not pad it."""

REPLAN_SYSTEM = """You are replanning a run that is already in flight.

Tasks that already finished KEEP their ids and their outputs, and you must not
recreate them. You are rewriting only the work that has not completed.

- Reuse completed outputs by referencing `{{task.<id>}}` as normal.
- Drop pending tasks that are no longer worth doing.
- Add or restructure tasks to route around what failed.
- If a capability keeps failing, reach the objective a different way rather
  than retrying the same shape of task.
- Keep the final deliverable task."""


class PlannedTask(BaseModel):
    """Planner wire format. Flat and fully required so the schema stays strict."""

    id: str
    title: str
    description: str
    capability: str
    depends_on: list[str]
    input_keys: list[str]
    input_values: list[str]
    priority: int
    critical: bool
    concurrency_group: str
    max_attempts: int
    quality_bar: float
    fanout_over: str
    condition_ref: str
    condition_op: ConditionOp
    condition_value: str


class PlannerOutput(BaseModel):
    reasoning: str
    success_criteria: list[str]
    tasks: list[PlannedTask]


class PlanRejected(ValueError):
    def __init__(self, faults: list[str]) -> None:
        super().__init__("; ".join(faults))
        self.faults = faults


def to_task_spec(planned: PlannedTask, settings: Settings) -> TaskSpec:
    bindings = [
        InputBinding(key=k, value=v)
        for k, v in zip(planned.input_keys, planned.input_values, strict=False)
    ]
    condition = None
    if planned.condition_ref.strip():
        value: object = planned.condition_value
        if planned.condition_op in {"gt", "gte", "lt", "lte"}:
            try:
                value = float(planned.condition_value)
            except ValueError:
                value = planned.condition_value
        condition = Condition(ref=planned.condition_ref.strip(), op=planned.condition_op, value=value)

    return TaskSpec(
        id=planned.id.strip(),
        title=planned.title,
        description=planned.description,
        capability=planned.capability.strip(),
        depends_on=[d.strip() for d in planned.depends_on if d.strip()],
        inputs=bindings,
        condition=condition,
        priority=max(0, min(100, planned.priority)),
        max_attempts=max(1, min(4, planned.max_attempts)),
        concurrency_group=planned.concurrency_group.strip() or "default",
        critical=planned.critical,
        failure_policy=FailurePolicy.REPLAN if planned.critical else FailurePolicy.DEGRADE,
        quality_bar=min(1.0, max(0.0, planned.quality_bar or settings.default_quality_bar)),
        fanout_over=planned.fanout_over.strip() or None,
    )


def validate_plan(
    tasks: list[TaskSpec],
    registry: AgentRegistry,
    settings: Settings,
    *,
    completed: dict[str, TaskRun] | None = None,
) -> list[str]:
    """Return a list of faults. An empty list means the plan is runnable."""
    faults: list[str] = []
    completed = completed or {}

    if not tasks:
        return ["the plan contains no tasks"]
    if len(tasks) > settings.max_total_tasks:
        faults.append(
            f"the plan has {len(tasks)} tasks, above the ceiling of {settings.max_total_tasks}"
        )

    ids: set[str] = set()
    for task in tasks:
        if not task.id:
            faults.append("a task has an empty id")
        elif task.id in ids:
            faults.append(f"duplicate task id '{task.id}'")
        elif task.id in completed:
            faults.append(f"task id '{task.id}' already completed and must not be recreated")
        ids.add(task.id)

    known = ids | set(completed)

    for task in tasks:
        if not registry.has_capability(task.capability):
            faults.append(
                f"task '{task.id}' wants capability '{task.capability}', which no agent "
                f"provides. Available: {registry.capabilities()}"
            )
        for dep in task.depends_on:
            if dep not in known:
                faults.append(f"task '{task.id}' depends on unknown task '{dep}'")
            if dep == task.id:
                faults.append(f"task '{task.id}' depends on itself")

        reachable = _ancestors(task.id, tasks, completed)
        for binding in task.inputs:
            for ref in REF_PATTERN.findall(binding.value):
                head = ref.split(".")
                if head[0] == "task" and len(head) > 1:
                    target = head[1].split("[")[0]
                    if target not in known:
                        faults.append(
                            f"task '{task.id}' input '{binding.key}' references unknown "
                            f"task '{target}'"
                        )
                    elif target not in reachable:
                        faults.append(
                            f"task '{task.id}' input '{binding.key}' references '{target}', "
                            f"which is not among its dependencies"
                        )
                elif head[0] not in {"objective", "item", "bb", "context"}:
                    faults.append(
                        f"task '{task.id}' input '{binding.key}' uses unsupported reference "
                        f"root '{head[0]}'"
                    )
        if task.fanout_over and not REF_PATTERN.findall(task.fanout_over):
            faults.append(
                f"task '{task.id}' fanout_over must be a reference like "
                f"'{{{{task.x.items}}}}', got '{task.fanout_over}'"
            )

    cycle = find_cycle(tasks, completed)
    if cycle:
        faults.append(f"dependency cycle: {' -> '.join(cycle)}")

    terminal = [t for t in tasks if not any(t.id in o.depends_on for o in tasks)]
    if len(terminal) > 1 and not completed:
        faults.append(
            "the plan has several terminal tasks "
            f"({', '.join(sorted(t.id for t in terminal))}); it must converge on one "
            "deliverable task"
        )
    return faults


def _ancestors(
    task_id: str, tasks: list[TaskSpec], completed: dict[str, TaskRun]
) -> set[str]:
    by_id = {t.id: t for t in tasks}
    seen: set[str] = set()
    stack = list(by_id[task_id].depends_on) if task_id in by_id else []
    while stack:
        current = stack.pop()
        if current in seen:
            continue
        seen.add(current)
        if current in by_id:
            stack.extend(by_id[current].depends_on)
        elif current in completed:
            seen.add(current)
    return seen | set(completed)


def find_cycle(tasks: list[TaskSpec], completed: dict[str, TaskRun] | None = None) -> list[str]:
    """Return one cycle as a path, or an empty list when the graph is acyclic."""
    completed = completed or {}
    by_id = {t.id: t for t in tasks}
    state: dict[str, int] = {}
    path: list[str] = []

    def visit(node: str) -> list[str]:
        if state.get(node) == 2:
            return []
        if state.get(node) == 1:
            start = path.index(node)
            return path[start:] + [node]
        state[node] = 1
        path.append(node)
        for dep in by_id.get(node, TaskSpec(id=node, title="", description="", capability="")).depends_on:
            if dep in completed and dep not in by_id:
                continue
            found = visit(dep)
            if found:
                return found
        path.pop()
        state[node] = 2
        return []

    for task in tasks:
        found = visit(task.id)
        if found:
            return found
    return []


def topological_order(tasks: list[TaskSpec]) -> list[str]:
    by_id = {t.id: t for t in tasks}
    order: list[str] = []
    seen: set[str] = set()

    def visit(node: str) -> None:
        if node in seen or node not in by_id:
            return
        seen.add(node)
        for dep in by_id[node].depends_on:
            visit(dep)
        order.append(node)

    for task in sorted(tasks, key=lambda t: (-t.priority, t.id)):
        visit(task.id)
    return order


class Planner:
    """Wraps the planning model with validation and a bounded repair loop."""

    def __init__(
        self,
        llm: LLM,
        registry: AgentRegistry,
        settings: Settings,
        *,
        max_repairs: int = 2,
    ) -> None:
        self.llm = llm
        self.registry = registry
        self.settings = settings
        self.max_repairs = max_repairs
        self.config = ModelConfig(model=settings.planner_model, effort=settings.planner_effort)  # type: ignore[arg-type]
        self.limits = ExecutionLimits(max_tokens=16000, timeout_s=420.0)

    async def plan(self, objective: Objective) -> tuple[Plan, Usage, list[str]]:
        prompt = (
            f"# Objective\n{objective.prompt}\n\n"
            f"# Context\n{objective.context or '(none supplied)'}\n\n"
            "Produce the task DAG."
        )
        return await self._attempt(objective, PLANNER_SYSTEM, prompt, completed={}, version=1)

    async def replan(
        self,
        objective: Objective,
        board: Blackboard,
        runs: dict[str, TaskRun],
        reason: str,
    ) -> tuple[Plan, Usage, list[str]]:
        completed = {
            tid: run
            for tid, run in runs.items()
            if run.status in {TaskStatus.SUCCEEDED, TaskStatus.DEGRADED}
        }
        failed = [run for run in runs.values() if run.status == TaskStatus.FAILED]
        pending = [
            run
            for run in runs.values()
            if run.status in {TaskStatus.PENDING, TaskStatus.BLOCKED, TaskStatus.SKIPPED}
        ]

        done_lines = "\n".join(
            f"- {tid} ({run.capability}) -> {_summarize(board.outputs.get(tid))}"
            for tid, run in sorted(completed.items())
        )
        fail_lines = "\n".join(
            f"- {run.task_id} ({run.capability}) failed after {run.attempt_count} "
            f"attempts: {run.error}"
            for run in failed
        )
        pending_lines = "\n".join(f"- {run.task_id} ({run.capability})" for run in pending)

        prompt = (
            f"# Objective\n{objective.prompt}\n\n"
            f"# Why you are replanning\n{reason}\n\n"
            f"# Completed tasks (keep these ids, do not recreate them)\n"
            f"{done_lines or '(none)'}\n\n"
            f"# Failures\n{fail_lines or '(none)'}\n\n"
            f"# Still pending\n{pending_lines or '(none)'}\n\n"
            "Produce the revised task graph for the remaining work."
        )
        system = (
            REPLAN_SYSTEM
            + "\n\nAgent catalogue:\n"
            + self.registry.catalog()
            + "\n\n"
            + PLANNER_SYSTEM.split("Rules you must follow:", 1)[1]
        )
        return await self._attempt(
            objective, system, prompt, completed=completed, version=objective.plan_version + 1
        )

    async def _attempt(
        self,
        objective: Objective,
        system_template: str,
        prompt: str,
        *,
        completed: dict[str, TaskRun],
        version: int,
    ) -> tuple[Plan, Usage, list[str]]:
        system = (
            system_template.format(catalogue=self.registry.catalog())
            if "{catalogue}" in system_template
            else system_template
        )
        total = Usage()
        faults: list[str] = []
        current_prompt = prompt

        for attempt in range(self.max_repairs + 1):
            output, usage = await self.llm.structured(
                system=system,
                prompt=current_prompt,
                output_model=PlannerOutput,
                config=self.config,
                limits=self.limits,
            )
            total = total + usage
            tasks = [to_task_spec(t, self.settings) for t in output.tasks]
            faults = validate_plan(tasks, self.registry, self.settings, completed=completed)

            if not faults:
                plan = Plan(
                    objective_id=objective.id,
                    version=version,
                    rationale=output.reasoning,
                    success_criteria=output.success_criteria,
                    tasks=tasks,
                )
                return plan, total, []

            if attempt == self.max_repairs:
                break
            fault_list = "\n".join(f"- {f}" for f in faults)
            current_prompt = (
                f"{prompt}\n\n# Your previous plan was rejected\n{fault_list}\n\n"
                "Fix every fault and emit the corrected plan."
            )

        raise PlanRejected(faults)


def _summarize(value: object, limit: int = 220) -> str:
    if value is None:
        return "(no output)"
    if isinstance(value, dict):
        keys = ", ".join(list(value)[:8])
        return f"{{{keys}}}"
    text = str(value)
    return text[:limit] + ("..." if len(text) > limit else "")
