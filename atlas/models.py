"""Domain model for Atlas: objectives, plans, task DAGs, agents and runs."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


def now() -> datetime:
    return datetime.now(timezone.utc)


def new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:12]}"


class ObjectiveStatus(str, Enum):
    CREATED = "created"
    PLANNING = "planning"
    RUNNING = "running"
    REPLANNING = "replanning"
    SYNTHESIZING = "synthesizing"
    COMPLETED = "completed"
    DEGRADED = "degraded"
    FAILED = "failed"
    CANCELLED = "cancelled"


TERMINAL_OBJECTIVE_STATUS = {
    ObjectiveStatus.COMPLETED,
    ObjectiveStatus.DEGRADED,
    ObjectiveStatus.FAILED,
    ObjectiveStatus.CANCELLED,
}


class TaskStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    DEGRADED = "degraded"
    FAILED = "failed"
    SKIPPED = "skipped"
    BLOCKED = "blocked"


TERMINAL_TASK_STATUS = {
    TaskStatus.SUCCEEDED,
    TaskStatus.DEGRADED,
    TaskStatus.FAILED,
    TaskStatus.SKIPPED,
    TaskStatus.BLOCKED,
}

SATISFIED_TASK_STATUS = {TaskStatus.SUCCEEDED, TaskStatus.DEGRADED}


class FailurePolicy(str, Enum):
    """What the engine does when a task exhausts its attempts."""

    ABORT = "abort"        # stop the objective
    REPLAN = "replan"      # hand the failure back to the planner
    DEGRADE = "degrade"    # continue, dependents see a degraded upstream
    SKIP = "skip"          # continue, dependents are skipped


class Verdict(str, Enum):
    ACCEPT = "accept"
    REVISE = "revise"
    REJECT = "reject"


class Usage(BaseModel):
    model_config = ConfigDict(frozen=False)

    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    calls: int = 0
    cost_usd: float = 0.0

    def __add__(self, other: "Usage") -> "Usage":
        return Usage(
            input_tokens=self.input_tokens + other.input_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
            cache_read_tokens=self.cache_read_tokens + other.cache_read_tokens,
            cache_write_tokens=self.cache_write_tokens + other.cache_write_tokens,
            calls=self.calls + other.calls,
            cost_usd=round(self.cost_usd + other.cost_usd, 6),
        )


ConditionOp = Literal[
    "truthy", "falsy", "nonempty", "eq", "ne", "gt", "gte", "lt", "lte", "contains"
]


class Condition(BaseModel):
    """Declarative gate on a task. Evaluated against the blackboard."""

    ref: str
    op: ConditionOp = "truthy"
    value: Any = None


class InputBinding(BaseModel):
    """One entry of a task's input map.

    ``value`` may be a literal or carry ``{{...}}`` references that the
    blackboard resolves at dispatch time.
    """

    key: str
    value: str


class TaskSpec(BaseModel):
    """A unit of work the planner assigns to a capability, not to an agent."""

    id: str
    title: str
    description: str
    capability: str
    depends_on: list[str] = Field(default_factory=list)
    inputs: list[InputBinding] = Field(default_factory=list)
    condition: Condition | None = None
    priority: int = 50
    max_attempts: int = 2
    timeout_s: float = 300.0
    concurrency_group: str = "default"
    critical: bool = True
    failure_policy: FailurePolicy = FailurePolicy.REPLAN
    quality_bar: float = 0.7
    fanout_over: str | None = None
    fanout_limit: int = 24
    parent_task: str | None = None
    fanout_index: int | None = None

    def input_map(self) -> dict[str, str]:
        return {b.key: b.value for b in self.inputs}


class Plan(BaseModel):
    objective_id: str
    version: int = 1
    rationale: str = ""
    success_criteria: list[str] = Field(default_factory=list)
    tasks: list[TaskSpec] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=now)

    def by_id(self) -> dict[str, TaskSpec]:
        return {t.id: t for t in self.tasks}


class Evaluation(BaseModel):
    score: float = 1.0
    verdict: Verdict = Verdict.ACCEPT
    reasoning: str = ""
    issues: list[str] = Field(default_factory=list)
    suggestions: list[str] = Field(default_factory=list)
    evaluated_by: str = "none"


class Attempt(BaseModel):
    number: int
    agent_id: str
    started_at: datetime
    finished_at: datetime | None = None
    error: str | None = None
    evaluation: Evaluation | None = None
    usage: Usage = Field(default_factory=Usage)


class TaskRun(BaseModel):
    """Mutable execution record for one TaskSpec."""

    task_id: str
    objective_id: str
    capability: str
    status: TaskStatus = TaskStatus.PENDING
    agent_id: str | None = None
    attempts: list[Attempt] = Field(default_factory=list)
    output_key: str | None = None
    output: dict[str, Any] | None = None
    error: str | None = None
    evaluation: Evaluation | None = None
    usage: Usage = Field(default_factory=Usage)
    started_at: datetime | None = None
    finished_at: datetime | None = None

    @property
    def attempt_count(self) -> int:
        return len(self.attempts)

    @property
    def duration_s(self) -> float | None:
        if self.started_at and self.finished_at:
            return (self.finished_at - self.started_at).total_seconds()
        return None


class ExecutionLimits(BaseModel):
    max_tokens: int = 16000
    max_tool_iterations: int = 12
    max_web_searches: int = 8
    timeout_s: float = 300.0


class ModelConfig(BaseModel):
    model: str = "claude-opus-5-5"
    effort: Literal["low", "medium", "high", "xhigh", "max"] = "medium"


class AgentSpec(BaseModel):
    """Registry entry. Agents are selected by capability, never by name."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    id: str
    name: str
    description: str
    capabilities: list[str]
    instructions: str
    input_schema: dict[str, Any] = Field(default_factory=dict)
    output_schema: dict[str, Any] = Field(default_factory=dict)
    model: ModelConfig = Field(default_factory=ModelConfig)
    tools: list[str] = Field(default_factory=list)
    limits: ExecutionLimits = Field(default_factory=ExecutionLimits)
    cost_weight: float = 1.0

    def catalog_entry(self) -> str:
        caps = ", ".join(self.capabilities)
        fields = ", ".join(sorted(self.input_schema.get("properties", {}).keys()))
        return (
            f"- id={self.id} capabilities=[{caps}]\n"
            f"  purpose: {self.description}\n"
            f"  expects inputs: [{fields or 'none'}]"
        )


class Objective(BaseModel):
    id: str = Field(default_factory=lambda: new_id("obj"))
    prompt: str
    context: dict[str, Any] = Field(default_factory=dict)
    status: ObjectiveStatus = ObjectiveStatus.CREATED
    plan_version: int = 0
    replan_count: int = 0
    created_at: datetime = Field(default_factory=now)
    updated_at: datetime = Field(default_factory=now)
    finished_at: datetime | None = None
    usage: Usage = Field(default_factory=Usage)
    deliverable_path: str | None = None
    error: str | None = None
