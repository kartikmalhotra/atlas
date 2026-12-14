"""Reusable agent abstraction.

An agent declares what it can do (capabilities), what it needs (input model),
what it guarantees (output model), which model and tools it runs with, and the
limits it must respect. The orchestration engine knows nothing else about it.
"""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass, field
from typing import Any, ClassVar, Sequence, get_args, get_origin

from pydantic import BaseModel, ValidationError

from .blackboard import Blackboard
from .llm import LLM, Completion
from .models import (
    AgentSpec,
    Evaluation,
    ExecutionLimits,
    ModelConfig,
    Objective,
    TaskSpec,
    Usage,
)


class AgentInputError(ValueError):
    """The task inputs do not satisfy the agent's contract."""


class AgentOutputError(ValueError):
    """The agent could not produce output matching its contract."""


@dataclass(slots=True)
class AgentContext:
    """Everything an agent is allowed to see."""

    objective: Objective
    task: TaskSpec
    inputs: dict[str, Any]
    board: Blackboard
    attempt: int = 1
    critique: Evaluation | None = None
    llm: LLM | None = None

    def input_text(self, limit: int = 12000) -> str:
        rendered: list[str] = []
        for key, value in self.inputs.items():
            if isinstance(value, str):
                body = value
            else:
                body = json.dumps(value, indent=2, default=str)
            if len(body) > limit:
                body = body[:limit] + f"\n... [{len(body) - limit} characters truncated]"
            rendered.append(f"### {key}\n{body}")
        return "\n\n".join(rendered) if rendered else "(no inputs)"


@dataclass(slots=True)
class AgentResult:
    output: BaseModel
    usage: Usage = field(default_factory=Usage)
    citations: list[dict[str, Any]] = field(default_factory=list)
    notes: str = ""

    def payload(self) -> dict[str, Any]:
        return self.output.model_dump(mode="json")


class BaseAgent:
    """Base class for every Atlas agent.

    Subclasses set the class attributes and, when the default two-phase
    behaviour does not fit, override :meth:`execute`.
    """

    agent_id: ClassVar[str] = ""
    agent_name: ClassVar[str] = ""
    description: ClassVar[str] = ""
    capabilities: ClassVar[Sequence[str]] = ()
    instructions: ClassVar[str] = ""
    input_model: ClassVar[type[BaseModel]]
    output_model: ClassVar[type[BaseModel]]
    tools: ClassVar[Sequence[str]] = ()
    cost_weight: ClassVar[float] = 1.0

    def __init__(
        self,
        llm: LLM,
        *,
        model: ModelConfig | None = None,
        limits: ExecutionLimits | None = None,
    ) -> None:
        self.llm = llm
        self.model = model or ModelConfig()
        self.limits = limits or ExecutionLimits()

    @classmethod
    def spec(
        cls,
        *,
        model: ModelConfig | None = None,
        limits: ExecutionLimits | None = None,
    ) -> AgentSpec:
        return AgentSpec(
            id=cls.agent_id,
            name=cls.agent_name or cls.agent_id,
            description=cls.description.strip(),
            capabilities=list(cls.capabilities),
            instructions=cls.instructions.strip(),
            input_schema=cls.input_model.model_json_schema(),
            output_schema=cls.output_model.model_json_schema(),
            model=model or ModelConfig(),
            tools=list(cls.tools),
            limits=limits or ExecutionLimits(),
            cost_weight=cls.cost_weight,
        )

    @property
    def id(self) -> str:
        return self.agent_id

    def validate_inputs(self, raw: dict[str, Any]) -> BaseModel:
        coerced = coerce_inputs(self.input_model, raw)
        try:
            return self.input_model.model_validate(coerced)
        except ValidationError as exc:
            missing = "; ".join(
                f"{'.'.join(str(p) for p in e['loc'])}: {e['msg']}" for e in exc.errors()[:6]
            )
            raise AgentInputError(
                f"{self.agent_id} received inputs that do not satisfy "
                f"{self.input_model.__name__} ({missing}). "
                f"Expected keys: {sorted(self.input_model.model_fields)}"
            ) from exc

    def system_prompt(self, ctx: AgentContext) -> str:
        return (
            f"{self.instructions.strip()}\n\n"
            "Operating rules:\n"
            "- You are one specialist inside a multi-agent system. Do the task you were "
            "given and nothing else.\n"
            "- Ground every factual claim in the inputs or in sources you retrieved. "
            "If something cannot be established, say so in the designated field rather "
            "than inventing it.\n"
            "- Mark estimates as estimates and state the basis for them.\n"
            "- Your output is consumed programmatically by other agents. Populate every "
            "field of the schema."
        )

    def task_prompt(self, ctx: AgentContext, validated: BaseModel) -> str:
        parts = [
            f"# Overall objective\n{ctx.objective.prompt}",
            f"# Your task\n{ctx.task.title}\n\n{ctx.task.description}",
            f"# Inputs\n{ctx.input_text()}",
        ]
        if ctx.critique and ctx.critique.issues:
            issues = "\n".join(f"- {i}" for i in ctx.critique.issues)
            fixes = "\n".join(f"- {s}" for s in ctx.critique.suggestions)
            parts.append(
                "# Revision required\n"
                f"A reviewer scored your previous attempt {ctx.critique.score:.2f} "
                f"against a bar of {ctx.task.quality_bar:.2f}.\n"
                f"Problems found:\n{issues}\n"
                f"Required fixes:\n{fixes or '- address every problem above'}\n"
                "Produce a corrected result. Do not repeat the same mistakes."
            )
        return "\n\n".join(parts)

    def research_prompt(self, ctx: AgentContext, validated: BaseModel) -> str | None:
        """Return a prompt for an evidence-gathering pass, or None to skip it."""
        if "web_search" not in self.tools:
            return None
        return (
            f"{self.task_prompt(ctx, validated)}\n\n"
            "# This pass\n"
            "Search the web and gather the evidence needed to complete the task. "
            "Prefer primary sources, filings, vendor documentation and reporting from "
            "the last 18 months. Write dense notes with the figure, the date and the "
            "source URL for every claim. Do not write the final answer yet."
        )

    async def execute(self, ctx: AgentContext) -> AgentResult:
        validated = self.validate_inputs(ctx.inputs)
        usage = Usage()
        citations: list[dict[str, Any]] = []
        evidence = ""

        research = self.research_prompt(ctx, validated)
        if research is not None:
            completion: Completion = await self.llm.research(
                system=self.system_prompt(ctx),
                prompt=research,
                config=self.model,
                limits=self.limits,
            )
            usage = usage + completion.usage
            citations = completion.citations
            evidence = completion.text

        prompt = self.task_prompt(ctx, validated)
        if evidence:
            sources = "\n".join(f"- {c['title'] or c['url']}: {c['url']}" for c in citations[:40])
            prompt = (
                f"{prompt}\n\n# Evidence gathered\n{evidence}\n\n"
                f"# Sources\n{sources or '(none recorded)'}\n\n"
                "# This pass\nProduce the final structured result from the evidence above."
            )

        output, call_usage = await self.llm.structured(
            system=self.system_prompt(ctx),
            prompt=prompt,
            output_model=self.output_model,
            config=self.model,
            limits=self.limits,
        )
        usage = usage + call_usage
        return AgentResult(output=output, usage=usage, citations=citations)

    async def run(self, ctx: AgentContext) -> AgentResult:
        """Execute under the agent's own timeout."""
        timeout = min(self.limits.timeout_s, ctx.task.timeout_s)
        try:
            return await asyncio.wait_for(self.execute(ctx), timeout=timeout)
        except asyncio.TimeoutError as exc:
            raise AgentOutputError(
                f"{self.agent_id} exceeded its {timeout:.0f}s limit on {ctx.task.id}"
            ) from exc


def coerce_inputs(model_cls: type[BaseModel], raw: dict[str, Any]) -> dict[str, Any]:
    """Make planner-supplied inputs fit the agent contract where it is safe to.

    The planner emits inputs as strings. A field typed as a list or an object
    may therefore arrive as JSON text, and unknown keys may arrive at all.
    """
    fields = model_cls.model_fields
    out: dict[str, Any] = {}
    extras: dict[str, Any] = {}

    for key, value in raw.items():
        if key not in fields:
            extras[key] = value
            continue
        out[key] = _coerce_one(fields[key].annotation, value)

    if extras and "extra_context" in fields and "extra_context" not in out:
        out["extra_context"] = json.dumps(extras, default=str)
    return out


def _coerce_one(annotation: Any, value: Any) -> Any:
    """Bridge the gap between what the planner wired and what the agent declared.

    An upstream task's output is structured, and the planner may wire it into a
    field the agent declared as text. Rather than fail the task, render it as
    JSON the model can read. The reverse also happens: a literal the planner
    wrote as text may be destined for a list or object field.
    """
    if not isinstance(value, str):
        if _accepts_str_only(annotation):
            return json.dumps(value, indent=2, default=str)
        return value

    text = value.strip()
    if not text:
        return value
    if text[0] in "[{" and text[-1] in "]}" and not _accepts_str_only(annotation):
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            return value
    return value


def _accepts_str_only(annotation: Any) -> bool:
    """True when the field accepts text but not a list or object."""
    import types as _types
    import typing as _typing

    origin = get_origin(annotation)
    if origin in (_typing.Union, _types.UnionType):
        members = [a for a in get_args(annotation) if a is not type(None)]
        return bool(members) and all(m is str for m in members)
    return annotation is str
