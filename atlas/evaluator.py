"""Quality evaluation and the policy that acts on it.

Two layers. A free structural review catches empty, stubbed or truncated
output without spending a model call. Anything that survives it goes to a
critic agent that scores the work against the task it was given. The policy
function then turns a score into one of accept / retry / degrade / fail.
"""

from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel

from .config import Settings
from .llm import LLM
from .models import (
    AgentSpec,
    Evaluation,
    ExecutionLimits,
    ModelConfig,
    Objective,
    TaskRun,
    TaskSpec,
    Usage,
    Verdict,
)

CRITIC_SYSTEM = """You review the output of one agent inside a multi-agent system.

You are not rewriting the work and not being helpful about it. You are deciding
whether the next agent in the pipeline can safely build on this output.

Score from 0.0 to 1.0 on four things, then give the overall score as the
lowest of them, not the average:

- Completeness: every field carries real content for the task that was asked.
- Groundedness: claims trace to the inputs or to cited sources. Invented
  specifics, fabricated figures and plausible-sounding filler score low.
- Usefulness: the output actually answers the task, at the depth required,
  rather than restating the brief.
- Specificity: named entities, figures and dates where the task calls for
  them, not generalities that would be true of any company or market.

Penalise hard: placeholder text, repeated boilerplate across list items,
numbers with no stated basis, and lists padded to hit a count.

Every issue you raise must name what is wrong and where. Every suggestion must
be an instruction the agent can act on in one revision."""

PLACEHOLDERS = (
    "lorem ipsum",
    "todo",
    "tbd",
    "n/a",
    "placeholder",
    "example.com",
    "offline-",
    "xxx",
    "insert ",
    "<your",
)


class Decision(str, Enum):
    ACCEPT = "accept"
    RETRY = "retry"
    DEGRADE = "degrade"
    FAIL = "fail"


class CriticOutput(BaseModel):
    completeness: float
    groundedness: float
    usefulness: float
    specificity: float
    score: float
    verdict: Verdict
    reasoning: str
    issues: list[str]
    suggestions: list[str]


def structural_review(payload: dict[str, Any], spec: AgentSpec) -> Evaluation | None:
    """Reject obviously unusable output without a model call.

    Returns an Evaluation when the output is structurally broken, else None.
    """
    issues: list[str] = []
    empty_fields = [k for k, v in payload.items() if _is_empty(v)]
    if empty_fields:
        issues.append(f"empty fields: {', '.join(sorted(empty_fields)[:8])}")

    flat = _flatten_strings(payload)
    hits = sorted({p for text in flat for p in PLACEHOLDERS if p in text.lower()})
    if hits:
        issues.append(f"placeholder text present: {', '.join(hits[:5])}")

    if flat:
        unique_ratio = len(set(flat)) / len(flat)
        if len(flat) >= 6 and unique_ratio < 0.5:
            issues.append(
                f"{int((1 - unique_ratio) * 100)}% of text fields are duplicates of each other"
            )

    if not issues:
        return None

    filled = len(payload) - len(empty_fields)
    score = max(0.0, min(0.45, 0.45 * (filled / max(1, len(payload)))))
    return Evaluation(
        score=round(score, 3),
        verdict=Verdict.REVISE if score > 0.2 else Verdict.REJECT,
        reasoning="Structural review failed before the output reached the critic.",
        issues=issues,
        suggestions=[
            "Populate every field of the schema with content specific to this task.",
            "Replace any placeholder or repeated text with real, task-specific content.",
        ],
        evaluated_by="structural",
    )


def _is_empty(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, str):
        return not value.strip()
    if isinstance(value, (list, dict, tuple, set)):
        return len(value) == 0
    return False


def _flatten_strings(value: Any, out: list[str] | None = None) -> list[str]:
    out = [] if out is None else out
    if isinstance(value, str):
        if len(value.strip()) > 12:
            out.append(value.strip())
    elif isinstance(value, dict):
        for v in value.values():
            _flatten_strings(v, out)
    elif isinstance(value, (list, tuple, set)):
        for v in value:
            _flatten_strings(v, out)
    return out


class Evaluator:
    def __init__(self, llm: LLM, settings: Settings) -> None:
        self.llm = llm
        self.settings = settings
        self.config = ModelConfig(model=settings.critic_model, effort=settings.critic_effort)  # type: ignore[arg-type]
        self.limits = ExecutionLimits(max_tokens=8000, timeout_s=180.0)

    async def evaluate(
        self,
        *,
        objective: Objective,
        task: TaskSpec,
        spec: AgentSpec,
        payload: dict[str, Any],
        citations: list[dict[str, Any]],
    ) -> tuple[Evaluation, Usage]:
        if not self.settings.evaluation_enabled:
            return Evaluation(score=1.0, verdict=Verdict.ACCEPT, evaluated_by="disabled"), Usage()

        structural = structural_review(payload, spec)
        if structural is not None:
            return structural, Usage()

        import json

        body = json.dumps(payload, indent=2, default=str)
        if len(body) > 60000:
            body = body[:60000] + "\n... [truncated for review]"
        sources = "\n".join(f"- {c.get('url')}" for c in citations[:30]) or "(no sources recorded)"

        prompt = (
            f"# Overall objective\n{objective.prompt}\n\n"
            f"# Task the agent was given\n{task.title}\n{task.description}\n\n"
            f"# Agent\n{spec.name}: {spec.description}\n\n"
            f"# Quality bar for this task\n{task.quality_bar:.2f}\n\n"
            f"# Sources the agent cited\n{sources}\n\n"
            f"# Output under review\n```json\n{body}\n```\n\n"
            "Review it."
        )
        try:
            result, usage = await self.llm.structured(
                system=CRITIC_SYSTEM,
                prompt=prompt,
                output_model=CriticOutput,
                config=self.config,
                limits=self.limits,
            )
        except Exception as exc:  # noqa: BLE001 - a broken critic must not fail the task
            return (
                Evaluation(
                    score=task.quality_bar,
                    verdict=Verdict.ACCEPT,
                    reasoning=f"Review skipped: {exc}",
                    evaluated_by="unavailable",
                ),
                Usage(),
            )

        score = min(
            result.score,
            result.completeness,
            result.groundedness,
            result.usefulness,
            result.specificity,
        )
        return (
            Evaluation(
                score=round(max(0.0, min(1.0, score)), 3),
                verdict=result.verdict,
                reasoning=result.reasoning,
                issues=result.issues,
                suggestions=result.suggestions,
                evaluated_by=self.config.model,
            ),
            usage,
        )


def decide(task: TaskSpec, run: TaskRun, evaluation: Evaluation) -> Decision:
    """Turn a score into an action, given how many attempts are left."""
    if evaluation.score >= task.quality_bar and evaluation.verdict is not Verdict.REJECT:
        return Decision.ACCEPT
    if run.attempt_count < task.max_attempts:
        return Decision.RETRY
    if not task.critical:
        return Decision.DEGRADE
    if evaluation.score >= task.quality_bar * 0.75:
        return Decision.DEGRADE
    return Decision.FAIL


def decide_after_error(task: TaskSpec, run: TaskRun, error: Exception) -> Decision:
    """Action after a hard failure, as opposed to a quality shortfall."""
    from .base_agent import AgentInputError

    if isinstance(error, AgentInputError):
        return Decision.FAIL
    if run.attempt_count < task.max_attempts:
        return Decision.RETRY
    return Decision.DEGRADE if not task.critical else Decision.FAIL
