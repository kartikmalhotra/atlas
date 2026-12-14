"""Final deliverable assembly.

The plan's terminal task produces the narrative. This module turns that plus
the run's evidence, ledger and cost into a single document on disk, and falls
back to composing the narrative itself if the terminal task never produced one.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from .blackboard import Blackboard
from .config import Settings
from .llm import LLM
from .models import (
    ExecutionLimits,
    ModelConfig,
    Objective,
    Plan,
    SATISFIED_TASK_STATUS,
    TaskRun,
    TaskStatus,
    Usage,
)
from .registry import AgentRegistry

NARRATIVE_FIELDS = ("report_markdown", "document", "markdown", "narrative", "body")

FALLBACK_SYSTEM = """You write the final deliverable for a multi-agent research run.

The agents' structured outputs are given to you in full. Write the document the
objective asked for: lead with the decision-relevant findings, support every
claim with the specifics the agents established, and name explicitly anything
the run could not establish. Use Markdown with `##` section headings. Do not
describe the process or the agents."""


class Deliverable(BaseModel):
    title: str
    body: str = ""
    sections: list[str] = Field(default_factory=list)
    sources: list[dict[str, Any]] = Field(default_factory=list)
    path: str | None = None
    word_count: int = 0
    produced_by: str = ""
    coverage: dict[str, int] = Field(default_factory=dict)


async def compose_deliverable(
    *,
    objective: Objective,
    plan: Plan | None,
    runs: dict[str, TaskRun],
    board: Blackboard,
    usage: Usage,
    registry: AgentRegistry,
    llm: LLM,
    settings: Settings,
    halt_reason: str = "",
) -> tuple[Deliverable, Usage]:
    extra = Usage()
    narrative, produced_by = _find_narrative(plan, runs)

    if not narrative:
        narrative, produced_by, extra = await _fallback_narrative(
            objective=objective, runs=runs, llm=llm, settings=settings
        )

    sources = _collect_sources(board)
    coverage = _coverage(runs)
    title = _title(objective, narrative)

    document = _render(
        title=title,
        objective=objective,
        narrative=narrative,
        plan=plan,
        runs=runs,
        usage=usage + extra,
        sources=sources,
        coverage=coverage,
        halt_reason=halt_reason,
    )

    deliverable = Deliverable(
        title=title,
        body=document,
        sections=[line[3:].strip() for line in document.splitlines() if line.startswith("## ")],
        sources=sources,
        word_count=len(document.split()),
        produced_by=produced_by,
        coverage=coverage,
    )

    try:
        deliverable.path = _write(deliverable, objective, plan, runs, board, usage + extra, settings)
    except OSError:
        deliverable.path = None
    return deliverable, extra


def _find_narrative(plan: Plan | None, runs: dict[str, TaskRun]) -> tuple[str, str]:
    if plan is None:
        return "", ""
    dependents: set[str] = set()
    for task in plan.tasks:
        dependents.update(task.depends_on)
    terminals = [t for t in plan.tasks if t.id not in dependents]
    ordered = sorted(terminals, key=lambda t: (t.parent_task is not None, t.id))

    for task in ordered + plan.tasks:
        run = runs.get(task.id)
        if not run or run.status not in SATISFIED_TASK_STATUS or not isinstance(run.output, dict):
            continue
        for field in NARRATIVE_FIELDS:
            value = run.output.get(field)
            if isinstance(value, str) and len(value.split()) > 120:
                return value, f"{run.agent_id or task.capability} ({task.id})"
    return "", ""


async def _fallback_narrative(
    *, objective: Objective, runs: dict[str, TaskRun], llm: LLM, settings: Settings
) -> tuple[str, str, Usage]:
    payload = {
        tid: run.output
        for tid, run in sorted(runs.items())
        if run.status in SATISFIED_TASK_STATUS and run.output
    }
    if not payload:
        return (
            "No agent produced usable output for this objective.",
            "none",
            Usage(),
        )
    body = json.dumps(payload, indent=2, default=str)
    if len(body) > 300000:
        body = body[:300000] + "\n... [truncated]"

    config = ModelConfig(model=settings.synthesis_model, effort=settings.synthesis_effort)  # type: ignore[arg-type]
    completion = await llm.narrative(
        system=FALLBACK_SYSTEM,
        prompt=(
            f"# Objective\n{objective.prompt}\n\n"
            f"# Agent outputs\n```json\n{body}\n```\n\n"
            "Write the deliverable."
        ),
        config=config,
        limits=ExecutionLimits(max_tokens=64000, timeout_s=900.0),
        max_tokens=64000,
    )
    return completion.text, f"synthesis fallback ({config.model})", completion.usage


def _collect_sources(board: Blackboard) -> list[dict[str, Any]]:
    seen: dict[str, dict[str, Any]] = {}
    for artifact in board.query("sources"):
        if isinstance(artifact.value, list):
            for entry in artifact.value:
                url = entry.get("url") if isinstance(entry, dict) else None
                if url and url not in seen:
                    seen[url] = entry
    return list(seen.values())


def _coverage(runs: dict[str, TaskRun]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for run in runs.values():
        counts[run.status.value] = counts.get(run.status.value, 0) + 1
    return counts


def _title(objective: Objective, narrative: str) -> str:
    for line in narrative.splitlines():
        if line.startswith("# "):
            return line[2:].strip()
    words = objective.prompt.strip().split()
    return " ".join(words[:12]) + ("..." if len(words) > 12 else "")


def _render(
    *,
    title: str,
    objective: Objective,
    narrative: str,
    plan: Plan | None,
    runs: dict[str, TaskRun],
    usage: Usage,
    sources: list[dict[str, Any]],
    coverage: dict[str, int],
    halt_reason: str,
) -> str:
    body = narrative.strip()
    if body.startswith("# "):
        body = body.split("\n", 1)[1].strip() if "\n" in body else ""

    lines = [f"# {title}", ""]
    if halt_reason:
        lines += [
            "> **Run ended early.** " + halt_reason,
            "> The findings below cover the work that completed.",
            "",
        ]
    lines += [body, "", "---", "", "## Run ledger", ""]

    if plan is not None:
        if plan.success_criteria:
            lines.append("**Success criteria the plan targeted**")
            lines.append("")
            lines += [f"- {c}" for c in plan.success_criteria]
            lines.append("")
        lines += [
            "| Task | Capability | Agent | Status | Score | Attempts | Duration |",
            "| --- | --- | --- | --- | --- | --- | --- |",
        ]
        for task in plan.tasks:
            run = runs.get(task.id)
            if run is None:
                continue
            score = f"{run.evaluation.score:.2f}" if run.evaluation else "-"
            duration = f"{run.duration_s:.0f}s" if run.duration_s is not None else "-"
            lines.append(
                f"| `{task.id}` | {task.capability} | {run.agent_id or '-'} | "
                f"{run.status.value} | {score} | {run.attempt_count} | {duration} |"
            )
        lines.append("")

    failures = [r for r in runs.values() if r.status in {TaskStatus.FAILED, TaskStatus.BLOCKED}]
    if failures:
        lines += ["### What did not complete", ""]
        lines += [f"- `{r.task_id}` ({r.capability}): {r.error}" for r in failures]
        lines.append("")

    summary = ", ".join(f"{k} {v}" for k, v in sorted(coverage.items()))
    lines += [
        "### Cost and coverage",
        "",
        f"- Tasks: {summary}",
        f"- Model calls: {usage.calls}",
        f"- Tokens: {usage.input_tokens:,} in / {usage.output_tokens:,} out "
        f"({usage.cache_read_tokens:,} from cache)",
        f"- Estimated cost: ${usage.cost_usd:.2f}",
        "",
    ]

    if sources:
        lines += ["## Sources", ""]
        for entry in sources[:200]:
            label = entry.get("title") or entry.get("url")
            lines.append(f"- [{label}]({entry.get('url')})")
        lines.append("")

    return "\n".join(lines).strip() + "\n"


def _write(
    deliverable: Deliverable,
    objective: Objective,
    plan: Plan | None,
    runs: dict[str, TaskRun],
    board: Blackboard,
    usage: Usage,
    settings: Settings,
) -> str:
    directory = settings.runs_dir / objective.id
    directory.mkdir(parents=True, exist_ok=True)

    report = directory / "report.md"
    report.write_text(deliverable.body, encoding="utf-8")

    bundle = {
        "objective": objective.model_dump(mode="json"),
        "plan": plan.model_dump(mode="json") if plan else None,
        "runs": {tid: run.model_dump(mode="json") for tid, run in runs.items()},
        "artifacts": {k: a.model_dump(mode="json") for k, a in board.artifacts.items()},
        "usage": usage.model_dump(mode="json"),
        "sources": deliverable.sources,
    }
    (directory / "run.json").write_text(
        json.dumps(bundle, indent=2, default=str), encoding="utf-8"
    )
    return str(report)
