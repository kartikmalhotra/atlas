"""Command line interface."""

from __future__ import annotations

import asyncio
import json
import os
from typing import Optional

import typer
from rich.console import Console, Group
from rich.live import Live
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from .config import Settings, has_credentials
from .events import Event, EventType
from .models import ObjectiveStatus, TaskStatus
from .runtime import AtlasRuntime, RunResult

app = typer.Typer(
    add_completion=False,
    no_args_is_help=True,
    help="Atlas - multi-agent AI orchestration platform.",
)
console = Console()

STATUS_STYLE = {
    "pending": "dim",
    "running": "yellow",
    "succeeded": "green",
    "degraded": "dark_orange",
    "failed": "red",
    "skipped": "bright_black",
    "blocked": "red3",
}
EVENT_STYLE = {
    EventType.TASK_SUCCEEDED: "green",
    EventType.TASK_DEGRADED: "dark_orange",
    EventType.TASK_FAILED: "red",
    EventType.TASK_RETRY: "yellow",
    EventType.TASK_BLOCKED: "red3",
    EventType.TASK_SKIPPED: "bright_black",
    EventType.PLAN_READY: "cyan",
    EventType.REPLAN_STARTED: "magenta",
    EventType.PLAN_REJECTED: "red",
    EventType.BUDGET_WARNING: "dark_orange",
    EventType.DELIVERABLE_READY: "bold cyan",
    EventType.OBJECTIVE_FINISHED: "bold",
}


def _settings(
    offline: bool,
    concurrency: Optional[int],
    replans: Optional[int],
    evaluation: bool,
    ceiling: Optional[float],
) -> Settings:
    settings = Settings.from_env()
    if offline:
        settings.offline = True
    if concurrency is not None:
        settings.max_concurrency = concurrency
    if replans is not None:
        settings.max_replans = replans
    if ceiling is not None:
        settings.cost_ceiling_usd = ceiling
    settings.evaluation_enabled = evaluation
    return settings


def _runtime(settings: Settings, pack: str) -> AtlasRuntime:
    llm = None
    if settings.offline:
        from .demo import offline_script
        from .llm import OfflineLLM

        llm = OfflineLLM(scripted=offline_script())
    return AtlasRuntime(settings, pack=pack, llm=llm)


class LiveView:
    """Renders the task graph as it executes."""

    def __init__(self, objective: str) -> None:
        self.objective = objective
        self.tasks: dict[str, dict[str, object]] = {}
        self.log: list[Text] = []
        self.headline = "planning"

    def handle(self, event: Event) -> None:
        tid = event.task_id
        if event.type is EventType.PLAN_READY:
            for task_id in event.data.get("tasks", []):
                self.tasks.setdefault(
                    task_id, {"status": "pending", "agent": "", "score": "", "attempts": 0}
                )
            self.headline = event.message
        elif tid:
            row = self.tasks.setdefault(
                tid, {"status": "pending", "agent": "", "score": "", "attempts": 0}
            )
            if event.agent_id:
                row["agent"] = event.agent_id
            if event.type is EventType.TASK_DISPATCHED:
                row["status"] = "running"
            elif event.type is EventType.TASK_STARTED:
                row["status"] = "running"
                row["attempts"] = int(row["attempts"]) + 1
            elif event.type is EventType.EVALUATION:
                row["score"] = f"{event.data.get('score', 0):.2f}"
            elif event.type is EventType.TASK_SUCCEEDED:
                row["status"] = "succeeded"
            elif event.type is EventType.TASK_DEGRADED:
                row["status"] = "degraded"
            elif event.type is EventType.TASK_FAILED:
                row["status"] = "failed"
            elif event.type is EventType.TASK_SKIPPED:
                row["status"] = "skipped"
            elif event.type is EventType.TASK_BLOCKED:
                row["status"] = "blocked"

        style = EVENT_STYLE.get(event.type)
        if style or event.type in {EventType.SCHEDULE_WAVE, EventType.OBJECTIVE_STATUS}:
            line = Text(f"{event.at.strftime('%H:%M:%S')} ", style="bright_black")
            line.append(f"{event.type.value} ", style=style or "blue")
            if tid:
                line.append(f"{tid} ", style="bold")
            line.append(event.message[:110])
            self.log.append(line)
            del self.log[:-14]

    def render(self) -> Group:
        table = Table(expand=True, box=None, pad_edge=False)
        table.add_column("task", style="bold", no_wrap=True)
        table.add_column("agent", style="cyan", no_wrap=True)
        table.add_column("status", no_wrap=True)
        table.add_column("try", justify="right", no_wrap=True)
        table.add_column("score", justify="right", no_wrap=True)
        for tid, row in sorted(self.tasks.items()):
            status = str(row["status"])
            table.add_row(
                tid,
                str(row["agent"]) or "-",
                Text(status, style=STATUS_STYLE.get(status, "")),
                str(row["attempts"] or "-"),
                str(row["score"]) or "-",
            )
        return Group(
            Panel(
                Text(self.objective[:160], style="white"),
                title="objective",
                subtitle=self.headline[:80],
                border_style="blue",
            ),
            table,
            Panel(Group(*self.log) if self.log else Text(""), title="events", border_style="bright_black"),
        )


def _report(result: RunResult) -> None:
    colour = {
        ObjectiveStatus.COMPLETED: "green",
        ObjectiveStatus.DEGRADED: "dark_orange",
        ObjectiveStatus.FAILED: "red",
    }.get(result.status, "white")
    console.print()
    console.print(Panel(Text(result.summary(), style=colour), title="result", border_style=colour))
    if result.halt_reason:
        console.print(f"[dark_orange]halted:[/] {result.halt_reason}")
    failures = [r for r in result.runs.values() if r.status is TaskStatus.FAILED]
    for run in failures:
        console.print(f"[red]failed[/] {run.task_id} ({run.capability}): {run.error}")
    if result.deliverable and result.deliverable.path:
        console.print(f"\n[bold cyan]deliverable[/] {result.deliverable.path}")
        console.print(f"[bright_black]{result.deliverable.word_count} words, "
                      f"{len(result.deliverable.sections)} sections, "
                      f"{len(result.deliverable.sources)} sources[/]")
    console.print(f"[bright_black]objective id {result.objective.id}[/]")


@app.command()
def run(
    objective: str = typer.Argument(..., help="The objective, in plain language."),
    offline: bool = typer.Option(False, "--offline", help="Run without a model, for a dry run."),
    pack: str = typer.Option("market_intel", "--pack", help="Agent pack to load."),
    concurrency: Optional[int] = typer.Option(None, "--concurrency", "-c"),
    max_replans: Optional[int] = typer.Option(None, "--max-replans"),
    cost_ceiling: Optional[float] = typer.Option(None, "--cost-ceiling", help="USD."),
    evaluation: bool = typer.Option(True, "--evaluation/--no-evaluation"),
    plain: bool = typer.Option(False, "--plain", help="Line output instead of a live table."),
    context: Optional[str] = typer.Option(None, "--context", help="JSON object of extra context."),
) -> None:
    """Execute an objective end to end."""
    settings = _settings(offline, concurrency, max_replans, evaluation, cost_ceiling)
    if not settings.offline and not has_credentials():
        console.print(
            "[red]No Anthropic credentials.[/] Export ANTHROPIC_API_KEY, or use --offline "
            "to exercise the engine without a model."
        )
        raise typer.Exit(code=2)

    extra = json.loads(context) if context else {}
    runtime = _runtime(settings, pack)

    async def _go() -> RunResult:
        obj = await runtime.submit(objective, extra)
        view = LiveView(objective)
        if plain:
            def on_event(event: Event) -> None:
                console.print(event.line()[:160], style=EVENT_STYLE.get(event.type))
            return await runtime.execute(obj, on_event=on_event)

        with Live(view.render(), console=console, refresh_per_second=8, transient=False) as live:
            def on_event(event: Event) -> None:
                view.handle(event)
                live.update(view.render())
            return await runtime.execute(obj, on_event=on_event)

    result = asyncio.run(_go())
    _report(result)
    if result.status is ObjectiveStatus.FAILED:
        raise typer.Exit(code=1)


@app.command()
def plan(
    objective: str = typer.Argument(...),
    offline: bool = typer.Option(False, "--offline"),
    pack: str = typer.Option("market_intel", "--pack"),
    as_json: bool = typer.Option(False, "--json"),
) -> None:
    """Produce and validate a task graph without executing it."""
    settings = _settings(offline, None, None, True, None)
    runtime = _runtime(settings, pack)
    result = asyncio.run(runtime.plan_only(objective))

    if as_json:
        console.print_json(result.model_dump_json())
        return

    console.print(Panel(Text(result.rationale), title="planner rationale", border_style="blue"))
    if result.success_criteria:
        console.print("[bold]success criteria[/]")
        for item in result.success_criteria:
            console.print(f"  - {item}")
        console.print()

    table = Table(title=f"task graph (v{result.version})", expand=True)
    table.add_column("id", style="bold", no_wrap=True)
    table.add_column("capability", style="cyan", no_wrap=True)
    table.add_column("depends on", no_wrap=True)
    table.add_column("prio", justify="right")
    table.add_column("bar", justify="right")
    table.add_column("notes")
    for task in result.tasks:
        notes = []
        if task.fanout_over:
            notes.append(f"fan-out over {task.fanout_over}")
        if task.condition:
            notes.append(f"if {task.condition.ref} {task.condition.op}")
        if not task.critical:
            notes.append("optional")
        if task.concurrency_group != "default":
            notes.append(f"group {task.concurrency_group}")
        table.add_row(
            task.id,
            task.capability,
            ", ".join(task.depends_on) or "-",
            str(task.priority),
            f"{task.quality_bar:.2f}",
            "; ".join(notes),
        )
    console.print(table)


@app.command()
def agents(pack: str = typer.Option("market_intel", "--pack")) -> None:
    """List the registered agents and their contracts."""
    settings = Settings.from_env()
    settings.offline = True
    runtime = _runtime(settings, pack)
    table = Table(title=f"agent registry ({pack})", expand=True)
    table.add_column("id", style="bold", no_wrap=True)
    table.add_column("capabilities", style="cyan")
    table.add_column("model", no_wrap=True)
    table.add_column("tools", no_wrap=True)
    table.add_column("purpose")
    for spec in runtime.registry.specs():
        table.add_row(
            spec.id,
            "\n".join(spec.capabilities),
            f"{spec.model.model}\n[bright_black]{spec.model.effort}[/]",
            ", ".join(spec.tools) or "-",
            spec.description,
        )
    console.print(table)


@app.command()
def objectives(limit: int = typer.Option(20, "--limit")) -> None:
    """List recorded objectives."""
    settings = Settings.from_env()
    settings.ensure_dirs()
    from .store import Store

    store = Store(settings.db_path)
    rows = store.list_objectives_sync(limit)
    if not rows:
        console.print("[bright_black]no objectives recorded[/]")
        return
    table = Table(expand=True)
    table.add_column("id", style="bold", no_wrap=True)
    table.add_column("status", no_wrap=True)
    table.add_column("created", no_wrap=True)
    table.add_column("cost", justify="right", no_wrap=True)
    table.add_column("objective")
    for objective in rows:
        table.add_row(
            objective.id,
            Text(objective.status.value, style=STATUS_STYLE.get(objective.status.value, "")),
            objective.created_at.strftime("%Y-%m-%d %H:%M"),
            f"${objective.usage.cost_usd:.2f}",
            objective.prompt[:70],
        )
    console.print(table)


@app.command()
def show(objective_id: str = typer.Argument(...)) -> None:
    """Show the ledger for one objective."""
    settings = Settings.from_env()
    from .store import Store

    store = Store(settings.db_path)

    async def _load():
        return (
            await store.get_objective(objective_id),
            await store.get_runs(objective_id),
            await store.latest_plan(objective_id),
        )

    objective, runs, plan = asyncio.run(_load())
    if objective is None:
        console.print(f"[red]unknown objective[/] {objective_id}")
        raise typer.Exit(code=1)

    console.print(Panel(Text(objective.prompt), title=objective.id, border_style="blue"))
    console.print(
        f"status [bold]{objective.status.value}[/]  "
        f"plan v{objective.plan_version}  replans {objective.replan_count}  "
        f"${objective.usage.cost_usd:.2f}  {objective.usage.calls} calls"
    )
    if objective.deliverable_path:
        console.print(f"deliverable {objective.deliverable_path}")

    table = Table(expand=True)
    table.add_column("task", style="bold", no_wrap=True)
    table.add_column("capability", style="cyan", no_wrap=True)
    table.add_column("agent", no_wrap=True)
    table.add_column("status", no_wrap=True)
    table.add_column("try", justify="right")
    table.add_column("score", justify="right")
    table.add_column("error")
    order = [t.id for t in plan.tasks] if plan else sorted(runs)
    for task_id in order + [t for t in sorted(runs) if t not in (order or [])]:
        run = runs.get(task_id)
        if run is None:
            continue
        table.add_row(
            run.task_id,
            run.capability,
            run.agent_id or "-",
            Text(run.status.value, style=STATUS_STYLE.get(run.status.value, "")),
            str(run.attempt_count),
            f"{run.evaluation.score:.2f}" if run.evaluation else "-",
            (run.error or "")[:60],
        )
    console.print(table)


@app.command()
def events(
    objective_id: str = typer.Argument(...),
    limit: int = typer.Option(300, "--limit"),
) -> None:
    """Replay the event log for one objective."""
    settings = Settings.from_env()
    from .store import Store

    store = Store(settings.db_path)
    rows = asyncio.run(store.get_events(objective_id, limit))
    for row in rows:
        stamp = row["at"][11:19]
        tid = f" {row['task_id']}" if row["task_id"] else ""
        console.print(
            f"[bright_black]{stamp}[/] {row['type']}{tid} {row['message'][:120]}"
        )


@app.command()
def resume(
    objective_id: str = typer.Argument(...),
    offline: bool = typer.Option(False, "--offline"),
    pack: str = typer.Option("market_intel", "--pack"),
) -> None:
    """Resume an interrupted objective from its last checkpoint."""
    settings = _settings(offline, None, None, True, None)
    runtime = _runtime(settings, pack)

    async def _go():
        def on_event(event: Event) -> None:
            console.print(event.line()[:160], style=EVENT_STYLE.get(event.type))

        runtime.bus.add_subscriber(on_event)
        return await runtime.resume(objective_id)

    _report(asyncio.run(_go()))


@app.command()
def serve(
    host: str = typer.Option("127.0.0.1", "--host"),
    port: int = typer.Option(8000, "--port"),
    offline: bool = typer.Option(False, "--offline"),
) -> None:
    """Run the HTTP API."""
    import uvicorn

    if offline:
        os.environ["ATLAS_OFFLINE"] = "1"
    uvicorn.run("atlas.api:api", host=host, port=port, log_level="info")


if __name__ == "__main__":
    app()
