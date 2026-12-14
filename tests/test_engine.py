"""Engine-level behaviour: DAG execution, parallelism, failure handling."""

from __future__ import annotations

import asyncio

import pytest

from atlas.config import Settings
from atlas.demo import offline_script
from atlas.llm import OfflineLLM
from atlas.models import ObjectiveStatus, TaskStatus
from atlas.runtime import AtlasRuntime

OBJECTIVE = (
    "Research the US AI automation market, identify promising companies, "
    "investigate their business problems, identify AI automation opportunities, "
    "and produce a go-to-market strategy."
)


class TrackingLLM(OfflineLLM):
    """Records how many agent calls are in flight at once."""

    def __init__(self, delay: float = 0.05, **kw):
        super().__init__(**kw)
        self.delay = delay
        self.in_flight = 0
        self.peak = 0
        self.by_model: dict[str, int] = {}

    async def _gate(self, name: str):
        self.in_flight += 1
        self.peak = max(self.peak, self.in_flight)
        self.by_model[name] = self.by_model.get(name, 0) + 1
        try:
            await asyncio.sleep(self.delay)
        finally:
            self.in_flight -= 1

    async def structured(self, *, output_model, config, **kw):
        if output_model.__name__ != "CriticOutput":
            await self._gate(output_model.__name__)
        return await super().structured(output_model=output_model, config=config, **kw)


class FailingLLM(OfflineLLM):
    """Fails one output type, to force the replanner to route around it."""

    def __init__(self, failing: str, **kw):
        super().__init__(**kw)
        self.failing = failing

    async def structured(self, *, output_model, **kw):
        if output_model.__name__ == self.failing:
            raise RuntimeError(f"simulated upstream outage for {self.failing}")
        return await super().structured(output_model=output_model, **kw)


def make(settings: Settings, llm: OfflineLLM) -> AtlasRuntime:
    return AtlasRuntime(settings, llm=llm)


async def run(settings: Settings, llm: OfflineLLM, *, durable: bool = False):
    rt = make(settings, llm)
    objective = await rt.submit(OBJECTIVE)
    return rt, await rt.execute(objective, durable=durable)


async def test_full_objective_completes(settings, llm):
    _, result = await run(settings, llm)
    assert result.status is ObjectiveStatus.COMPLETED
    assert result.deliverable is not None
    assert result.deliverable.word_count > 100


async def test_every_planned_task_reaches_a_terminal_state(settings, llm):
    _, result = await run(settings, llm)
    assert result.runs
    assert all(r.status in {TaskStatus.SUCCEEDED, TaskStatus.DEGRADED} for r in result.runs.values())


async def test_dependencies_are_respected(settings, llm):
    _, result = await run(settings, llm)
    order = sorted(
        (r for r in result.runs.values() if r.finished_at),
        key=lambda r: r.finished_at,
    )
    positions = {r.task_id: i for i, r in enumerate(order)}
    assert positions["t1_market"] < positions["t2_shortlist"]
    assert positions["t2_shortlist"] < positions["t3_profile"]
    assert positions["t6_ranking"] < positions["t7_gtm"] < positions["t8_report"]


async def test_fanout_expands_and_aggregates(settings, llm):
    _, result = await run(settings, llm)
    children = [tid for tid in result.runs if tid.startswith("t3_profile::")]
    assert len(children) >= 2
    parent = result.runs["t3_profile"]
    assert parent.output is not None
    assert parent.output["count"] == len(children)
    assert len(parent.output["items"]) == len(children)


async def test_fanout_children_run_in_parallel(settings):
    tracking = TrackingLLM(delay=0.08, scripted=offline_script(target_count=3))
    settings.max_concurrency = 4
    settings.group_concurrency = {"research": 4}
    _, result = await run(settings, tracking)
    assert result.status is ObjectiveStatus.COMPLETED
    assert tracking.peak >= 2, f"no parallelism observed (peak={tracking.peak})"


async def test_global_concurrency_limit_is_respected(settings):
    tracking = TrackingLLM(delay=0.08, scripted=offline_script(target_count=3))
    settings.max_concurrency = 2
    settings.group_concurrency = {"research": 2}
    _, result = await run(settings, tracking)
    assert result.status is ObjectiveStatus.COMPLETED
    assert tracking.peak <= 2, f"concurrency limit breached (peak={tracking.peak})"


async def test_group_concurrency_limit_binds_below_the_global_limit(settings):
    """A per-group cap throttles its group even when the global cap is generous."""
    tracking = TrackingLLM(delay=0.08, scripted=offline_script(target_count=3))
    settings.max_concurrency = 8
    settings.group_concurrency = {"research": 1, "default": 1}
    _, result = await run(settings, tracking)
    assert result.status is ObjectiveStatus.COMPLETED
    assert tracking.peak == 1, f"group cap not applied (peak={tracking.peak})"


async def test_failure_triggers_replanning_and_the_run_recovers(settings):
    failing = FailingLLM("CompanyShortlist", scripted=offline_script(target_count=3))
    settings.max_replans = 1
    rt, result = await run(settings, failing)
    assert result.runs["t2_shortlist"].status is TaskStatus.FAILED
    assert result.objective.replan_count == 1
    assert "r1_recover" in result.runs
    assert result.runs["r1_recover"].status is TaskStatus.SUCCEEDED
    assert result.status is ObjectiveStatus.DEGRADED
    assert result.deliverable is not None


async def test_replanning_retires_the_tasks_it_drops(settings):
    failing = FailingLLM("CompanyShortlist", scripted=offline_script(target_count=3))
    settings.max_replans = 1
    _, result = await run(settings, failing)
    dropped = result.runs["t7_gtm"]
    assert dropped.status is TaskStatus.SKIPPED
    assert dropped.error == "dropped by replanning"


async def test_replan_budget_is_enforced(settings):
    failing = FailingLLM("CompanyShortlist", scripted=offline_script(target_count=3))
    settings.max_replans = 0
    _, result = await run(settings, failing)
    assert result.objective.replan_count == 0
    assert result.status is ObjectiveStatus.DEGRADED


async def test_retry_feeds_the_critique_back_and_then_accepts(settings):
    scores = iter([0.2, 0.95, 0.95])
    seen: list[float] = []

    def critic(prompt: str) -> dict:
        score = next(scores, 0.95)
        seen.append(score)
        return {
            "completeness": score,
            "groundedness": score,
            "usefulness": score,
            "specificity": score,
            "score": score,
            "verdict": "revise" if score < 0.7 else "accept",
            "reasoning": "scripted",
            "issues": ["no figures given"] if score < 0.7 else [],
            "suggestions": ["add figures"] if score < 0.7 else [],
        }

    script = offline_script(target_count=2)
    script["CriticOutput"] = critic
    rt, result = await run(settings, OfflineLLM(scripted=script))
    first = result.runs["t1_market"]
    assert first.attempt_count == 2
    assert first.status is TaskStatus.SUCCEEDED
    assert first.attempts[0].evaluation.score < 0.7


async def test_wall_clock_budget_halts_but_still_delivers(settings, llm):
    settings.max_wall_clock_s = 0.0
    _, result = await run(settings, llm)
    assert result.status is ObjectiveStatus.DEGRADED
    assert "wall-clock" in result.halt_reason
    assert result.deliverable is not None
    assert "Run ended early" in result.deliverable.body


async def test_cost_ceiling_halts_the_run(settings):
    class Pricey(OfflineLLM):
        async def structured(self, **kw):
            output, usage = await super().structured(**kw)
            usage.cost_usd = 5.0
            return output, usage

    settings.cost_ceiling_usd = 1.0
    _, result = await run(settings, Pricey(scripted=offline_script(target_count=2)))
    assert result.status is ObjectiveStatus.DEGRADED
    assert "cost ceiling" in result.halt_reason


async def test_unplannable_objective_fails_cleanly(settings):
    rt = make(settings, OfflineLLM())  # no scripted plan: the planner emits nonsense
    objective = await rt.submit(OBJECTIVE)
    result = await rt.execute(objective, durable=False)
    assert result.status is ObjectiveStatus.FAILED
    assert "planning failed" in (result.objective.error or "")


async def test_events_are_emitted_and_persisted(settings, llm):
    rt, result = await run(settings, llm, durable=False)
    events = await rt.manager.events(result.objective.id)
    kinds = {e["type"] for e in events}
    assert "plan.ready" in kinds
    assert "task.dispatched" in kinds
    assert "task.succeeded" in kinds
    assert "deliverable.ready" in kinds


async def test_run_state_is_persisted(settings, llm):
    rt, result = await run(settings, llm, durable=False)
    stored = await rt.manager.get(result.objective.id)
    assert stored is not None
    assert stored.status is ObjectiveStatus.COMPLETED
    runs = await rt.manager.runs(result.objective.id)
    assert set(runs) == set(result.runs)
    plan = await rt.manager.plan(result.objective.id)
    assert plan is not None and plan.tasks


async def test_deliverable_is_written_to_disk(settings, llm):
    from pathlib import Path

    _, result = await run(settings, llm)
    assert result.report_path
    report = Path(result.report_path)
    assert report.exists()
    body = report.read_text()
    assert "## Run ledger" in body
    assert (report.parent / "run.json").exists()


async def test_checkpointing_round_trips(settings, llm):
    rt = make(settings, llm)
    objective = await rt.submit(OBJECTIVE)
    result = await rt.execute(objective, durable=True)
    assert result.status is ObjectiveStatus.COMPLETED
    resumed = await rt.resume(objective.id, durable=True)
    assert resumed.status is ObjectiveStatus.COMPLETED
    assert set(resumed.runs) == set(result.runs)


async def test_missing_credentials_is_reported_clearly(settings, monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_AUTH_TOKEN", raising=False)
    settings.offline = False
    with pytest.raises(RuntimeError, match="ANTHROPIC_API_KEY"):
        AtlasRuntime(settings)


async def test_short_objective_is_rejected(settings, llm):
    rt = make(settings, llm)
    with pytest.raises(ValueError):
        await rt.submit("too short")
