"""Offline demonstration script.

The offline model double fabricates schema-valid output, which is enough for
every agent, but a plan has to be a real DAG over real capabilities for the
engine to have anything to execute. This supplies one, so `--offline` exercises
dependency resolution, fan-out, parallelism, evaluation and synthesis end to
end with no credentials and no network.
"""

from __future__ import annotations

from typing import Any

from .planner import PlannedTask, PlannerOutput


def _task(
    task_id: str,
    title: str,
    capability: str,
    *,
    depends_on: list[str] | None = None,
    inputs: dict[str, str] | None = None,
    priority: int = 50,
    group: str = "default",
    critical: bool = True,
    quality_bar: float = 0.7,
    fanout_over: str = "",
    attempts: int = 2,
) -> PlannedTask:
    inputs = inputs or {}
    return PlannedTask(
        id=task_id,
        title=title,
        description=f"{title}. Scripted task from the offline demonstration plan.",
        capability=capability,
        depends_on=depends_on or [],
        input_keys=list(inputs),
        input_values=list(inputs.values()),
        priority=priority,
        critical=critical,
        concurrency_group=group,
        max_attempts=attempts,
        quality_bar=quality_bar,
        fanout_over=fanout_over,
        condition_ref="",
        condition_op="truthy",
        condition_value="",
    )


def demo_plan(target_count: int = 6) -> PlannerOutput:
    """A realistic market-intelligence DAG with two fan-out stages."""
    return PlannerOutput(
        reasoning=(
            "Map the market first so company selection has an ICP to work against. "
            "Profile and diagnose each company in parallel, design opportunities per "
            "company, then rank across all of them before any strategy is written."
        ),
        success_criteria=[
            f"At least {target_count} named, verifiable companies with automation signals",
            "Each company has sized business problems traceable to its operating model",
            "Opportunities carry value, feasibility and a proof-of-value test",
            "The GTM strategy names an ICP narrow enough to exclude most of the market",
        ],
        tasks=[
            _task("t1_market", "Map the US AI automation market", "market.landscape",
                  inputs={"objective": "{{objective}}", "focus": "US AI automation services"},
                  priority=90, group="research"),
            _task("t2_shortlist", "Shortlist target companies", "companies.discover",
                  depends_on=["t1_market"],
                  inputs={
                      "objective": "{{objective}}",
                      "market_landscape": "{{task.t1_market.summary}}",
                      "icp": "{{task.t1_market.segments}}",
                      "target_count": str(target_count),
                  },
                  priority=85, group="research"),
            _task("t3_profile", "Profile each company", "company.profile",
                  depends_on=["t2_shortlist"],
                  inputs={
                      "objective": "{{objective}}",
                      "company": "{{item}}",
                      "market_context": "{{task.t1_market.summary}}",
                  },
                  priority=70, group="research", fanout_over="{{task.t2_shortlist.companies}}"),
            _task("t4_pains", "Diagnose business problems", "company.pains",
                  depends_on=["t3_profile"],
                  inputs={
                      "objective": "{{objective}}",
                      "company_profile": "{{item}}",
                      "market_context": "{{task.t1_market.summary}}",
                  },
                  priority=65, group="research", fanout_over="{{task.t3_profile.items}}"),
            _task("t5_opportunities", "Design automation opportunities", "opportunity.design",
                  depends_on=["t4_pains", "t3_profile"],
                  inputs={
                      "objective": "{{objective}}",
                      "pains": "{{item}}",
                      "company_profile": "{{task.t3_profile.items}}",
                      "market_context": "{{task.t1_market.summary}}",
                  },
                  priority=60, fanout_over="{{task.t4_pains.items}}"),
            _task("t6_ranking", "Rank opportunities across the portfolio", "opportunity.rank",
                  depends_on=["t5_opportunities"],
                  inputs={
                      "objective": "{{objective}}",
                      "opportunities": "{{task.t5_opportunities.items}}",
                  },
                  priority=55, quality_bar=0.8),
            _task("t7_gtm", "Build the go-to-market strategy", "gtm.strategy",
                  depends_on=["t6_ranking", "t1_market", "t3_profile"],
                  inputs={
                      "objective": "{{objective}}",
                      "ranked_opportunities": "{{task.t6_ranking.ranked}}",
                      "market_landscape": "{{task.t1_market}}",
                      "company_profiles": "{{task.t3_profile.items}}",
                  },
                  priority=50, quality_bar=0.8),
            _task("t8_report", "Compose the deliverable", "deliverable.compose",
                  depends_on=["t7_gtm", "t6_ranking", "t2_shortlist", "t1_market"],
                  inputs={
                      "objective": "{{objective}}",
                      "market_landscape": "{{task.t1_market}}",
                      "companies": "{{task.t2_shortlist.companies}}",
                      "opportunities": "{{task.t6_ranking.ranked}}",
                      "gtm_strategy": "{{task.t7_gtm}}",
                  },
                  priority=40, quality_bar=0.75),
        ],
    )


def offline_script(target_count: int = 6, critic_score: float = 0.88) -> dict[str, Any]:
    """Scripted responses for :class:`atlas.llm.OfflineLLM`."""

    def planner(prompt: str) -> PlannerOutput:
        if "replanning" in prompt.lower():
            return PlannerOutput(
                reasoning="Route around the failure with a direct research pass.",
                success_criteria=["Close the gap left by the failed task"],
                tasks=[
                    _task("r1_recover", "Close the outstanding gap", "evidence.research",
                          inputs={"objective": "{{objective}}", "question": "{{objective}}"},
                          priority=80),
                    _task("r2_report", "Compose the deliverable from what survived",
                          "deliverable.compose", depends_on=["r1_recover"],
                          inputs={
                              "objective": "{{objective}}",
                              "companies": "{{task.r1_recover.findings}}",
                          },
                          priority=40, quality_bar=0.6),
                ],
            )
        return demo_plan(target_count)

    return {
        "PlannerOutput": planner,
        "CriticOutput": {
            "completeness": critic_score,
            "groundedness": critic_score,
            "usefulness": critic_score,
            "specificity": critic_score,
            "score": critic_score,
            "verdict": "accept",
            "reasoning": "Scripted acceptance for the offline demonstration run.",
            "issues": [],
            "suggestions": [],
        },
    }
