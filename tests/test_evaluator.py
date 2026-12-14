from __future__ import annotations

import pytest

from atlas.evaluator import Decision, decide, structural_review
from atlas.models import AgentSpec, Evaluation, TaskRun, TaskSpec, Verdict


def spec() -> AgentSpec:
    return AgentSpec(
        id="a", name="A", description="d", capabilities=["c"], instructions="i"
    )


def task(**kw) -> TaskSpec:
    base = dict(id="t", title="t", description="d", capability="c")
    base.update(kw)
    return TaskSpec(**base)


def run_with(attempts: int) -> TaskRun:
    from atlas.models import Attempt, now

    r = TaskRun(task_id="t", objective_id="o", capability="c")
    r.attempts = [
        Attempt(number=i + 1, agent_id="a", started_at=now()) for i in range(attempts)
    ]
    return r


def test_good_output_passes_structural_review():
    payload = {
        "summary": "The US mid-market logistics segment buys automation through brokers.",
        "segments": ["freight brokerage", "last mile", "warehousing"],
        "confidence": 0.8,
    }
    assert structural_review(payload, spec()) is None


def test_empty_fields_are_caught():
    result = structural_review({"summary": "", "segments": [], "note": "x" * 40}, spec())
    assert result is not None
    assert any("empty fields" in i for i in result.issues)


def test_placeholder_text_is_caught():
    result = structural_review(
        {"summary": "TBD - fill this in later with the real analysis of the market"}, spec()
    )
    assert result is not None
    assert any("placeholder" in i for i in result.issues)


def test_duplicated_list_items_are_caught():
    repeated = "This company needs digital transformation across its operations."
    result = structural_review({f"f{i}": repeated for i in range(8)}, spec())
    assert result is not None
    assert any("duplicates" in i for i in result.issues)


def test_structural_failure_scores_below_any_sane_bar():
    result = structural_review({"a": "", "b": "", "c": ""}, spec())
    assert result is not None and result.score < 0.5


@pytest.mark.parametrize(
    "score,attempts,max_attempts,critical,expected",
    [
        (0.9, 1, 2, True, Decision.ACCEPT),
        (0.70, 1, 2, True, Decision.ACCEPT),
        (0.4, 1, 2, True, Decision.RETRY),
        (0.4, 2, 2, True, Decision.FAIL),
        (0.4, 2, 2, False, Decision.DEGRADE),
        (0.6, 2, 2, True, Decision.DEGRADE),
    ],
)
def test_decision_policy(score, attempts, max_attempts, critical, expected):
    t = task(max_attempts=max_attempts, critical=critical, quality_bar=0.7)
    assert decide(t, run_with(attempts), Evaluation(score=score)) is expected


def test_outright_rejection_never_accepts_on_score_alone():
    t = task(quality_bar=0.5, max_attempts=1)
    verdict = decide(t, run_with(1), Evaluation(score=0.95, verdict=Verdict.REJECT))
    assert verdict is not Decision.ACCEPT


def test_input_errors_are_not_retried():
    from atlas.base_agent import AgentInputError
    from atlas.evaluator import decide_after_error

    t = task(max_attempts=3)
    assert decide_after_error(t, run_with(1), AgentInputError("bad")) is Decision.FAIL


def test_transient_errors_are_retried_then_fail():
    from atlas.evaluator import decide_after_error

    t = task(max_attempts=2)
    assert decide_after_error(t, run_with(1), RuntimeError("timeout")) is Decision.RETRY
    assert decide_after_error(t, run_with(2), RuntimeError("timeout")) is Decision.FAIL


def test_evaluation_can_be_disabled(settings, llm):
    import asyncio

    from atlas.evaluator import Evaluator
    from atlas.models import Objective

    settings.evaluation_enabled = False
    evaluator = Evaluator(llm, settings)
    evaluation, usage = asyncio.run(
        evaluator.evaluate(
            objective=Objective(prompt="x" * 20),
            task=task(),
            spec=spec(),
            payload={"a": ""},
            citations=[],
        )
    )
    assert evaluation.score == 1.0 and usage.calls == 0
