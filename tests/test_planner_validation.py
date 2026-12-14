from __future__ import annotations

from atlas.models import InputBinding, TaskSpec
from atlas.planner import (
    PlannedTask,
    find_cycle,
    to_task_spec,
    topological_order,
    validate_plan,
)


def spec(task_id, capability="market.landscape", depends_on=(), inputs=()):
    return TaskSpec(
        id=task_id,
        title=task_id,
        description="x",
        capability=capability,
        depends_on=list(depends_on),
        inputs=[InputBinding(key=k, value=v) for k, v in inputs],
    )


def test_valid_plan_has_no_faults(registry, settings):
    tasks = [
        spec("a", "market.landscape"),
        spec("b", "companies.discover", ["a"], [("market_landscape", "{{task.a.summary}}")]),
        spec("c", "deliverable.compose", ["b"], [("companies", "{{task.b.companies}}")]),
    ]
    assert validate_plan(tasks, registry, settings) == []


def test_unknown_capability_is_reported(registry, settings):
    faults = validate_plan([spec("a", "does.not.exist")], registry, settings)
    assert any("does.not.exist" in f for f in faults)


def test_unknown_dependency_is_reported(registry, settings):
    faults = validate_plan([spec("a", depends_on=["ghost"])], registry, settings)
    assert any("unknown task 'ghost'" in f for f in faults)


def test_duplicate_ids_are_reported(registry, settings):
    faults = validate_plan([spec("a"), spec("a")], registry, settings)
    assert any("duplicate task id" in f for f in faults)


def test_cycle_is_detected(registry, settings):
    tasks = [
        spec("a", depends_on=["c"]),
        spec("b", "companies.discover", ["a"]),
        spec("c", "deliverable.compose", ["b"]),
    ]
    faults = validate_plan(tasks, registry, settings)
    assert any("cycle" in f for f in faults)
    assert find_cycle(tasks)


def test_self_dependency_is_detected(registry, settings):
    faults = validate_plan([spec("a", depends_on=["a"])], registry, settings)
    assert any("depends on itself" in f for f in faults)


def test_reference_outside_dependencies_is_rejected(registry, settings):
    tasks = [
        spec("a"),
        spec("b", "companies.discover"),
        spec("c", "deliverable.compose", ["b"], [("companies", "{{task.a.summary}}")]),
    ]
    faults = validate_plan(tasks, registry, settings)
    assert any("not among its dependencies" in f for f in faults)


def test_multiple_terminal_tasks_rejected(registry, settings):
    faults = validate_plan(
        [spec("a"), spec("b", "companies.discover")], registry, settings
    )
    assert any("terminal" in f for f in faults)


def test_task_ceiling_enforced(registry, settings):
    settings.max_total_tasks = 2
    tasks = [spec("a"), spec("b", "companies.discover", ["a"]), spec("c", "deliverable.compose", ["b"])]
    assert any("ceiling" in f for f in validate_plan(tasks, registry, settings))


def test_bad_fanout_reference_rejected(registry, settings):
    task = spec("a")
    task.fanout_over = "task.b.items"
    assert any("fanout_over" in f for f in validate_plan([task], registry, settings))


def test_topological_order_respects_dependencies():
    tasks = [
        spec("c", "deliverable.compose", ["b"]),
        spec("a"),
        spec("b", "companies.discover", ["a"]),
    ]
    order = topological_order(tasks)
    assert order.index("a") < order.index("b") < order.index("c")


def test_wire_format_converts_to_spec(settings):
    planned = PlannedTask(
        id="t1",
        title="Map market",
        description="d",
        capability="market.landscape",
        depends_on=[],
        input_keys=["objective", "focus"],
        input_values=["{{objective}}", "logistics"],
        priority=200,
        critical=False,
        concurrency_group="",
        max_attempts=9,
        quality_bar=0.85,
        fanout_over="",
        condition_ref="task.t0.count",
        condition_op="gt",
        condition_value="5",
    )
    task = to_task_spec(planned, settings)
    assert task.priority == 100
    assert task.max_attempts == 4
    assert task.concurrency_group == "default"
    assert task.input_map() == {"objective": "{{objective}}", "focus": "logistics"}
    assert task.condition and task.condition.value == 5.0
    assert task.critical is False
