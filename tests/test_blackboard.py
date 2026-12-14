from __future__ import annotations

import pytest

from atlas.blackboard import Blackboard, MissingReference, evaluate_condition


def board() -> Blackboard:
    b = Blackboard()
    b.put("objective", "find twenty companies")
    b.put_task_output(
        "t2",
        {
            "companies": [
                {"name": "Northwind Logistics", "domain": "northwind.example"},
                {"name": "Acme Fabrication", "domain": "acme.example"},
            ],
            "confidence": 0.82,
            "count": 2,
        },
    )
    return b


def test_whole_reference_preserves_type():
    assert board().resolve("{{task.t2.companies}}") == [
        {"name": "Northwind Logistics", "domain": "northwind.example"},
        {"name": "Acme Fabrication", "domain": "acme.example"},
    ]


def test_scalar_reference():
    assert board().resolve("{{task.t2.confidence}}") == 0.82


def test_indexed_path():
    assert board().resolve("{{task.t2.companies[1].name}}") == "Acme Fabrication"


def test_embedded_reference_renders_text():
    rendered = board().resolve("target: {{task.t2.count}} companies")
    assert rendered == "target: 2 companies"


def test_whole_task_output():
    assert set(board().resolve("{{task.t2}}")) == {"companies", "confidence", "count"}


def test_missing_reference_raises():
    with pytest.raises(MissingReference):
        board().resolve("{{task.t9.companies}}")


def test_missing_field_raises():
    with pytest.raises(MissingReference):
        board().resolve("{{task.t2.revenue}}")


def test_non_reference_passes_through():
    assert board().resolve("20") == "20"


def test_resolve_map():
    resolved = board().resolve_map({"n": "{{task.t2.count}}", "lit": "plain"})
    assert resolved == {"n": 2, "lit": "plain"}


@pytest.mark.parametrize(
    "op,value,expected",
    [
        ("gte", 2, True),
        ("gt", 2, False),
        ("lt", 5, True),
        ("eq", 2, True),
        ("ne", 2, False),
        ("truthy", None, True),
        ("falsy", None, False),
    ],
)
def test_conditions(op, value, expected):
    assert evaluate_condition(board(), "task.t2.count", op, value) is expected


def test_condition_on_missing_reference_is_false_unless_falsy():
    b = board()
    assert evaluate_condition(b, "task.zz.count", "gt", 0) is False
    assert evaluate_condition(b, "task.zz.count", "falsy", None) is True


def test_nonempty_condition():
    assert evaluate_condition(board(), "task.t2.companies", "nonempty", None) is True
