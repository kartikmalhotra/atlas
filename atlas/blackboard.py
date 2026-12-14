"""Shared execution state.

Agents never talk to each other directly. They read and write the
blackboard, which is the single source of truth for everything the run has
produced so far. Task inputs are declared as templates against it, so the
planner can wire tasks together without the engine knowing any schema.
"""

from __future__ import annotations

import json
import re
from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field

from .models import now

REF_PATTERN = re.compile(r"\{\{\s*([a-zA-Z0-9_.\[\]-]+)\s*\}\}")


class MissingReference(KeyError):
    """Raised when a task input points at something the run has not produced."""


class Artifact(BaseModel):
    key: str
    value: Any
    producer: str | None = None
    kind: str = "json"
    tags: list[str] = Field(default_factory=list)
    written_at: datetime = Field(default_factory=now)


class Blackboard(BaseModel):
    """Serializable key/value store carried inside the graph state."""

    artifacts: dict[str, Artifact] = Field(default_factory=dict)
    outputs: dict[str, Any] = Field(default_factory=dict)

    def put(
        self,
        key: str,
        value: Any,
        *,
        producer: str | None = None,
        kind: str = "json",
        tags: list[str] | None = None,
    ) -> Artifact:
        art = Artifact(key=key, value=value, producer=producer, kind=kind, tags=tags or [])
        self.artifacts[key] = art
        return art

    def put_task_output(self, task_id: str, value: Any) -> str:
        key = f"task.{task_id}"
        self.outputs[task_id] = value
        self.put(key, value, producer=task_id, tags=["task-output"])
        return key

    def get(self, key: str, default: Any = None) -> Any:
        art = self.artifacts.get(key)
        return art.value if art else default

    def query(self, tag: str) -> list[Artifact]:
        return [a for a in self.artifacts.values() if tag in a.tags]

    def lookup(self, path: str) -> Any:
        """Resolve a dotted path such as ``task.t2.companies[0].name``."""
        if path in self.artifacts:
            return self.artifacts[path].value

        parts = _split_path(path)
        cursor: Any = None
        matched = 0
        for i in range(len(parts), 0, -1):
            candidate = ".".join(str(p) for p in parts[:i] if not isinstance(p, int))
            if candidate in self.artifacts:
                cursor = self.artifacts[candidate].value
                matched = i
                break
        if matched == 0:
            if parts and parts[0] == "task" and len(parts) > 1 and parts[1] in self.outputs:
                cursor = self.outputs[parts[1]]
                matched = 2
            else:
                raise MissingReference(path)

        for part in parts[matched:]:
            cursor = _descend(cursor, part, path)
        return cursor

    def resolve(self, template: str) -> Any:
        """Substitute ``{{refs}}`` in a string.

        A string that is exactly one reference returns the referenced value
        with its type intact; otherwise references are rendered into the text.
        """
        if not isinstance(template, str):
            return template
        whole = REF_PATTERN.fullmatch(template.strip())
        if whole:
            return self.lookup(whole.group(1))

        def _sub(m: re.Match[str]) -> str:
            value = self.lookup(m.group(1))
            if isinstance(value, str):
                return value
            return json.dumps(value, default=str)

        return REF_PATTERN.sub(_sub, template)

    def resolve_map(self, mapping: dict[str, str]) -> dict[str, Any]:
        return {k: self.resolve(v) for k, v in mapping.items()}

    def references_in(self, template: str) -> list[str]:
        return REF_PATTERN.findall(template or "")


def _split_path(path: str) -> list[str | int]:
    parts: list[str | int] = []
    for chunk in path.split("."):
        head, *indices = re.split(r"\[(\d+)\]", chunk)
        if head:
            parts.append(head)
        for idx in indices:
            if idx.isdigit():
                parts.append(int(idx))
    return parts


def _descend(cursor: Any, part: str | int, path: str) -> Any:
    if isinstance(part, int):
        if isinstance(cursor, (list, tuple)) and -len(cursor) <= part < len(cursor):
            return cursor[part]
        raise MissingReference(path)
    if isinstance(cursor, dict):
        if part in cursor:
            return cursor[part]
        raise MissingReference(path)
    if isinstance(cursor, BaseModel) and hasattr(cursor, part):
        return getattr(cursor, part)
    if hasattr(cursor, part):
        return getattr(cursor, part)
    raise MissingReference(path)


def evaluate_condition(board: Blackboard, ref: str, op: str, value: Any) -> bool:
    try:
        actual = board.resolve(ref) if "{{" in ref else board.lookup(ref)
    except MissingReference:
        return op in {"falsy"}

    if op == "truthy":
        return bool(actual)
    if op == "falsy":
        return not bool(actual)
    if op == "nonempty":
        return bool(actual) and (not hasattr(actual, "__len__") or len(actual) > 0)
    if op == "eq":
        return actual == value
    if op == "ne":
        return actual != value
    if op == "contains":
        try:
            return value in actual
        except TypeError:
            return False
    try:
        if op == "gt":
            return float(actual) > float(value)
        if op == "gte":
            return float(actual) >= float(value)
        if op == "lt":
            return float(actual) < float(value)
        if op == "lte":
            return float(actual) <= float(value)
    except (TypeError, ValueError):
        return False
    return False
