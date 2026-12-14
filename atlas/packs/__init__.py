"""Agent packs.

A pack is a list of agents that share a domain. The engine, planner,
evaluator and synthesis are domain-agnostic: changing the application means
changing the pack, nothing else.
"""

from __future__ import annotations

from typing import Iterable

from ..base_agent import BaseAgent
from ..models import ExecutionLimits

PackEntry = tuple[type[BaseAgent], str, ExecutionLimits | None]


def load_pack(name: str) -> Iterable[PackEntry]:
    if name in {"market_intel", "market-intel", "default"}:
        from .market_intel import PACK

        return PACK
    raise KeyError(f"unknown agent pack '{name}'")


def available_packs() -> list[str]:
    return ["market_intel"]
