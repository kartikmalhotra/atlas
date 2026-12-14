from __future__ import annotations

import pytest
from pydantic import BaseModel

from atlas.base_agent import BaseAgent
from atlas.registry import AgentRegistry, UnknownCapability


class Out(BaseModel):
    value: str


class In(BaseModel):
    objective: str


def make_agent(agent_id: str, caps: tuple[str, ...], weight: float = 1.0):
    return type(
        f"Agent_{agent_id}",
        (BaseAgent,),
        {
            "agent_id": agent_id,
            "agent_name": agent_id,
            "description": "test agent",
            "capabilities": caps,
            "instructions": "do the thing",
            "input_model": In,
            "output_model": Out,
            "cost_weight": weight,
        },
    )


def test_resolve_by_capability(llm):
    reg = AgentRegistry()
    reg.register(make_agent("a", ("x.y",))(llm))
    assert reg.resolve("x.y").id == "a"


def test_unknown_capability_lists_alternatives(llm):
    reg = AgentRegistry()
    reg.register(make_agent("a", ("x.y",))(llm))
    with pytest.raises(UnknownCapability) as exc:
        reg.resolve("nope")
    assert "x.y" in str(exc.value)


def test_cheapest_agent_wins_a_tie(llm):
    reg = AgentRegistry()
    reg.register(make_agent("expensive", ("shared",), weight=5.0)(llm))
    reg.register(make_agent("cheap", ("shared",), weight=0.5)(llm))
    assert reg.resolve("shared").id == "cheap"


def test_duplicate_agent_id_rejected(llm):
    reg = AgentRegistry()
    reg.register(make_agent("a", ("x",))(llm))
    with pytest.raises(ValueError):
        reg.register(make_agent("a", ("y",))(llm))


def test_agent_without_capabilities_rejected(llm):
    reg = AgentRegistry()
    with pytest.raises(ValueError):
        reg.register(make_agent("a", ())(llm))


def test_pack_registry_covers_the_pipeline(registry):
    required = {
        "market.landscape",
        "companies.discover",
        "company.profile",
        "company.pains",
        "opportunity.design",
        "opportunity.rank",
        "gtm.strategy",
        "deliverable.compose",
    }
    assert required <= set(registry.capabilities())


def test_catalogue_is_renderable_for_the_planner(registry):
    catalogue = registry.catalog()
    assert "capabilities=[" in catalogue
    assert "expects inputs:" in catalogue
    for capability in registry.capabilities():
        assert capability in catalogue
