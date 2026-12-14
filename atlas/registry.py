"""Capability-based agent registry.

Nothing in the engine or the planner names a concrete agent class. Tasks
declare a capability; the registry decides which agent serves it.
"""

from __future__ import annotations

from collections import defaultdict

from .base_agent import BaseAgent
from .config import Settings
from .llm import LLM
from .models import AgentSpec, ExecutionLimits, ModelConfig


class UnknownCapability(KeyError):
    pass


class AgentRegistry:
    def __init__(self) -> None:
        self._agents: dict[str, BaseAgent] = {}
        self._specs: dict[str, AgentSpec] = {}
        self._by_capability: dict[str, list[str]] = defaultdict(list)

    def register(self, agent: BaseAgent, spec: AgentSpec | None = None) -> AgentSpec:
        spec = spec or type(agent).spec(model=agent.model, limits=agent.limits)
        if not spec.id:
            raise ValueError(f"{type(agent).__name__} has no agent_id")
        if spec.id in self._agents:
            raise ValueError(f"agent id {spec.id} already registered")
        if not spec.capabilities:
            raise ValueError(f"agent {spec.id} declares no capabilities")
        self._agents[spec.id] = agent
        self._specs[spec.id] = spec
        for cap in spec.capabilities:
            self._by_capability[cap].append(spec.id)
        return spec

    def resolve(self, capability: str) -> BaseAgent:
        """Pick the agent for a capability, cheapest-first among equals."""
        candidates = self._by_capability.get(capability)
        if not candidates:
            raise UnknownCapability(
                f"no agent provides capability '{capability}'. "
                f"Known capabilities: {sorted(self._by_capability)}"
            )
        best = min(
            candidates,
            key=lambda aid: (
                self._specs[aid].cost_weight,
                len(self._specs[aid].capabilities),
                aid,
            ),
        )
        return self._agents[best]

    def spec(self, agent_id: str) -> AgentSpec:
        return self._specs[agent_id]

    def get(self, agent_id: str) -> BaseAgent:
        return self._agents[agent_id]

    def has_capability(self, capability: str) -> bool:
        return capability in self._by_capability

    def capabilities(self) -> list[str]:
        return sorted(self._by_capability)

    def specs(self) -> list[AgentSpec]:
        return [self._specs[aid] for aid in sorted(self._specs)]

    def catalog(self) -> str:
        """Agent catalogue rendered for the planner's system prompt."""
        return "\n".join(spec.catalog_entry() for spec in self.specs())

    def __len__(self) -> int:
        return len(self._agents)

    def __contains__(self, agent_id: object) -> bool:
        return agent_id in self._agents


def build_registry(llm: LLM, settings: Settings, pack: str = "market_intel") -> AgentRegistry:
    """Assemble a registry from an agent pack.

    Packs are what make the engine reusable: swap the pack, keep the planner,
    scheduler, evaluator and synthesis untouched.
    """
    from .packs import load_pack

    registry = AgentRegistry()
    worker = ModelConfig(model=settings.worker_model, effort=settings.worker_effort)  # type: ignore[arg-type]
    heavy = ModelConfig(model=settings.synthesis_model, effort=settings.synthesis_effort)  # type: ignore[arg-type]

    for agent_cls, tier, limits in load_pack(pack):
        config = heavy if tier == "heavy" else worker
        registry.register(agent_cls(llm, model=config, limits=limits or ExecutionLimits()))
    return registry
