"""Runtime configuration."""

from __future__ import annotations

import os
from pathlib import Path

from pydantic import BaseModel, Field

DEFAULT_ROOT = Path(os.environ.get("ATLAS_HOME", Path.home() / ".atlas"))


class Settings(BaseModel):
    """Engine-wide knobs. Everything is overridable from the environment."""

    root: Path = Field(default_factory=lambda: DEFAULT_ROOT)

    planner_model: str = "claude-opus-5-5"
    planner_effort: str = "high"
    worker_model: str = "claude-sonnet-5-5"
    worker_effort: str = "medium"
    critic_model: str = "claude-sonnet-5-5"
    critic_effort: str = "medium"
    synthesis_model: str = "claude-opus-5-5"
    synthesis_effort: str = "high"

    max_concurrency: int = 6
    group_concurrency: dict[str, int] = Field(default_factory=lambda: {"research": 4})
    max_replans: int = 2
    max_total_tasks: int = 60
    max_wall_clock_s: float = 3600.0
    cost_ceiling_usd: float = 25.0

    default_quality_bar: float = 0.7
    evaluation_enabled: bool = True

    offline: bool = False
    web_search_enabled: bool = True
    seed: int = 7

    @classmethod
    def from_env(cls) -> "Settings":
        def _f(name: str, cast, default):
            raw = os.environ.get(name)
            if raw is None or raw == "":
                return default
            try:
                return cast(raw)
            except (TypeError, ValueError):
                return default

        def _bool(name: str, default: bool) -> bool:
            raw = os.environ.get(name)
            if raw is None:
                return default
            return raw.strip().lower() in {"1", "true", "yes", "on"}

        return cls(
            root=Path(os.environ.get("ATLAS_HOME", str(DEFAULT_ROOT))),
            planner_model=os.environ.get("ATLAS_PLANNER_MODEL", "claude-opus-5-5"),
            worker_model=os.environ.get("ATLAS_WORKER_MODEL", "claude-sonnet-5-5"),
            critic_model=os.environ.get("ATLAS_CRITIC_MODEL", "claude-sonnet-5-5"),
            synthesis_model=os.environ.get("ATLAS_SYNTHESIS_MODEL", "claude-opus-5-5"),
            max_concurrency=_f("ATLAS_MAX_CONCURRENCY", int, 6),
            max_replans=_f("ATLAS_MAX_REPLANS", int, 2),
            max_total_tasks=_f("ATLAS_MAX_TASKS", int, 60),
            max_wall_clock_s=_f("ATLAS_MAX_WALL_CLOCK_S", float, 3600.0),
            cost_ceiling_usd=_f("ATLAS_COST_CEILING_USD", float, 25.0),
            default_quality_bar=_f("ATLAS_QUALITY_BAR", float, 0.7),
            evaluation_enabled=_bool("ATLAS_EVALUATION", True),
            offline=_bool("ATLAS_OFFLINE", False),
            web_search_enabled=_bool("ATLAS_WEB_SEARCH", True),
        )

    @property
    def runs_dir(self) -> Path:
        return self.root / "runs"

    @property
    def db_path(self) -> Path:
        return self.root / "atlas.db"

    @property
    def checkpoint_path(self) -> Path:
        return self.root / "checkpoints.sqlite"

    def ensure_dirs(self) -> None:
        self.runs_dir.mkdir(parents=True, exist_ok=True)

    def limit_for(self, group: str) -> int:
        return min(self.group_concurrency.get(group, self.max_concurrency), self.max_concurrency)


def has_credentials() -> bool:
    return bool(os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN"))
