from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from atlas.config import Settings  # noqa: E402
from atlas.demo import offline_script  # noqa: E402
from atlas.llm import OfflineLLM  # noqa: E402
from atlas.registry import build_registry  # noqa: E402


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    s = Settings(root=tmp_path, offline=True, max_concurrency=4, max_replans=1)
    s.ensure_dirs()
    return s


@pytest.fixture
def llm() -> OfflineLLM:
    return OfflineLLM(scripted=offline_script(target_count=3))


@pytest.fixture
def registry(llm: OfflineLLM, settings: Settings):
    return build_registry(llm, settings)
