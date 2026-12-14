"""Model access.

Every Claude call in Atlas goes through this module, so budgets, retries,
usage accounting and the offline test double live in exactly one place.
LangGraph orchestrates; it never holds a model client.
"""

from __future__ import annotations

import asyncio
import enum
import json
import random
import types
import typing
from dataclasses import dataclass
from typing import Any, Literal, Protocol, TypeVar, get_args, get_origin

from pydantic import BaseModel

from .models import ExecutionLimits, ModelConfig, Usage

T = TypeVar("T", bound=BaseModel)

# USD per million tokens.
PRICING: dict[str, tuple[float, float, float]] = {
    "claude-opus-5-5": (4.00, 20.00, 0.20),
    "claude-opus-5": (5.00, 25.00, 0.50),
    "claude-sonnet-5-5": (2.00, 10.00, 0.20),
    "claude-sonnet-5": (2.00, 10.00, 0.20),
    "claude-haiku-5-5": (0.10, 0.50, 0.02),
    "claude-fable-5-1": (10.00, 50.00, 0.25),
}
WEB_SEARCH_USD_PER_CALL = 0.01
_FALLBACK_PRICE = (4.00, 20.00, 0.20)

NON_RETRYABLE = ("authentication", "permission", "not_found", "invalid_request")


class ModelRefusal(RuntimeError):
    """Claude declined the request on safety grounds."""


class ModelCallFailed(RuntimeError):
    pass


@dataclass(slots=True)
class Completion:
    """Result of one model turn."""

    text: str
    usage: Usage
    citations: list[dict[str, Any]]
    stop_reason: str | None = None
    searches: int = 0


def price(model: str, usage_in: int, usage_out: int, cache_read: int, searches: int = 0) -> float:
    rate_in, rate_out, rate_cache = PRICING.get(model, _FALLBACK_PRICE)
    return round(
        (usage_in / 1_000_000) * rate_in
        + (usage_out / 1_000_000) * rate_out
        + (cache_read / 1_000_000) * rate_cache
        + searches * WEB_SEARCH_USD_PER_CALL,
        6,
    )


def usage_from_response(model: str, raw: Any) -> Usage:
    u = getattr(raw, "usage", None)
    if u is None:
        return Usage(calls=1)
    inp = int(getattr(u, "input_tokens", 0) or 0)
    out = int(getattr(u, "output_tokens", 0) or 0)
    cache_read = int(getattr(u, "cache_read_input_tokens", 0) or 0)
    cache_write = int(getattr(u, "cache_creation_input_tokens", 0) or 0)
    server = getattr(u, "server_tool_use", None)
    searches = int(getattr(server, "web_search_requests", 0) or 0) if server else 0
    return Usage(
        input_tokens=inp,
        output_tokens=out,
        cache_read_tokens=cache_read,
        cache_write_tokens=cache_write,
        calls=1,
        cost_usd=price(model, inp, out, cache_read, searches),
    )


def extract_text(raw: Any) -> str:
    chunks: list[str] = []
    for block in getattr(raw, "content", []) or []:
        if getattr(block, "type", None) == "text":
            chunks.append(block.text)
    return "\n".join(chunks).strip()


def extract_citations(raw: Any) -> list[dict[str, Any]]:
    found: list[dict[str, Any]] = []
    seen: set[str] = set()
    for block in getattr(raw, "content", []) or []:
        btype = getattr(block, "type", None)
        if btype == "web_search_tool_result":
            content = getattr(block, "content", None)
            if isinstance(content, list):
                for result in content:
                    url = getattr(result, "url", None)
                    if url and url not in seen:
                        seen.add(url)
                        found.append(
                            {
                                "url": url,
                                "title": getattr(result, "title", "") or "",
                                "age": getattr(result, "page_age", None),
                            }
                        )
        elif btype == "text":
            for cit in getattr(block, "citations", None) or []:
                url = getattr(cit, "url", None)
                if url and url not in seen:
                    seen.add(url)
                    found.append({"url": url, "title": getattr(cit, "title", "") or "", "age": None})
    return found


class LLM(Protocol):
    """Minimal surface the agent runtime depends on."""

    async def structured(
        self,
        *,
        system: str,
        prompt: str,
        output_model: type[T],
        config: ModelConfig,
        limits: ExecutionLimits,
    ) -> tuple[T, Usage]: ...

    async def research(
        self,
        *,
        system: str,
        prompt: str,
        config: ModelConfig,
        limits: ExecutionLimits,
        allowed_domains: list[str] | None = None,
    ) -> Completion: ...

    async def narrative(
        self,
        *,
        system: str,
        prompt: str,
        config: ModelConfig,
        limits: ExecutionLimits,
        max_tokens: int = 32000,
    ) -> Completion: ...


class AnthropicLLM:
    """Claude-backed implementation.

    Thinking is adaptive on every current model, so depth is controlled by
    ``output_config.effort`` rather than a token budget.
    """

    def __init__(self, client: Any | None = None, max_retries: int = 3) -> None:
        if client is None:
            import anthropic

            client = anthropic.AsyncAnthropic(max_retries=2, timeout=600.0)
        self.client = client
        self.max_retries = max_retries

    async def structured(
        self,
        *,
        system: str,
        prompt: str,
        output_model: type[T],
        config: ModelConfig,
        limits: ExecutionLimits,
    ) -> tuple[T, Usage]:
        async def _call() -> tuple[T, Usage]:
            response = await self.client.messages.parse(
                model=config.model,
                max_tokens=limits.max_tokens,
                system=[{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
                messages=[{"role": "user", "content": prompt}],
                thinking={"type": "adaptive"},
                output_config={"effort": config.effort},
                output_format=output_model,
                timeout=limits.timeout_s,
            )
            _guard_refusal(response)
            parsed = getattr(response, "parsed_output", None)
            if parsed is None:
                raise ModelCallFailed(
                    f"{config.model} returned no parsed output for {output_model.__name__}"
                )
            return parsed, usage_from_response(config.model, response)

        return await self._with_retry(_call, f"structured:{output_model.__name__}")

    async def research(
        self,
        *,
        system: str,
        prompt: str,
        config: ModelConfig,
        limits: ExecutionLimits,
        allowed_domains: list[str] | None = None,
    ) -> Completion:
        tool: dict[str, Any] = {
            "type": "web_search_20260209",
            "name": "web_search",
            "max_uses": limits.max_web_searches,
        }
        if allowed_domains:
            tool["allowed_domains"] = allowed_domains

        async def _call() -> Completion:
            messages: list[dict[str, Any]] = [{"role": "user", "content": prompt}]
            text_parts: list[str] = []
            citations: list[dict[str, Any]] = []
            total = Usage()
            searches = 0
            stop_reason: str | None = None

            for _ in range(max(1, limits.max_tool_iterations)):
                async with self.client.messages.stream(
                    model=config.model,
                    max_tokens=limits.max_tokens,
                    system=[
                        {"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}
                    ],
                    messages=messages,
                    tools=[tool],
                    thinking={"type": "adaptive"},
                    output_config={"effort": config.effort},
                ) as stream:
                    response = await stream.get_final_message()

                _guard_refusal(response)
                turn_usage = usage_from_response(config.model, response)
                total = total + turn_usage
                searches += _search_count(response)
                chunk = extract_text(response)
                if chunk:
                    text_parts.append(chunk)
                citations.extend(c for c in extract_citations(response) if c not in citations)
                stop_reason = getattr(response, "stop_reason", None)

                if stop_reason != "pause_turn":
                    break
                messages.append({"role": "assistant", "content": response.content})

            return Completion(
                text="\n\n".join(text_parts).strip(),
                usage=total,
                citations=citations,
                stop_reason=stop_reason,
                searches=searches,
            )

        return await self._with_retry(_call, "research")

    async def narrative(
        self,
        *,
        system: str,
        prompt: str,
        config: ModelConfig,
        limits: ExecutionLimits,
        max_tokens: int = 32000,
    ) -> Completion:
        async def _call() -> Completion:
            async with self.client.messages.stream(
                model=config.model,
                max_tokens=max_tokens,
                system=[{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
                messages=[{"role": "user", "content": prompt}],
                thinking={"type": "adaptive"},
                output_config={"effort": config.effort},
            ) as stream:
                response = await stream.get_final_message()
            _guard_refusal(response)
            return Completion(
                text=extract_text(response),
                usage=usage_from_response(config.model, response),
                citations=[],
                stop_reason=getattr(response, "stop_reason", None),
            )

        return await self._with_retry(_call, "narrative")

    async def _with_retry(self, fn: Any, label: str) -> Any:
        last: Exception | None = None
        for attempt in range(self.max_retries):
            try:
                return await fn()
            except ModelRefusal:
                raise
            except Exception as exc:  # noqa: BLE001 - classified below
                text = f"{type(exc).__name__}: {exc}".lower()
                if any(token in text for token in NON_RETRYABLE):
                    raise
                last = exc
                if attempt == self.max_retries - 1:
                    break
                await asyncio.sleep(min(2 ** attempt + random.random(), 20.0))
        raise ModelCallFailed(f"{label} failed after {self.max_retries} attempts: {last}") from last


def _guard_refusal(response: Any) -> None:
    if getattr(response, "stop_reason", None) == "refusal":
        details = getattr(response, "stop_details", None)
        category = getattr(details, "category", None) if details else None
        raise ModelRefusal(f"request declined (category={category})")


def _search_count(response: Any) -> int:
    u = getattr(response, "usage", None)
    server = getattr(u, "server_tool_use", None) if u else None
    return int(getattr(server, "web_search_requests", 0) or 0) if server else 0


class OfflineLLM:
    """Deterministic stand-in used by tests and ``--offline`` runs.

    It fabricates schema-valid output from the requested Pydantic model, which
    is enough to exercise planning, scheduling, dependency resolution,
    evaluation and synthesis without a network or an API key.
    """

    def __init__(
        self,
        seed: int = 7,
        scripted: dict[str, Any] | None = None,
        prefix: str = "",
    ) -> None:
        self.seed = seed
        self.scripted = scripted or {}
        self.prefix = prefix
        self.calls: list[tuple[str, str]] = []

    async def structured(
        self,
        *,
        system: str,
        prompt: str,
        output_model: type[T],
        config: ModelConfig,
        limits: ExecutionLimits,
    ) -> tuple[T, Usage]:
        self.calls.append(("structured", output_model.__name__))
        if output_model.__name__ in self.scripted:
            payload = self.scripted[output_model.__name__]
            instance = payload(prompt) if callable(payload) else output_model.model_validate(payload)
            if not isinstance(instance, output_model):
                instance = output_model.model_validate(instance)
            return instance, Usage(input_tokens=100, output_tokens=200, calls=1)
        rng = random.Random(f"{self.seed}:{output_model.__name__}:{len(prompt)}")
        instance = _fabricate(output_model, rng, prefix=self.prefix)
        return instance, Usage(input_tokens=120, output_tokens=240, calls=1, cost_usd=0.0)

    async def research(
        self,
        *,
        system: str,
        prompt: str,
        config: ModelConfig,
        limits: ExecutionLimits,
        allowed_domains: list[str] | None = None,
    ) -> Completion:
        self.calls.append(("research", prompt[:40]))
        return Completion(
            text=f"[offline research notes]\n{prompt[:400]}",
            usage=Usage(input_tokens=200, output_tokens=400, calls=1),
            citations=[{"url": "https://example.invalid/offline", "title": "offline", "age": None}],
            stop_reason="end_turn",
            searches=0,
        )

    async def narrative(
        self,
        *,
        system: str,
        prompt: str,
        config: ModelConfig,
        limits: ExecutionLimits,
        max_tokens: int = 32000,
    ) -> Completion:
        self.calls.append(("narrative", prompt[:40]))
        return Completion(
            text=_OFFLINE_DOCUMENT,
            usage=Usage(input_tokens=300, output_tokens=600, calls=1),
            citations=[],
            stop_reason="end_turn",
        )


def _fabricate(
    model_cls: type[BaseModel], rng: random.Random, depth: int = 0, prefix: str = ""
) -> Any:
    values: dict[str, Any] = {}
    for name, field in model_cls.model_fields.items():
        values[name] = _fabricate_value(field.annotation, name, rng, depth, prefix)
    return model_cls.model_validate(values)


def _fabricate_value(
    annotation: Any, name: str, rng: random.Random, depth: int, prefix: str = ""
) -> Any:
    origin = get_origin(annotation)
    args = get_args(annotation)

    if origin in (typing.Union, types.UnionType):
        non_none = [a for a in args if a is not type(None)]
        if not non_none:
            return None
        return _fabricate_value(non_none[0], name, rng, depth, prefix)

    if origin is Literal:
        return args[0]

    if isinstance(annotation, type) and issubclass(annotation, enum.Enum):
        return list(annotation)[0].value

    if isinstance(annotation, type) and issubclass(annotation, BaseModel):
        if depth > 4:
            return {}
        return _fabricate(annotation, rng, depth + 1, prefix)

    if origin in (list, set, tuple):
        if depth > 3 or not args:
            return []
        count = 3 if depth < 2 else 1
        return [_fabricate_value(args[0], name, rng, depth + 1, prefix) for _ in range(count)]

    if origin is dict:
        return {}

    if annotation is bool:
        return True
    if annotation is int:
        return rng.randint(2, 40)
    if annotation is float:
        return round(rng.uniform(0.6, 0.95), 2)
    if annotation is str:
        label = name.replace("_", " ").strip().title()
        return f"{prefix}{label} {rng.randint(100, 999)}"
    if annotation is Any or annotation is None:
        return None
    return f"{prefix}{name}"


def build_llm(offline: bool) -> LLM:
    return OfflineLLM() if offline else AnthropicLLM()


_OFFLINE_DOCUMENT = """# Offline Run Deliverable

This document was produced by the offline model double. Its prose carries no
findings; it exists so that the orchestration path which composes, measures and
writes the final deliverable is exercised end to end without model access.

## Bottom line

The orchestration engine planned the objective, resolved the task graph,
dispatched every ready task against the concurrency limits, evaluated each
result against its quality bar, handled the failures it encountered according
to the configured policy, and assembled this document from what completed. The
run ledger below is the real output of this run; everything above it is filler.

## What a real run puts here

With credentials present, the terminal task of the plan writes this section:
the market structure that was established, the companies that were verified,
the business problems that were sized, the automation opportunities that were
designed and ranked, and the go-to-market strategy derived from them. Each
claim traces to a specific upstream agent's structured output, and anything the
run could not establish is named rather than smoothed over.

## Reading the ledger

The table that follows reports every task the engine ran: which capability it
served, which agent the registry bound to it, the status it reached, the score
the evaluator gave it, how many attempts it needed and how long it took. Tasks
that failed or were skipped are listed separately with the reason, because a
partial result whose gaps are stated is more useful than one that hides them.
"""
