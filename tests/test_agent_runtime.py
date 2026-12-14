from __future__ import annotations

import pytest
from pydantic import BaseModel

from atlas.base_agent import AgentContext, AgentInputError, BaseAgent, coerce_inputs
from atlas.blackboard import Blackboard
from atlas.models import Evaluation, Objective, TaskSpec


class Inputs(BaseModel):
    objective: str
    notes: str = ""
    companies: list[dict] = []
    count: int = 0
    extra_context: str = ""


class Outputs(BaseModel):
    verdict: str


class Probe(BaseAgent):
    agent_id = "probe"
    agent_name = "Probe"
    description = "test agent"
    capabilities = ("test.probe",)
    instructions = "Do the test thing."
    input_model = Inputs
    output_model = Outputs


def ctx(inputs: dict, **kw) -> AgentContext:
    return AgentContext(
        objective=Objective(prompt="a sufficiently long objective"),
        task=TaskSpec(id="t", title="Title", description="Desc", capability="test.probe", **kw),
        inputs=inputs,
        board=Blackboard(),
    )


def test_structured_value_into_text_field_is_rendered_as_json():
    coerced = coerce_inputs(Inputs, {"objective": "x", "notes": [{"a": 1}]})
    assert isinstance(coerced["notes"], str)
    assert '"a": 1' in coerced["notes"]


def test_json_text_into_list_field_is_parsed():
    coerced = coerce_inputs(Inputs, {"objective": "x", "companies": '[{"name": "Acme"}]'})
    assert coerced["companies"] == [{"name": "Acme"}]


def test_plain_text_into_text_field_is_untouched():
    coerced = coerce_inputs(Inputs, {"objective": "x", "notes": "just text"})
    assert coerced["notes"] == "just text"


def test_unknown_keys_are_preserved_in_extra_context():
    coerced = coerce_inputs(Inputs, {"objective": "x", "mystery": "value"})
    assert "mystery" in coerced["extra_context"]


def test_missing_required_input_raises_with_expected_keys(llm):
    agent = Probe(llm)
    with pytest.raises(AgentInputError) as exc:
        agent.validate_inputs({"notes": "no objective here"})
    assert "objective" in str(exc.value)


def test_system_prompt_carries_the_agent_instructions(llm):
    prompt = Probe(llm).system_prompt(ctx({"objective": "x"}))
    assert "Do the test thing." in prompt
    assert "one specialist inside a multi-agent system" in prompt


def test_task_prompt_includes_objective_task_and_inputs(llm):
    prompt = Probe(llm).task_prompt(ctx({"objective": "x", "notes": "n"}), Inputs(objective="x"))
    assert "a sufficiently long objective" in prompt
    assert "Title" in prompt
    assert "### notes" in prompt


def test_critique_is_fed_back_on_a_retry(llm):
    context = ctx({"objective": "x"})
    context.critique = Evaluation(
        score=0.3, issues=["no figures given"], suggestions=["add figures"]
    )
    prompt = Probe(llm).task_prompt(context, Inputs(objective="x"))
    assert "Revision required" in prompt
    assert "no figures given" in prompt
    assert "add figures" in prompt


def test_no_research_pass_without_the_web_search_tool(llm):
    assert Probe(llm).research_prompt(ctx({"objective": "x"}), Inputs(objective="x")) is None


def test_research_pass_requested_when_the_tool_is_declared(llm):
    class Searcher(Probe):
        agent_id = "searcher"
        tools = ("web_search",)

    prompt = Searcher(llm).research_prompt(ctx({"objective": "x"}), Inputs(objective="x"))
    assert prompt is not None and "Search the web" in prompt


async def test_execute_returns_schema_valid_output(llm):
    result = await Probe(llm).run(ctx({"objective": "a long enough objective"}))
    assert isinstance(result.output, Outputs)
    assert result.usage.calls == 1


async def test_timeout_is_enforced(llm):
    import asyncio

    class Slow(Probe):
        agent_id = "slow"

        async def execute(self, context):
            await asyncio.sleep(5)

    from atlas.base_agent import AgentOutputError
    from atlas.models import ExecutionLimits

    agent = Slow(llm, limits=ExecutionLimits(timeout_s=0.05))
    with pytest.raises(AgentOutputError):
        await agent.run(ctx({"objective": "x"}, timeout_s=0.05))


def test_spec_exposes_the_contract():
    spec = Probe.spec()
    assert spec.capabilities == ["test.probe"]
    assert "objective" in spec.input_schema["properties"]
    assert "verdict" in spec.output_schema["properties"]
