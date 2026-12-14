"""US AI automation market intelligence pack.

Nine specialists covering the path from an unqualified market to a
go-to-market strategy. Each one declares a capability, a typed input
contract and a typed output contract; the planner wires them together.
"""

from __future__ import annotations

from pydantic import BaseModel, Field

from ..base_agent import AgentContext, AgentResult, BaseAgent
from ..models import ExecutionLimits, Usage

# --------------------------------------------------------------------- inputs


class ObjectiveInput(BaseModel):
    objective: str
    focus: str = ""
    constraints: str = ""
    extra_context: str = ""


class ScoutInput(BaseModel):
    objective: str
    market_landscape: str = ""
    icp: str = ""
    target_count: str = "20"
    exclusions: str = ""
    extra_context: str = ""


class CompanyInput(BaseModel):
    objective: str
    company: str | dict | list = ""
    market_context: str = ""
    extra_context: str = ""


class PainInput(BaseModel):
    objective: str
    company_profile: str | dict | list = ""
    market_context: str = ""
    extra_context: str = ""


class OpportunityInput(BaseModel):
    objective: str
    company_profile: str | dict | list = ""
    pains: str | dict | list = ""
    market_context: str = ""
    extra_context: str = ""


class RankInput(BaseModel):
    objective: str
    opportunities: str | dict | list = ""
    market_context: str = ""
    extra_context: str = ""


class GTMInput(BaseModel):
    objective: str
    market_landscape: str | dict | list = ""
    ranked_opportunities: str | dict | list = ""
    company_profiles: str | dict | list = ""
    extra_context: str = ""


class ReportInput(BaseModel):
    objective: str
    market_landscape: str | dict | list = ""
    companies: str | dict | list = ""
    opportunities: str | dict | list = ""
    gtm_strategy: str | dict | list = ""
    extra_context: str = ""


class ResearchInput(BaseModel):
    objective: str
    question: str = ""
    context: str = ""
    extra_context: str = ""


# -------------------------------------------------------------------- outputs


class MarketSegment(BaseModel):
    name: str
    description: str
    size_estimate_usd: str
    size_basis: str
    growth_signal: str
    buyer_profile: str
    adoption_maturity: str


class MarketLandscape(BaseModel):
    summary: str
    segments: list[MarketSegment]
    demand_drivers: list[str]
    adoption_barriers: list[str]
    regulatory_notes: list[str]
    buying_patterns: list[str]
    notable_vendors: list[str]
    whitespace: list[str]
    unknowns: list[str]


class Company(BaseModel):
    name: str
    domain: str
    hq_location: str
    industry: str
    employee_band: str
    revenue_band: str
    why_relevant: str
    automation_signal: str
    evidence_url: str


class CompanyShortlist(BaseModel):
    companies: list[Company]
    selection_rationale: str
    icp_used: str
    rejected_and_why: list[str]
    confidence: float


class CompanyProfile(BaseModel):
    name: str
    domain: str
    business_model: str
    revenue_estimate: str
    headcount_estimate: str
    core_operations: list[str]
    operating_model_notes: str
    tech_stack_signals: list[str]
    recent_signals: list[str]
    likely_buyers: list[str]
    data_confidence: float
    unknowns: list[str]


class Pain(BaseModel):
    title: str
    description: str
    functional_area: str
    evidence: str
    severity_1_to_5: int
    annual_cost_estimate_usd: str
    cost_basis: str
    automatable: bool


class PainAssessment(BaseModel):
    company_name: str
    pains: list[Pain]
    highest_leverage_pain: str
    assessment_summary: str
    confidence: float


class Opportunity(BaseModel):
    title: str
    company_name: str
    pain_addressed: str
    solution_outline: str
    ai_capabilities_used: list[str]
    data_requirements: list[str]
    integration_points: list[str]
    annual_value_usd: str
    value_basis: str
    implementation_weeks: int
    technical_feasibility_1_to_5: int
    buyer_persona: str
    adoption_risks: list[str]
    proof_of_value_test: str


class OpportunitySet(BaseModel):
    company_name: str
    opportunities: list[Opportunity]
    recommended_entry_point: str
    rationale: str


class RankedOpportunity(BaseModel):
    rank: int
    title: str
    company_name: str
    composite_score: float
    value_score: float
    feasibility_score: float
    urgency_score: float
    access_score: float
    rationale: str


class OpportunityRanking(BaseModel):
    ranked: list[RankedOpportunity]
    scoring_method: str
    tier_one_cutoff: str
    patterns_observed: list[str]
    deprioritised: list[str]


class Segment(BaseModel):
    name: str
    definition: str
    size_of_prize: str
    why_now: str
    entry_motion: str


class Channel(BaseModel):
    channel: str
    rationale: str
    expected_efficiency: str
    first_experiment: str


class PersonaMessage(BaseModel):
    persona: str
    pain_hook: str
    core_message: str
    proof_point: str
    objection_and_answer: str


class Milestone(BaseModel):
    window: str
    goal: str
    actions: list[str]
    success_measure: str


class GTMStrategy(BaseModel):
    icp_definition: str
    segments: list[Segment]
    positioning_statement: str
    value_propositions: list[str]
    offer_and_pricing: str
    channel_plan: list[Channel]
    messaging_by_persona: list[PersonaMessage]
    proof_assets_needed: list[str]
    competitive_position: str
    first_90_days: list[Milestone]
    key_metrics: list[str]
    risks_and_mitigations: list[str]


class Finding(BaseModel):
    claim: str
    evidence: str
    source_url: str
    confidence: float


class ResearchBrief(BaseModel):
    summary: str
    findings: list[Finding]
    gaps: list[str]


class ReportMeta(BaseModel):
    executive_summary: str
    key_findings: list[str]
    recommended_actions: list[str]
    open_questions: list[str]


class FinalReport(BaseModel):
    report_markdown: str
    executive_summary: str
    key_findings: list[str]
    recommended_actions: list[str]
    open_questions: list[str]


# --------------------------------------------------------------------- agents


class MarketAnalyst(BaseAgent):
    agent_id = "market_analyst"
    agent_name = "Market Analyst"
    description = (
        "Maps a market into segments with sizing, demand drivers, barriers, "
        "regulation and whitespace."
    )
    capabilities = ("market.landscape",)
    tools = ("web_search",)
    input_model = ObjectiveInput
    output_model = MarketLandscape
    instructions = """You are a market analyst covering AI and automation adoption.

Segment by how buyers actually buy, not by technology category. For every
segment give a size estimate with the arithmetic behind it, and say plainly when
a number is an extrapolation. Distinguish what is being bought today from what
is being piloted. Whitespace means a buyer need with no credible vendor answer,
not a category that merely sounds underserved."""


class CompanyScout(BaseAgent):
    agent_id = "company_scout"
    agent_name = "Company Scout"
    description = (
        "Builds a shortlist of named, real companies matching an ICP, each with "
        "a reason and a verifiable source."
    )
    capabilities = ("companies.discover",)
    tools = ("web_search",)
    input_model = ScoutInput
    output_model = CompanyShortlist
    instructions = """You build target lists of real, currently operating companies.

Every company must be verifiable: a real name, a real domain, and a URL that
shows it exists and matches the profile. Never pad a list to reach a count. If
the brief asks for twenty and you can support fourteen, return fourteen and say
why in the rationale. Prefer companies showing a concrete automation signal:
hiring for operations or data roles, a stated efficiency push, recent funding
earmarked for operations, or public complaints about manual process.
Diversify across sub-industries rather than returning twenty of the same thing."""


class CompanyProfiler(BaseAgent):
    agent_id = "company_profiler"
    agent_name = "Company Profiler"
    description = (
        "Profiles one company: business model, operating model, scale, tech "
        "signals, recent events and likely buyers."
    )
    capabilities = ("company.profile",)
    tools = ("web_search",)
    input_model = CompanyInput
    output_model = CompanyProfile
    instructions = """You profile one company for a solution-selling team.

What matters is how the business runs: where volume is handled, which processes
are labour-intensive, what systems they are visibly on, and who would own a
change. Separate what you established from what you inferred, and list what you
could not establish in `unknowns` rather than guessing. Set `data_confidence`
honestly: a company with little public footprint scores low, and that is useful
information, not a failure."""


class PainAnalyst(BaseAgent):
    agent_id = "pain_analyst"
    agent_name = "Business Problem Analyst"
    description = (
        "Derives a company's concrete operational problems from its profile and "
        "sizes what each one costs."
    )
    capabilities = ("company.pains",)
    tools = ("web_search",)
    input_model = PainInput
    output_model = PainAssessment
    instructions = """You identify what is actually broken or expensive in a business.

A pain is specific to this company's operating model and someone inside it
would recognise it: not "needs digital transformation" but "quotes are
assembled by hand from three systems, so the sales cycle carries a two-day
delay per revision". Size each pain in annual dollars and show the arithmetic,
stating the assumptions. Mark `automatable` false where the constraint is
organisational, regulatory or data-availability rather than technical."""


class OpportunityEngineer(BaseAgent):
    agent_id = "opportunity_engineer"
    agent_name = "AI Opportunity Engineer"
    description = (
        "Designs specific AI automation opportunities against a company's pains, "
        "with value, feasibility and a proof-of-value test."
    )
    capabilities = ("opportunity.design",)
    input_model = OpportunityInput
    output_model = OpportunitySet
    instructions = """You design AI automation opportunities that could be built now.

Each opportunity names the pain it removes, the capability it uses (extraction,
classification, retrieval, generation, agentic workflow, forecasting), the data
it needs and where it has to integrate. Be concrete about what the system does
end to end. Value must trace to the pain's cost: state the share of that cost
the automation removes and why. Prefer a narrow, high-confidence wedge over a
broad transformation. Every opportunity needs a proof-of-value test that could
be run in under four weeks against data the buyer already has."""


class OpportunityRanker(BaseAgent):
    agent_id = "opportunity_ranker"
    agent_name = "Opportunity Ranker"
    description = (
        "Scores and ranks opportunities on value, feasibility, urgency and "
        "access, and explains the pattern across them."
    )
    capabilities = ("opportunity.rank",)
    input_model = RankInput
    output_model = OpportunityRanking
    instructions = """You rank opportunities for a team that can only pursue a few.

Score each on value, feasibility, urgency and access to the buyer, from 0 to 1,
then compute a composite you define explicitly in `scoring_method`. Use the
whole range: if everything scores 0.8 you have not discriminated. Say where the
cutoff for serious pursuit falls and why. The patterns across the ranking
matter as much as the order, because they determine what the team should
specialise in."""


class GTMStrategist(BaseAgent):
    agent_id = "gtm_strategist"
    agent_name = "GTM Strategist"
    description = (
        "Turns a ranked opportunity set into a go-to-market strategy: ICP, "
        "positioning, offer, channels, messaging and a 90-day plan."
    )
    capabilities = ("gtm.strategy",)
    input_model = GTMInput
    output_model = GTMStrategy
    instructions = """You write the go-to-market strategy a small team will execute.

Narrow the ICP until it excludes most of the market; a strategy that targets
everyone is not a strategy. Positioning must state what you are better at and
what you are deliberately worse at. Pricing must follow the value the
opportunities established. Channel choices need a first experiment with a
measurable outcome, not an aspiration. The 90-day plan must be executable by a
small team with no brand, and each window needs a success measure that would
tell you to stop."""


class Researcher(BaseAgent):
    agent_id = "researcher"
    agent_name = "Research Specialist"
    description = (
        "Answers a specific open research question with sourced findings. Used "
        "for gaps the other specialists cannot close."
    )
    capabilities = ("evidence.research",)
    tools = ("web_search",)
    input_model = ResearchInput
    output_model = ResearchBrief
    cost_weight = 0.8
    instructions = """You answer one narrow research question with evidence.

Every finding carries the claim, what supports it, the source URL and a
calibrated confidence. Contradicting sources are a finding in themselves: report
the disagreement rather than picking a side. State what you could not find."""


class Reporter(BaseAgent):
    agent_id = "reporter"
    agent_name = "Deliverable Composer"
    description = (
        "Composes the final client-ready document from every upstream agent's "
        "output. This is the plan's terminal task."
    )
    capabilities = ("deliverable.compose",)
    input_model = ReportInput
    output_model = FinalReport
    cost_weight = 2.0
    instructions = """You write the final deliverable.

You are writing for someone who will act on it and has not seen any of the
underlying work. Lead with the decision, not the methodology. Every claim must
trace to an upstream agent's output; where the agents disagreed or left a gap,
say so in the document rather than smoothing it over. No process narration, no
mention of agents or tasks. Markdown, `##` for sections, tables where a table
reads better than prose."""

    async def execute(self, ctx: AgentContext) -> AgentResult:
        """Stream the long document, then extract its headline fields."""
        validated = self.validate_inputs(ctx.inputs)
        base = self.task_prompt(ctx, validated)

        document = await self.llm.narrative(
            system=self.system_prompt(ctx),
            prompt=(
                f"{base}\n\n# This pass\n"
                "Write the complete deliverable in Markdown. Start with a one-paragraph "
                "bottom line, then the sections the objective calls for. Include a "
                "table of the companies and a table of the prioritised opportunities."
            ),
            config=self.model,
            limits=self.limits,
            max_tokens=64000,
        )

        meta, meta_usage = await self.llm.structured(
            system=(
                "Extract the headline elements of a finished report. Use only what the "
                "document states. Keep each item to one sentence."
            ),
            prompt=f"# Document\n{document.text}\n\nExtract the headline elements.",
            output_model=ReportMeta,
            config=self.model,
            limits=ExecutionLimits(max_tokens=4000, timeout_s=180.0),
        )

        return AgentResult(
            output=FinalReport(
                report_markdown=document.text,
                executive_summary=meta.executive_summary,
                key_findings=meta.key_findings,
                recommended_actions=meta.recommended_actions,
                open_questions=meta.open_questions,
            ),
            usage=document.usage + meta_usage,
            citations=document.citations,
        )


RESEARCH_LIMITS = ExecutionLimits(
    max_tokens=16000, max_tool_iterations=10, max_web_searches=8, timeout_s=420.0
)
PROFILE_LIMITS = ExecutionLimits(
    max_tokens=12000, max_tool_iterations=8, max_web_searches=5, timeout_s=360.0
)
REASONING_LIMITS = ExecutionLimits(
    max_tokens=16000, max_tool_iterations=1, max_web_searches=0, timeout_s=420.0
)
REPORT_LIMITS = ExecutionLimits(
    max_tokens=64000, max_tool_iterations=1, max_web_searches=0, timeout_s=900.0
)

PACK: list[tuple[type[BaseAgent], str, ExecutionLimits | None]] = [
    (MarketAnalyst, "heavy", RESEARCH_LIMITS),
    (CompanyScout, "worker", RESEARCH_LIMITS),
    (CompanyProfiler, "worker", PROFILE_LIMITS),
    (PainAnalyst, "worker", PROFILE_LIMITS),
    (OpportunityEngineer, "heavy", REASONING_LIMITS),
    (OpportunityRanker, "worker", REASONING_LIMITS),
    (GTMStrategist, "heavy", REASONING_LIMITS),
    (Researcher, "worker", RESEARCH_LIMITS),
    (Reporter, "heavy", REPORT_LIMITS),
]
