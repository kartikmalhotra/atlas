# Atlas

**Multi-agent AI orchestration platform.** You give it one hard question in plain
language. A model plans the work, code validates that plan, an engine runs the
tasks in parallel, every output is graded before anything builds on it, and
failures are replanned around instead of killing the run. You get a document and
a receipt.

```bash
atlas run "Find US mid-market logistics companies with manual operational
           bottlenecks, size the AI automation opportunity for each,
           and give me a go-to-market strategy"
```

---

## Table of contents

- [Status](#status)
- [Install](#install)
- [Quickstart](#quickstart)
- [The core idea](#the-core-idea)
- [End to end: one real run](#end-to-end-one-real-run)
- [Startup sequence](#startup-sequence)
- [The execution graph](#the-execution-graph)
- [Key concepts](#key-concepts)
- [Failure handling](#failure-handling)
- [Project layout](#project-layout)
- [Configuration](#configuration)
- [CLI reference](#cli-reference)
- [Extending Atlas](#extending-atlas)
- [Testing](#testing)
- [Known gaps](#known-gaps)

---

## Status

| | |
|---|---|
| Tests | **85 passing** in ~4.6s, no credentials required |
| Python | 3.11+ |
| Core dependencies | `anthropic` 2.20, `langgraph` 1.3, `pydantic` 2.14, `typer`, `rich` |
| Agent packs | 1 (`market_intel`, 9 agents) |
| HTTP API | **not implemented** — see [Known gaps](#known-gaps) |

---

## Install

```bash
cd atlas
python3.11 -m venv .venv
.venv/bin/pip install -e ".[dev]"
```

The `-e .` step is what creates the `atlas` command. It reads this from
`pyproject.toml`:

```toml
[project.scripts]
atlas = "atlas.cli:app"
```

**Without it there is no `atlas` command.** You can still run everything with:

```bash
.venv/bin/python -m atlas.cli <command>      # must be run from the repo root
```

To use real models, export credentials:

```bash
export ANTHROPIC_API_KEY=sk-ant-...
```

---

## Quickstart

Start here. No API key needed for either of these.

```bash
# 1. See the plan a model produces for your objective. No execution, no cost.
atlas plan "Find logistics companies with manual bottlenecks" --offline

# 2. Run the entire pipeline against a fake model. The planner, scheduler,
#    parallelism, fan-out, grading and report assembly all genuinely execute;
#    only the content is filler.
atlas run "Find logistics companies with manual bottlenecks" --offline --plain

# 3. See what agents exist and what each one expects
atlas agents
```

Then the real thing:

```bash
export ANTHROPIC_API_KEY=sk-ant-...
atlas run "<your objective>" --cost-ceiling 15
```

Afterwards:

```bash
atlas objectives                 # every run, with cost
atlas show obj_9f57ea5a3378      # the ledger for one run
atlas events obj_9f57ea5a3378    # full event replay
atlas resume obj_9f57ea5a3378    # continue an interrupted run
```

---

## The core idea

Atlas separates three questions and gives each to a different component. None of
them knows the others' business.

| Question | Owner | Knows nothing about |
|---|---|---|
| **What work exists?** | `Planner` | which agent classes exist, when anything runs |
| **Who does the work?** | `AgentRegistry` | the objective, the graph, scheduling |
| **When does it run?** | `AtlasEngine._schedule` | what any agent does, any domain schema |

Everything else in the codebase exists to make those separations hold up when
something goes wrong.

The consequence worth internalising: **a task names a capability, never an
agent.**

```python
{"id": "t3", "capability": "company.profile"}      # yes
{"id": "t3", "agent": "company_profiler"}          # never
```

The registry binds capability to agent at dispatch time, cheapest-first. That
indirection is what lets you swap the entire application by swapping the agent
pack, with the planner, scheduler, evaluator and report writer untouched.

---

## End to end: one real run

Everything below is actual output from `atlas run --offline`, not an
illustration.

### 1. Input — one string

```
"Find US mid-market logistics companies with manual operational bottlenecks,
 size the AI automation opportunity for each, and give me a go-to-market strategy"
```

### 2. Plan — a model turns that string into wiring

The `<-` lines are how data moves between tasks. Those `{{...}}` references are
the *entire* coordination mechanism; nothing else connects the tasks.

```
t1_market          capability: market.landscape      depends_on: []
                   objective            <- {{objective}}
                   focus                <- "US AI automation services"

t2_shortlist       capability: companies.discover    depends_on: [t1_market]
                   market_landscape     <- {{task.t1_market.summary}}
                   icp                  <- {{task.t1_market.segments}}
                   target_count         <- "6"

t3_profile         capability: company.profile       depends_on: [t2_shortlist]
                   company              <- {{item}}
                   market_context       <- {{task.t1_market.summary}}
                   FANOUT OVER: {{task.t2_shortlist.companies}}

t4_pains           capability: company.pains         depends_on: [t3_profile]
                   company_profile      <- {{item}}
                   FANOUT OVER: {{task.t3_profile.items}}

t5_opportunities   capability: opportunity.design    depends_on: [t4_pains, t3_profile]
                   pains                <- {{item}}
                   company_profile      <- {{task.t3_profile.items}}
                   FANOUT OVER: {{task.t4_pains.items}}

t6_ranking         capability: opportunity.rank      depends_on: [t5_opportunities]
                   opportunities        <- {{task.t5_opportunities.items}}

t7_gtm             capability: gtm.strategy          depends_on: [t6_ranking, t1_market, t3_profile]
                   ranked_opportunities <- {{task.t6_ranking.ranked}}

t8_report          capability: deliverable.compose   depends_on: [t7_gtm, t6_ranking, t2_shortlist, t1_market]
                   gtm_strategy         <- {{task.t7_gtm}}
```

### 3. Validation — the plan is checked, not trusted

Nothing runs until `validate_plan()` passes. It rejects:

- unknown or duplicate task ids
- capabilities no agent provides (the error lists the ones that exist)
- dependencies on unknown tasks, or on itself
- **references to tasks that are not transitive ancestors** — this is the
  important one; it prevents a task reading `{{task.t5}}` without depending on
  `t5`, which would be a race whose outcome depends on scheduling order
- `fanout_over` that is not a reference
- dependency cycles (the error names the cycle path)
- plans that do not converge on a single final task

On failure the exact faults go back to the model, up to two repair rounds:

```
# Your previous plan was rejected
- task 't3' wants capability 'company.research', which no agent provides.
  Available: ['companies.discover', 'company.pains', 'company.profile', ...]
- task 't5' input 'pains' references 't4', which is not among its dependencies

Fix every fault and emit the corrected plan.
```

### 4. Execution — follow one value

**t1 runs.** Output has 9 fields, stored as `task.t1_market`:

```python
{'summary': 'Summary 851',
 'segments': [{'name': 'Name 685', 'size_estimate_usd': ..., 'buyer_profile': ...}],
 'demand_drivers': [...], 'adoption_barriers': [...], ...}
```

**t2 unblocks.** Before dispatch, the engine resolves its references:

```
"{{task.t1_market.summary}}"   →  "Summary 851"      (a string)
"{{task.t1_market.segments}}"  →  [{...}]            (a real list, type preserved)
```

t2 receives plain values. It never knows a reference existed.

**t2 produces a list of 3 companies:**

```python
companies = [{'name': 'Name 460', 'domain': 'Domain 663', ...},
             {'name': 'Name 931', 'domain': 'Domain 332', ...},
             {'name': 'Name 847', 'domain': 'Domain 692', ...}]
```

**t3 fans out over that list.** The engine writes each element to its own key and
clones the task once per element:

```
fanout.t3_profile.0 = {'name': 'Name 460', ...}  →  t3_profile::0
fanout.t3_profile.1 = {'name': 'Name 931', ...}  →  t3_profile::1
fanout.t3_profile.2 = {'name': 'Name 847', ...}  →  t3_profile::2
```

All three run concurrently. `{{item}}` is textually rewritten to point at each
element's key.

**When all three finish, the parent aggregates:**

```python
task.t3_profile = {'items': [p0, p1, p2], 'count': 3, 'failed': []}
```

**t4 fans out over `{{task.t3_profile.items}}`** — that `items` key, which is why
fan-outs chain. Then t5. Then t6 collapses everything back into one task, t7, t8.

### 5. Grading — every output, before anything builds on it

Observed in the live log:

```
task.evaluated   score 0.88 vs bar 0.70     ← exploratory work
task.evaluated   score 0.88 vs bar 0.80     ← ranking, GTM: the deliverable rests on these
task.evaluated   score 0.88 vs bar 0.75     ← final report
```

Each task carries its own `quality_bar`, set by the planner. Below the bar, the
agent runs again with the reviewer's complaints attached. See
[Quality grading](#quality-grading).

### 6. The blackboard at the end — the whole run as data

```
objective                          your sentence
task.t1_market                     market landscape
task.t2_shortlist                  3 companies
  fanout.t3_profile.0/1/2          the 3 companies, split for dispatch
  task.t3_profile::0/1/2           the 3 profiles
task.t3_profile                    {items:[3], count:3, failed:[]}   ← aggregate
  fanout.t4_pains.0/1/2
  task.t4_pains::0/1/2
task.t4_pains                      {items:[3], count:3, failed:[]}
  fanout.t5_opportunities.0/1/2
  task.t5_opportunities::0/1/2
task.t5_opportunities              {items:[3], count:3, failed:[]}
task.t6_ranking                    the ranking
task.t7_gtm                        the strategy
task.t8_report                     report_markdown, the document
sources.t1_market                  cited URLs, kept per task
sources.t2_shortlist
sources.t3_profile::0/1/2  ...
```

**That key list *is* the run.** Every task read from it and wrote to it, and
nothing else passed between them. Because every value is Pydantic, the whole
thing serializes — which is what makes `atlas resume` possible.

### 7. Output — two files

```
~/.atlas/runs/obj_9f57ea5a3378/report.md    the document + run ledger
~/.atlas/runs/obj_9f57ea5a3378/run.json     objective, plan, every run, every
                                            artifact, usage, sources
```

The ledger is appended to every report regardless of what the narrative says:

```markdown
## Run ledger

| Task                  | Capability         | Agent                | Status    | Score | Attempts |
| t1_market             | market.landscape   | market_analyst       | succeeded | 0.88  | 1        |
| t2_shortlist          | companies.discover | company_scout        | succeeded | 0.88  | 1        |
| t3_profile            | company.profile    | -                    | succeeded | -     | 0        |
| t3_profile::0         | company.profile    | company_profiler     | succeeded | 0.88  | 1        |
| t3_profile::1         | company.profile    | company_profiler     | succeeded | 0.88  | 1        |
| t3_profile::2         | company.profile    | company_profiler     | succeeded | 0.88  | 1        |
| ...

### Cost and coverage
- Tasks: succeeded 17
- Model calls: 38
- Tokens: 5,080 in / 10,160 out (0 from cache)
- Estimated cost: $0.00
```

`t3_profile` with 0 attempts and no agent is the fan-out **parent** — it did no
work, it held the place while its children ran.

**8 planned tasks became 17** (fan-out tripled three of them). **17 tasks took 38
model calls** — roughly two each: one to do the work, one to grade it.

### In five lines

```
1. You write a sentence.
2. A model turns it into tasks wired together with {{references}}.
3. Code checks the wiring, then runs whatever can run, in parallel.
4. Each task's output lands on a shared board under task.<id>; the next task's
   {{references}} are resolved from that board before it starts.
5. The last task's text, plus a table of everything that ran, becomes report.md.
```

Steps 2 and 4 are the project. Everything else exists so step 4 keeps working
when a task fails, returns junk, or the money runs out.

---

## Startup sequence

Where execution begins, and what happens before the first model call.

**Entry point: `atlas/cli.py:438`**

```python
if __name__ == "__main__":
    app()
```

Six hops from keypress to first real work:

```
cli.py:438      app()                       ← START
   ↓            Typer parses argv, picks a command
cli.py:185      def run(objective, ...)     ← the "run" command
   ↓
cli.py:206      runtime = _runtime(...)     ← build the machine
   ↓
runtime.py:52   AtlasRuntime.__init__       ← assemble every part
   ↓
cli.py:222      asyncio.run(_go())          ← press GO
   ↓
engine.py:150   _plan()                     ← first model call
```

### What `AtlasRuntime.__init__` assembles

```
settings.ensure_dirs()              → mkdir -p $ATLAS_HOME/runs
build_llm()                         → AnthropicLLM, or OfflineLLM when --offline
EventBus()                          → empty log, no subscribers yet
build_registry(llm, settings, pack)
    ├─ load_pack("market_intel")    → imports packs/market_intel.py
    ├─ for each of 9 agents:
    │     tier "heavy"  → Opus @ high effort
    │     tier "worker" → Sonnet @ medium effort
    └─ register() builds AgentSpec from the agent's Pydantic models
       and indexes it by capability
ObjectiveManager(settings, bus)
    ├─ Store(db_path)               → opens atlas.db, CREATE TABLE ×4
    └─ bus.add_subscriber(_persist_event)   ← every event now auto-saves
AtlasEngine(...)
    ├─ Planner, Evaluator
    └─ self.graph = self._build()   → 6 nodes + edges, NOT yet compiled
```

After this the machine exists but has not moved. The graph is **built but not
compiled**, because compiling needs the checkpointer, which does not exist yet.

### Then `asyncio.run` starts it

```python
objective = await manager.create(prompt)         # validates ≥12 chars, mints obj_<id>
await manager.set_status(objective, PLANNING)    # first line in your log

config = {"configurable": {"thread_id": objective.id}, "recursion_limit": 240}

async with AsyncSqliteSaver.from_conn_string(checkpoints.sqlite) as saver:
    app = engine.compile(checkpointer=saver)     # ← compiled HERE
    async for snapshot in app.astream(initial, config, stream_mode="values"):
        await self._persist(snapshot)            # save after every step
```

`thread_id = objective.id` is the entire resume mechanism. `atlas resume <id>`
passes `initial = None` with the same thread id, and LangGraph continues from the
last checkpoint.

### Files created at startup

```
$ATLAS_HOME/atlas.db             step 6  — inspection (atlas show, atlas events)
$ATLAS_HOME/checkpoints.sqlite   step 11 — recovery (atlas resume)
$ATLAS_HOME/runs/<obj_id>/       at the end — the deliverable
```

---

## The execution graph

A LangGraph state machine with six nodes.

```
START → plan ──► schedule ──► run_task ×N ──► reconcile ──┬─► schedule
                   ▲                                      ├─► replan ──► schedule
                   └──────────────────────────────────────┤
                                            synthesize ◄───┘ → END
```

Only **two** nodes make decisions. This is the most important structural fact
about the codebase.

### `schedule` — the only admission control (`engine.py:197`)

The only thing that decides what may run:

```
1. which tasks are PENDING?
2. are their dependencies satisfied?   → no → wait
                                       → upstream failed → BLOCKED
3. does a condition say skip?          → yes → SKIPPED
4. does it fan out?                    → yes → expand into N children
                                              (then loop once more: children
                                               may be instantly ready)
5. sort by priority
6. admit until the global cap (6), respecting per-group caps (research: 4)
7. resolve every {{reference}} to a real value
8. bind the agent, mark RUNNING, dispatch
```

Step 7 is the design choice that makes parallel execution tractable: **a
dispatched task is fully self-contained.** It never reads shared state to work
out its own inputs.

### `reconcile` — the only decision point (`engine.py:510`)

The only thing that decides what happens next:

```
1. aggregate any fan-out whose children are all terminal
2. check budgets (cost / wall clock / task count)   → halt if blown
3. check for critical failures                      → replan if any
4. check for deadlock                               → halt if nothing can ever run
5. otherwise route: work remaining → schedule, nothing left → synthesize
```

### Why parallelism is safe

Each state field declares a **reducer** (`engine.py:77`):

```python
class AtlasState(TypedDict, total=False):
    runs:  Annotated[dict[str, TaskRun], merge_runs]    # dict union
    board: Annotated[Blackboard,         merge_boards]  # artifact union
    usage: Annotated[Usage,              add_usage]     # addition
```

A task branch returns **only its own delta** — `{"runs": {my_id: my_run}, ...}`.
Six branches cannot clobber each other because none of them ever returns the full
dict. Each even builds a fresh empty `Blackboard` and lets the reducer union it
in.

---

## Key concepts

### Capability indirection

Tasks name capabilities; `AgentRegistry.resolve()` (`registry.py:41`) binds them
to agents, cheapest-first with deterministic tie-breaking. The planner's whole
world model of your agents is a short text catalogue generated from their
Pydantic schemas, so it cannot drift from the code.

The nine agents in the `market_intel` pack:

| Capability | Agent | Does |
|---|---|---|
| `market.landscape` | Market Analyst | segments a market, sizes it, shows the arithmetic |
| `companies.discover` | Company Scout | verifiable shortlist against an ICP |
| `company.profile` | Company Profiler | how one business actually runs |
| `company.pains` | Business Problem Analyst | what is broken, and its annual cost |
| `opportunity.design` | AI Opportunity Engineer | specific automations + a 4-week proof test |
| `opportunity.rank` | Opportunity Ranker | value / feasibility / urgency / access |
| `gtm.strategy` | GTM Strategist | ICP, positioning, pricing, channels, 90-day plan |
| `evidence.research` | Research Specialist | closes one specific open question |
| `deliverable.compose` | Deliverable Composer | writes the final document |

### The blackboard

Agents never message each other. They read and write one key/value store
(`blackboard.py`) that travels inside the graph state.

One rule makes templating usable (`blackboard.py:93`):

- `"{{task.t2.companies}}"` — whole string is one reference → returns the **real
  list**
- `"Analyse {{task.t2.companies}} now"` — embedded → the list is **JSON-dumped
  into the text**

Without that distinction you could never pass a real list downstream, and
fan-out would be impossible.

An unresolvable reference raises `MissingReference` — it never silently returns
`None`. A typo becomes a task failure naming the bad reference.

### Agents

Six class attributes, no `run()` method:

```python
class CompanyProfiler(BaseAgent):
    agent_id     = "company_profiler"
    capabilities = ("company.profile",)
    tools        = ("web_search",)
    input_model  = CompanyInput       # Pydantic: what it needs
    output_model = CompanyProfile     # Pydantic: what it guarantees
    instructions = """You profile one company for a solution-selling team. ..."""
```

`BaseAgent.execute()` (`base_agent.py:187`) runs two phases:

1. **Gather evidence** — only if `web_search` is declared. Search, take dense
   notes with figures, dates and URLs, *do not answer yet*.
2. **Produce structure** — feed the evidence back in and fill `output_model`.

Splitting those matters: a model asked to search *and* populate fourteen schema
fields in one turn does both worse. Agents with no tools skip phase 1
automatically — inferred from `tools`, no flag required.

Because the Pydantic models *are* the contract, `input_schema`, `output_schema`
and the planner's catalogue are all derived. There is no second schema to keep in
sync.

`coerce_inputs()` (`base_agent.py:235`) bridges planner and agent: the planner
emits every input as a string, but upstream outputs are structured. Structured
value into a `str` field becomes indented JSON; JSON-looking text into a
`list`/`dict` field gets parsed; unknown keys are diverted into `extra_context`
rather than failing validation. This is why pack input models use
`str | dict | list = ""` for upstream-fed fields.

### Fan-out

A task that must process each element of a list it cannot know in advance:

```python
{
  "id": "t3_profile",
  "capability": "company.profile",
  "depends_on": ["t2_shortlist"],
  "fanout_over": "{{task.t2_shortlist.companies}}",
  "inputs": {"company": "{{item}}"}
}
```

At schedule time the engine resolves the list, writes each element to
`fanout.<parent>.<i>`, and clones the task per element with `{{item}}` rewritten.
Children get ids like `t3_profile::0`. The parent becomes a barrier consuming no
concurrency slot.

On completion the parent aggregates to
`{"items": [...], "count": n, "failed": [...]}` — all good → `SUCCEEDED`, some
good → `DEGRADED`, none → `FAILED`. That `items` key is what the next stage fans
out over, so fan-outs chain. Capped at 24 children.

### Quality grading

Two layers in `evaluator.py`.

**Layer one is free.** `structural_review()` runs with zero model calls and
catches empty fields, placeholder text (`"tbd"`, `"placeholder"`,
`"example.com"`, `"<your"`), and **duplication** — it flattens every string over
12 characters and fails if fewer than half are unique. That last check is the
anti-padding detector.

**Layer two is a critic**, prompted as a gatekeeper rather than a helper:

> *"You are not rewriting the work and not being helpful about it. You are
> deciding whether the next agent in the pipeline can safely build on this
> output."*

It scores completeness, groundedness, usefulness and specificity, and the code
takes **the minimum, not the average**:

```python
score = min(result.score, completeness, groundedness, usefulness, specificity)
```

Averaging would let perfect completeness mask fabricated figures. The critic
also receives the URLs the agent cited, so groundedness is checkable.

A critic that *itself* fails returns `score = quality_bar, verdict = ACCEPT,
evaluated_by = "unavailable"`. A broken reviewer must not fail healthy work.

**Then policy** (`evaluator.py:227`):

```
score ≥ bar (and not outright rejected) ──► ACCEPT
attempts remaining                      ──► RETRY   (with the critique attached)
task is not critical                    ──► DEGRADE
score ≥ 75% of bar                      ──► DEGRADE (near miss)
otherwise                               ──► FAIL
```

A retry is not a blind re-roll. The agent sees exactly why it was rejected:

```
# Revision required
A reviewer scored your previous attempt 0.52 against a bar of 0.70.
Problems found:
- Three of the five companies have no evidence_url
- Revenue bands are stated with no basis
Required fixes:
- Supply a verifiable URL for every company or drop it
Produce a corrected result. Do not repeat the same mistakes.
```

`decide_after_error()` inverts one rule: an `AgentInputError` **never retries**.
If the planner wired the wrong inputs, the same inputs fail identically — that
needs a replan, not three more attempts.

### Replanning

Replanning does not start over. It partitions the run three ways
(`engine.py:614`):

- **keep** — anything `succeeded` or `degraded`, with outputs intact
- **fresh** — the revised tasks for remaining work
- **retire** — anything pending the revision silently dropped, marked `SKIPPED`

The planner is told what finished (and must not recreate those ids), what failed
and why, and what is still pending, then asked to route around the problem rather
than retry the same shape of task.

The third partition is not bookkeeping: a dropped task left `PENDING` would never
become runnable and would trip the deadlock detector on the next cycle.

Bounded by `max_replans` (default 2).

---

## Failure handling

The distinction that drives most engine logic: **failed is not degraded.** A
degraded task produced something imperfect, and its dependents still run. In code
that is one constant — `SATISFIED_TASK_STATUS = {succeeded, degraded}`.

```
pending → running → succeeded   got there
                  → degraded    weaker than asked, usable, dependents proceed
                  → failed      could not do it
                  → skipped     a condition said don't bother
                  → blocked     something upstream failed
```

| Failure | Caught where | Outcome |
|---|---|---|
| Planner emits invalid DAG | `validate_plan` | 2 repair rounds with exact faults, then synthesize |
| Capability has no agent | validator + scheduler + `run_task` | caught at all three levels |
| Input reference unresolvable | `_schedule`, pre-dispatch | task `FAILED`, reference named |
| Agent raises | `_run_task` | `decide_after_error` — input errors never retry |
| Agent times out | `BaseAgent.run` | `AgentOutputError`, same path |
| Output structurally broken | `structural_review` | retry with critique, **no model call spent** |
| Output below bar | critic + `decide` | retry → degrade → fail |
| Critic itself fails | `Evaluator.evaluate` | accept at bar, marked `"unavailable"` |
| Upstream failed | `_dependency_verdict` | dependents `BLOCKED` immediately |
| All fan-out children fail | `_reconcile` | parent `FAILED`; partial → `DEGRADED` |
| Critical task failed | `_reconcile` | replan, bounded by `max_replans` |
| Replan drops a task | `_replan` | retired `SKIPPED` so it cannot fake a deadlock |
| Unreachable pending tasks | `_reconcile` | explicit deadlock halt |
| Cost / time / task ceiling | `_budget_halt` | halt, `DEGRADED`, **still synthesizes** |
| Model refusal | `_guard_refusal` | immediate, no retry |
| Auth / permission error | `NON_RETRYABLE` | immediate, no backoff |
| Unhandled engine error | `runtime._drive` | `FAILED` RunResult with partial state |
| Deliverable write fails | `compose_deliverable` | `path = None`, result intact |

**Every path reaches `synthesize`.** `END` is only ever reached through it. There
is no failure mode that produces nothing — only ones that produce a document
explaining what went wrong.

---

## Project layout

```
atlas/
├── cli.py                  8 commands + the live Rich view        ← ENTRY POINT (:438)
├── runtime.py              facade: submit / execute / resume
├── engine.py               the LangGraph state machine            ← the heart
├── planner.py              objective → validated DAG
├── evaluator.py            structural review + critic + policy
├── registry.py             capability → agent
├── base_agent.py           what an agent is
├── blackboard.py           shared state + {{reference}} resolution
├── models.py               the vocabulary (TaskSpec, TaskRun, Plan, Usage, ...)
├── llm.py                  the ONLY Anthropic client + offline double
├── deliverable.py          run → report.md + run.json
├── events.py               append-only event stream per objective
├── store.py                SQLite: objectives, plans, runs, events
├── objective_manager.py    objective lifecycle
├── config.py               Settings, env-overridable
├── demo.py                 a real DAG so --offline exercises everything
└── packs/
    ├── __init__.py         pack loading
    └── market_intel.py     9 agents + their typed contracts

tests/                      85 tests, no credentials required
```

Dependencies flow one way, no cycles:

```
cli → runtime → engine → {planner, evaluator, registry} → base_agent → llm → models
```

Two modules are everything's dependency: `models.py` (the vocabulary) and
`llm.py` (the only place a model is called). Two are nobody's: `cli.py` and
`demo.py`.

### Reading order

| # | Open | Read | Why |
|---|---|---|---|
| 1 | `cli.py` | `:185` — `def run` | where your command lands |
| 2 | `runtime.py` | `:52` — `__init__` | the parts list, in one place |
| 3 | `engine.py` | `:120` — `_build` | the 6 nodes and how they connect |
| 4 | `engine.py` | `:197` — `_schedule` | **the heart.** decides what runs |
| 5 | `engine.py` | `:510` — `_reconcile` | decides what happens next |

Read those five and you have the project. Everything else hangs off them.

---

## Configuration

Every setting is overridable from the environment. CLI flags beat environment,
environment beats defaults.

| Variable | Default | Meaning |
|---|---|---|
| `ANTHROPIC_API_KEY` | — | required unless `--offline` |
| `ATLAS_HOME` | `~/.atlas` | where the DBs and run artifacts live |
| `ATLAS_PLANNER_MODEL` | `claude-opus-5-5` | plans the DAG (effort: high) |
| `ATLAS_WORKER_MODEL` | `claude-sonnet-5-5` | most agents (effort: medium) |
| `ATLAS_CRITIC_MODEL` | `claude-sonnet-5-5` | grades every output |
| `ATLAS_SYNTHESIS_MODEL` | `claude-opus-5-5` | heavy agents + report |
| `ATLAS_MAX_CONCURRENCY` | `6` | global parallel task cap |
| `ATLAS_MAX_REPLANS` | `2` | replan budget |
| `ATLAS_MAX_TASKS` | `60` | plan size ceiling |
| `ATLAS_MAX_WALL_CLOCK_S` | `3600` | wall-clock budget |
| `ATLAS_COST_CEILING_USD` | `25.0` | spend ceiling |
| `ATLAS_QUALITY_BAR` | `0.7` | default bar when the planner omits one |
| `ATLAS_EVALUATION` | `true` | set `0` to skip grading entirely |
| `ATLAS_OFFLINE` | `false` | use the fake model |

Concurrency has two levels. The `research` group (web-search agents, the
expensive and rate-limit-prone ones) is capped at 4. `limit_for()` takes a
`min()` of group and global caps, so a misconfigured group can only ever be
*more* restrictive.

Cost accounting is real, not notional: `llm.py` holds a price table per model and
bills server-side web searches at $0.01 each by reading
`server_tool_use.web_search_requests` off the response. Unknown models fall back
to a price rather than zero, so a model swap cannot silently make the ceiling
unenforceable.

---

## CLI reference

```bash
atlas run <objective>        Execute end to end
    --offline                  no model, no network, no key
    --pack <name>              agent pack (default: market_intel)
    -c, --concurrency <n>      override parallel task cap
    --max-replans <n>
    --cost-ceiling <usd>
    --no-evaluation            skip grading (faster, worse)
    --plain                    line output instead of the live table
    --context '<json>'         extra context object for the planner

atlas plan <objective>       Produce and validate a DAG, do not execute
    --json                     machine-readable

atlas agents                 List registered agents and their contracts
atlas objectives             List recorded runs, with cost
atlas show <id>              Ledger for one run
atlas events <id>            Replay the event log
atlas resume <id>            Continue from the last checkpoint
atlas serve                  HTTP API — NOT IMPLEMENTED, see Known gaps
```

---

## Extending Atlas

### Add an agent

Subclass `BaseAgent`, set the six class attributes, add
`(Class, tier, limits)` to a `PACK`. The registry, planner catalogue, offline
fabricator and CLI pick it up with no other change.

```python
class CompetitorAnalyst(BaseAgent):
    agent_id     = "competitor_analyst"
    agent_name   = "Competitor Analyst"
    description  = "Maps the competitive field around one company."
    capabilities = ("competitors.map",)
    tools        = ("web_search",)
    input_model  = CompetitorInput
    output_model = CompetitorField
    instructions = """..."""

PACK = [
    ...,
    (CompetitorAnalyst, "worker", RESEARCH_LIMITS),
]
```

`tier` is `"heavy"` (Opus, high effort) or `"worker"` (Sonnet, medium).

### Add a domain

Write `packs/<name>.py` with input models, output models, agents and `PACK`, then
register it in `load_pack()`. Engine, planner, evaluator and synthesis are
untouched — that is the whole claim of the pack design, and
`test_pack_registry_covers_the_pipeline` guards it.

### Other extension points

| Want to | Touch |
|---|---|
| Add a condition operator | one branch in `evaluate_condition` + the `ConditionOp` literal |
| Swap persistence | `Store` is the only SQLite consumer; `ObjectiveManager` takes one by injection |
| Change grading | `CRITIC_SYSTEM` and `decide()` in `evaluator.py` |
| Change model tiers | `Settings` + `build_registry` |

---

## Testing

```bash
.venv/bin/python -m pytest -q          # 85 passed in ~4.6s
```

No credentials, no network. `OfflineLLM` (`llm.py:328`) walks any Pydantic
model's field annotations and fabricates schema-valid values — recursing into
nested models, picking the first `Literal` or enum member, seeded for
determinism. `demo.py` supplies a real DAG so the engine has something genuine to
execute.

| File | Tests | Covers |
|---|---|---|
| `test_engine.py` | 21 | full runs, dependency ordering, fan-out expand + aggregate, parallelism, both concurrency caps, replan recovery and retirement, replan budget, retry-with-critique, wall-clock and cost halts, unplannable objectives, event and state persistence, deliverable on disk, checkpoint round-trip |
| `test_blackboard.py` | 18 | type preservation, indexed paths, embedded rendering, missing references, all 10 condition operators |
| `test_agent_runtime.py` | 13 | the four `coerce_inputs` paths, `extra_context` diversion, prompt assembly, critique feedback, research-pass gating, timeout enforcement |
| `test_evaluator.py` | 14 | each structural check, the full `decide` matrix, REJECT override, input-errors-do-not-retry |
| `test_planner_validation.py` | 12 | every fault class, cycle detection, topological order, wire-format conversion |
| `test_registry.py` | 7 | capability resolution, cost tie-break, duplicate rejection, catalogue rendering |

The notable thing is *what* is tested: concurrency limits, deadlock, replan
retirement, budget halts and checkpoint round-trips — the orchestration
invariants, not just the happy path.

---

## Known gaps

1. **`atlas serve` does not work.** `cli.py:425` launches
   `uvicorn.run("atlas.api:api", ...)` and **`atlas/api.py` does not exist**.
   `fastapi`, `uvicorn[standard]` and `sse-starlette` are all declared
   dependencies, and `EventBus.subscribe`/`unsubscribe`/`close` already implement
   exactly the queue-with-sentinel protocol an SSE endpoint needs. The HTTP
   surface is designed-for and unwritten.

2. **One agent pack.** `available_packs()` returns `["market_intel"]`, so the
   domain-agnosticism is asserted by structure but demonstrated only once.

3. **Stranded config.** `Settings.seed` and `Settings.web_search_enabled` are
   read from the environment but never consulted — `OfflineLLM` takes its own
   seed default, and `tools = ("web_search",)` is decided per agent class with no
   global kill switch. `ExecutionLimits.max_web_searches` does flow through, so
   the dial exists, at the wrong altitude.

---

## Design principles

1. **Capability indirection** — the planner names capabilities; the registry
   binds agents. Swapping packs changes the application.
2. **Validate before execute** — a plan is machine-checked and repaired before a
   single task runs.
3. **One place per decision** — `schedule` decides what runs, `reconcile` decides
   what is next, `decide()` decides accept/retry/degrade/fail, `llm.py` holds
   every model call.
4. **Degraded is a first-class state** — partial results with stated gaps beat
   hidden ones.
5. **Deltas, not mutation** — nodes return only their own changes; reducers fold
   them; `TaskSpec` is never mutated.
6. **Self-contained dispatch** — inputs resolve before dispatch, so parallel
   tasks share nothing.
7. **Cheap checks before expensive ones** — structural review before the critic;
   `plan` before `run`.
8. **Observability cannot break execution** — dropped frames and swallowed
   subscriber errors, by design.
9. **Contracts from types** — Pydantic annotations *are* the schemas, the
   catalogue, and the offline fabricator's instructions.
10. **Every path ends in a document** — failure routes around, budgets halt
    gracefully, and the ledger always says what did not complete.
