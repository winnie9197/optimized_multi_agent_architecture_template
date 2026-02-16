# How to Use This Template

## Quick Start

```bash
# 1. Copy this template into your new project
cp -r multi_agent_workflow_template/ my-project/
cd my-project/

# 2. Install dependencies
pip install -r requirements.txt

# 3. Set your API key
export ANTHROPIC_API_KEY=sk-...
# or for Gemini:
export GOOGLE_API_KEY=...
export LLM_PROVIDER=gemini

# 4. Run the demo to verify everything works
python example.py all
```

---

## Step-by-Step: Building Your Agent

### Step 1: Start with a single agent

Always start here. Do not jump to multi-agent patterns.

```python
from tools import tool
from agent import Agent

# Define your tools as plain Python functions
@tool("get_weather", "Get the current weather for a city")
def get_weather(city: str) -> str:
    # your implementation
    return call_weather_api(city)

@tool("send_email", "Send an email to a recipient")
def send_email(to: str, subject: str, body: str) -> str:
    # your implementation
    return "sent"

# Create and run your agent
agent = Agent(
    system_prompt="You are a personal assistant. Be concise and helpful.",
    tool_names=["get_weather", "send_email"],
)
result = agent.run("What's the weather in Tokyo? If it's cold, email me a reminder to bring a jacket.")
```

**Stay here until you hit a specific problem.** If the agent works, you're done.

---

### Step 2: Diagnose the problem

Only move to a pattern if you observe one of these symptoms:

| Symptom | Pattern to use | Go to |
|---------|---------------|-------|
| A tool returns huge results and the agent gets confused or goes off-track | Context Protection | Step 3a |
| You need to cover a large search/research space and single agent misses angles | Parallelization | Step 3b |
| You have 15+ tools and adding new ones makes existing tasks worse | Specialization | Step 3c |
| Your system prompt has conflicting instructions (be strict AND be empathetic) | Specialization | Step 3c |
| A task needs deep domain knowledge that drowns out general ability | Specialization | Step 3c |

**If your symptom isn't in this table, the answer is probably "improve your single agent"** — better system prompt, better tools, or fewer tools.

---

### Step 3a: Context Protection

**Problem:** A tool returns 1000+ tokens of mostly irrelevant info, and the agent's context gets polluted.

**How it works:** Swap `Agent` for `ContextProtectionAgent`. It automatically intercepts tool outputs above a token threshold and passes them through a sub-agent that extracts only what's relevant.

```python
from patterns.context_protection import ContextProtectionAgent

agent = ContextProtectionAgent(
    system_prompt="You are a research assistant.",
    tool_names=["search_web"],

    # -- These two params are what you customize --
    token_threshold=500,       # tool outputs below this pass through directly
    extraction_prompt=(
        "Extract only pricing information and specific numbers. "
        "Drop personal anecdotes, opinions, and background info."
    ),
)
result = agent.run("What does cloud hosting cost for a small startup?")
```

**Tuning:**
- `token_threshold`: Start at 1000. Lower it if you still see noise. Raise it if you're paying for unnecessary sub-agent calls.
- `extraction_prompt`: Be specific. "Extract pricing info" is better than "extract relevant info". The more precise, the less noise gets through.

**Cost:** One extra LLM call per tool output that exceeds the threshold. If most tool calls are under threshold, cost is near zero.

---

### Step 3b: Parallelization

**Problem:** The question is too broad for one agent to cover thoroughly. You need multiple angles researched independently.

**How it works:** You declare a list of sub-questions. Each gets its own agent running concurrently. Results come back as a dict.

```python
from patterns.parallelization import parallel_solve, SubQuestion

results = parallel_solve([
    SubQuestion(
        key="market_size",
        query="What is the current market size for AI-powered legal tools?",
        tool_names=["search_web"],
    ),
    SubQuestion(
        key="competitors",
        query="Who are the top 5 competitors in AI legal tech?",
        tool_names=["search_web"],
    ),
    SubQuestion(
        key="regulations",
        query="What regulations apply to AI use in legal practice?",
        system_prompt="You are a legal research specialist. Cite specific regulations.",
        tool_names=["search_web"],
    ),
])

# Use results however you need
for key, answer in results.items():
    print(f"\n## {key}\n{answer}")
```

**Design-time checklist before using this:**
- [ ] Sub-questions are truly independent (no question depends on another's answer)
- [ ] There's no required ordering between them
- [ ] The cost of N parallel agents is acceptable (roughly N x single-agent cost)
- [ ] Coverage/thoroughness matters more than speed or cost

**If sub-questions depend on each other**, don't use this pattern. Run them sequentially with a single agent instead.

---

### Step 3c: Specialization

**Problem:** One agent is doing too many unrelated things, and performance is degrading.

**How it works:** Define specialist agents with focused roles, then use a Router to dispatch requests.

```python
from patterns.specialization import Router, SpecialistConfig

router = Router(
    specialists=[
        SpecialistConfig(
            name="code_reviewer",
            description="Code review, PR feedback, and code quality questions.",
            system_prompt="You are a strict code reviewer. Be precise. Cite line numbers.",
            tool_names=["read_file", "lint_code", "run_tests"],
        ),
        SpecialistConfig(
            name="support_agent",
            description="Customer support, billing, account issues.",
            system_prompt="You are a patient customer support agent. Be empathetic.",
            tool_names=["lookup_account", "create_ticket", "check_billing"],
        ),
        SpecialistConfig(
            name="data_analyst",
            description="Data analysis, SQL queries, chart generation.",
            system_prompt="You are a precise data analyst. Show your work.",
            tool_names=["run_sql", "create_chart"],
        ),
    ],
    default_specialist="support_agent",  # fallback when routing is ambiguous
)

result = router.route("Can you review the changes in auth.py?")
# → routes to code_reviewer

result = router.route("I'm being charged twice for my subscription")
# → routes to support_agent
```

**Prerequisites — all three must be true:**
- [ ] Task boundaries are clear (you can describe each specialist in one sentence)
- [ ] Role responsibilities don't overlap much
- [ ] A human could easily decide which specialist should handle any given request

**If routing is ambiguous** (e.g., "review this billing code" — is it code review or billing support?), multi-agent will make it worse. Either merge the specialists or make the boundaries sharper.

---

## Combining Patterns

Patterns can be layered. A specialist agent can use context protection internally:

```python
from patterns.context_protection import ContextProtectionAgent
from patterns.specialization import Router, SpecialistConfig

# A specialist that also filters noisy tool outputs
research_agent = ContextProtectionAgent(
    system_prompt="You are a research specialist.",
    tool_names=["search_web"],
    token_threshold=500,
    extraction_prompt="Extract only factual claims with citations.",
)

# But you'd wire this into the Router by subclassing or composing manually.
# The Router creates Agent instances internally — to use ContextProtectionAgent
# as a specialist, fork the Router._classify + dispatch logic.
```

---

## Switching LLM Providers

The entire template is provider-agnostic via `llm.py`.

```bash
# Use Claude (default)
export LLM_PROVIDER=anthropic
export ANTHROPIC_API_KEY=sk-...

# Use Gemini
export LLM_PROVIDER=gemini
export GOOGLE_API_KEY=...
```

Or pass it explicitly:

```python
agent = Agent(
    system_prompt="...",
    provider="gemini",
    model="gemini-2.0-flash",
)
```

---

## File Reference

| File | What it does | When to modify |
|------|-------------|----------------|
| `llm.py` | LLM abstraction layer | Adding a new provider (e.g. OpenAI) |
| `tools.py` | Tool registry + `@tool` decorator | Rarely — just use `@tool` in your own files |
| `agent.py` | Single agent loop | Rarely — this is the stable base |
| `patterns/context_protection.py` | ETL sub-agent for noisy tool outputs | Adjusting threshold/extraction logic |
| `patterns/parallelization.py` | Fan-out/fan-in for parallel sub-questions | Adjusting concurrency or result merging |
| `patterns/specialization.py` | Router + specialist agents | Adding new specialist roles |
| `example.py` | Runnable demo | Delete this in your project, it's just a demo |

---

## Decision Cheat Sheet

```
Start with single agent (agent.py)
       │
       ▼
   Is it working?
    ┌──┴──┐
   Yes    No
    │      │
  Done.    ▼
       What's the symptom?
       ┌────────┬─────────────┬──────────────┐
       │        │             │              │
   Tool noise  Need more   15+ tools or   Conflicting
   polluting   coverage    performance    prompts /
   context     of a large  degrades when  deep domain
       │       info space  adding tools        │
       ▼        ▼             │              │
   Context   Parallel.    ◄──┴──────────────┘
   Protection               Specialization
```
