# Multi-Agent Architecture Decision Guide

> When to use multi-agent over single-agent, and the three scenarios where multi-agent wins.

---

## Single-Agent vs Multi-Agent

**Single-agent**: all knowledge lives in one brain — simple, direct, efficient.

**Multi-agent**: communication overhead between agents increases cost and complexity.

### The Hidden Cost of Going Multi-Agent Too Early

1. **Context overhead** — each agent maintains its own independent context (typically **3–10x** the cost of a single agent)
2. **Latency** — every additional agent adds a network round-trip and a potential point of failure

> **Default to single-agent first.** Only adopt multi-agent when there is a **clear net positive benefit**.

---

## Three Scenarios Where Multi-Agent Wins

### 1. Context Protection

**Problem solved:** noise / context pollution

An agent working on Task A gets its attention diluted by a 5,000-word blog post returned from a search — and drifts into solving an unrelated Task B.

**Prerequisites (all three must hold):**

- Sub-tool calls return large results (e.g. 5,000-word blog post, or anything over ~1k tokens per search/task)
- Most returned information is *irrelevant* to the main task (even if factually correct)
- An ETL-style filter is required

**Solution:** spawn a child agent whose sole job is to **Extract, Transform, and Load** — filtering noise and surfacing only core conclusions.

> The agent's prime value: **preserve the core brain's clean context.** Protect the main agent from pollution.

---

### 2. Parallelization

**Problem solved:** insufficient coverage (e.g. Deep Research)

In the agent world, the core benefit of "parallelism" is **completeness**, not speed.

**Trade-off:** 3–10x increase in tokens in exchange for broader coverage.

**Prerequisites (all three must hold):**

- The original problem naturally decomposes into multiple sub-problems that:
  1. Do **not** need to share intermediate reasoning
  2. Have **no** strong sequential dependencies
- The information space is large enough that a single agent cannot cover it (e.g. deep research where a missed angle directly affects outcomes)
- The explicit cost trade-off is acceptable (not suitable for latency-sensitive or cost-constrained scenarios)

---

### 3. Specialization

**Problem solved:** capability dilution (tool/prompt conflicts)

#### 3a. Tool Overload

When a single agent has **15–20+ tools** — especially across unrelated domains — its ability to **choose the right tool** degrades noticeably.

**Symptoms:**

- The issue isn't whether the model *can* use a tool, but the **token cost and attention** spent *understanding and differentiating* between tool options
- A common signal: adding a new tool doesn't just fail to help — it **degrades** performance on existing tasks

**Solution:** split tools across role-specific specialized agents to significantly improve **tool selection accuracy** and **overall stability**.

#### 3b. System Prompt Specialization

System prompts can become a **source of conflict** when different tasks demand different behavioral modes:

- A customer support agent needs empathy, patience, and restraint
- A code review agent needs strictness, rigor, and rule-first thinking

Combining these produces inconsistent outputs — even oscillation and confusion on the same task.

**Solution:** dedicated agents with focused system prompts yield **more stable, more predictable results**.

#### 3c. Deep Domain Specialization

Some tasks demand **extremely deep and stable domain context** (e.g. law, healthcare, finance).

Cramming domain knowledge alongside general capabilities into one agent creates heavy contextual burden and degrades performance on other tasks. Offloading deep-domain tasks to dedicated agents lets each operate in its optimal context.

> Note: specialization introduces additional routing and coordination costs.

#### Specialization Prerequisites (all three must hold):

- Task boundaries are **clear**
- Role divisions are **well-defined**
- Routing decisions are **unambiguous**

> If even a human would struggle to decide who should handle a request, multi-agent specialization will **amplify confusion, not reduce errors**.

---

## Summary Decision Matrix

| Scenario | Problem | Key Signal | Cost |
|---|---|---|---|
| Context Protection | Noise / pollution | Tool returns >1k tokens of mostly irrelevant data | +1 filtering agent |
| Parallelization | Coverage gaps | Independent sub-problems in a large info space | 3–10x tokens |
| Specialization | Capability dilution | 15+ tools, conflicting prompts, or deep domains | Routing overhead |

---

*Note: These principles were independently validated through Lilo's initial bi-agent architecture design.*
