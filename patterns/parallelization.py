"""
Parallelization pattern — fan-out / fan-in.

Use when:
  - The problem naturally decomposes into independent sub-questions
  - Sub-questions don't need shared intermediate reasoning
  - Coverage matters more than cost/latency
  - e.g. deep research where a missed angle could affect outcomes

How it works:
  - You declare a list of sub-questions at design time
  - Each sub-question gets its own agent running concurrently
  - Results are collected and returned as a dict
  - The orchestrator (your code) decides how to merge/use them

Cost note:
  - This is a 3-10x token multiplier in exchange for coverage
  - Not suitable for latency-sensitive or cost-constrained scenarios
"""

import asyncio
from dataclasses import dataclass
from agent import Agent


@dataclass
class SubQuestion:
    """A single sub-question to be solved by a parallel agent."""
    key: str          # identifier for this sub-question's result
    query: str        # the question to ask
    system_prompt: str = "You are a helpful research assistant. Be thorough and specific."
    tool_names: list[str] | None = None


async def _run_agent_async(sub_q: SubQuestion, model: str | None, provider: str | None) -> tuple[str, str]:
    """Run a single agent in an async context."""
    agent = Agent(
        system_prompt=sub_q.system_prompt,
        tool_names=sub_q.tool_names,
        model=model,
        provider=provider,
    )
    # Run the synchronous agent.run() in a thread to not block the event loop
    loop = asyncio.get_event_loop()
    result = await loop.run_in_executor(None, agent.run, sub_q.query)
    return sub_q.key, result


async def _parallel_solve_async(
    sub_questions: list[SubQuestion],
    model: str | None = None,
    provider: str | None = None,
) -> dict[str, str]:
    """Run all sub-questions concurrently, return results keyed by sub_q.key."""
    tasks = [_run_agent_async(sq, model, provider) for sq in sub_questions]
    results = await asyncio.gather(*tasks)
    return dict(results)


def parallel_solve(
    sub_questions: list[SubQuestion],
    model: str | None = None,
    provider: str | None = None,
) -> dict[str, str]:
    """
    Fan out sub-questions to parallel agents, fan in results.

    Returns a dict mapping each SubQuestion.key to its agent's response.

    Usage:
        results = parallel_solve([
            SubQuestion(key="pricing", query="What are the pricing models for X?"),
            SubQuestion(key="compliance", query="What compliance certs does X have?"),
            SubQuestion(key="competitors", query="Who are X's main competitors?"),
        ])

        for key, answer in results.items():
            print(f"--- {key} ---")
            print(answer)
    """
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        loop = None

    if loop and loop.is_running():
        # Already in an async context — create a new thread to avoid nested event loops
        import concurrent.futures
        with concurrent.futures.ThreadPoolExecutor() as pool:
            future = pool.submit(asyncio.run, _parallel_solve_async(sub_questions, model, provider))
            return future.result()
    else:
        return asyncio.run(_parallel_solve_async(sub_questions, model, provider))
