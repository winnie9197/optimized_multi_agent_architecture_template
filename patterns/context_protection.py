"""
Context Protection pattern — ETL sub-agent.

Use when:
  - A tool returns >1k tokens of mostly irrelevant information
  - The noise risks polluting the parent agent's context
  - You need to extract only the relevant bits before the parent sees them

How it works:
  - Overrides _execute_tool() in the base Agent
  - After each tool call, checks if the result exceeds a token threshold
  - If yes, spawns a lightweight sub-agent to filter/summarize the output
  - The parent agent only sees the filtered result — context stays clean
"""

from agent import Agent
from llm import call_llm


def _estimate_tokens(text: str) -> int:
    """Rough token estimate: ~4 chars per token for English text."""
    return len(text) // 4


class ContextProtectionAgent(Agent):
    """
    An agent that automatically filters noisy tool outputs through a sub-agent.

    Args:
        token_threshold: Tool outputs above this token count get filtered.
                         Below this, they pass through directly (no extra cost).
        extraction_prompt: Instructions for the sub-agent on what to extract.
                           Make this specific to your use case.

    Example:
        agent = ContextProtectionAgent(
            system_prompt="You are a research assistant.",
            tool_names=["search_web"],
            token_threshold=500,
            extraction_prompt="Extract only facts about pricing. Ignore everything else.",
        )
    """

    def __init__(
        self,
        extraction_prompt: str = "Extract only the information directly relevant to the user's query. Be concise. Drop everything irrelevant.",
        token_threshold: int = 1000,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.extraction_prompt = extraction_prompt
        self.token_threshold = token_threshold

    def _execute_tool(self, name: str, input: dict) -> str:
        """Execute tool, then filter through sub-agent if output is too large."""
        from tools import execute_tool
        raw_result = execute_tool(name, input)

        if _estimate_tokens(raw_result) <= self.token_threshold:
            return raw_result

        # Sub-agent filters the noise
        filtered = self._run_etl_subagent(raw_result, input)
        return filtered

    def _run_etl_subagent(self, raw_result: str, original_input: dict) -> str:
        """
        Spawn a one-shot sub-agent to extract relevant info from noisy output.
        No tools — just an LLM call with the raw data and extraction instructions.
        """
        system = (
            f"{self.extraction_prompt}\n\n"
            f"The original tool was called with these inputs: {original_input}\n"
            f"Below is the raw tool output. Extract ONLY what's relevant. Be concise."
        )

        response = call_llm(
            messages=[{"role": "user", "content": raw_result}],
            system_prompt=system,
            model=self.model,
            provider=self.provider,
        )

        return response.text or raw_result  # fallback to raw if extraction fails
