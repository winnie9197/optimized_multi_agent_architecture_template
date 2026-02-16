"""
Single agent — the default starting point.

Start here. Only reach for patterns/ when you hit a specific wall.
"""

from llm import call_llm, LLMResponse
from tools import get_tool_schemas, execute_tool


class Agent:
    """
    A single agent that runs an agentic tool-use loop.

    Usage:
        agent = Agent(
            system_prompt="You are a helpful assistant.",
            tool_names=["search_web", "calculate"],  # registered via @tool
        )
        result = agent.run("What is 2 + 2?")
    """

    def __init__(
        self,
        system_prompt: str = "You are a helpful assistant.",
        tool_names: list[str] | None = None,
        model: str | None = None,
        provider: str | None = None,
        max_turns: int = 10,
    ):
        self.system_prompt = system_prompt
        self.tool_names = tool_names
        self.model = model
        self.provider = provider
        self.max_turns = max_turns

    def run(self, user_message: str) -> str:
        """Run the agent loop. Returns the final text response."""
        messages = [{"role": "user", "content": user_message}]
        tools = get_tool_schemas(self.tool_names)

        for turn in range(self.max_turns):
            response = call_llm(
                messages=messages,
                tools=tools,
                system_prompt=self.system_prompt,
                model=self.model,
                provider=self.provider,
            )

            # If no tool calls, we're done
            if not response.tool_calls:
                return response.text or ""

            # Build assistant message with text + tool_use blocks
            assistant_content = []
            if response.text:
                assistant_content.append({"type": "text", "text": response.text})
            for tc in response.tool_calls:
                assistant_content.append({
                    "type": "tool_use",
                    "id": tc.id,
                    "name": tc.name,
                    "input": tc.input,
                })
            messages.append({"role": "assistant", "content": assistant_content})

            # Execute each tool and append results
            tool_results = []
            for tc in response.tool_calls:
                result = self._execute_tool(tc.name, tc.input)
                tool_results.append({
                    "type": "tool_result",
                    "tool_use_id": tc.id,
                    "content": result,
                })
            messages.append({"role": "user", "content": tool_results})

        return response.text or "(max turns reached)"

    def _execute_tool(self, name: str, input: dict) -> str:
        """
        Execute a tool call. Override this in subclasses to add
        pre/post-processing (e.g. context protection filtering).
        """
        return execute_tool(name, input)
