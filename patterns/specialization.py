"""
Specialization pattern — router + specialist agents.

Use when (any of these):
  1. Tool count exceeds 15-20, especially across unrelated domains
     → Signal: adding a new tool *degrades* existing task performance
  2. System prompts conflict (e.g. empathetic support vs. strict code review)
  3. Deep domain knowledge required (law, healthcare, finance)
     → The domain context burden hurts general-task performance

Prerequisites for positive ROI:
  - Task boundaries are clear
  - Role responsibilities are well-defined
  - Routing decisions are unambiguous (if humans can't route it, agents can't either)

How it works:
  - Router: an LLM call that classifies the request → picks a specialist
  - Specialists: each is an Agent with focused system_prompt + restricted tools
  - If routing fails or is ambiguous, falls back to a default specialist
"""

from dataclasses import dataclass, field
from agent import Agent
from llm import call_llm


@dataclass
class SpecialistConfig:
    """Configuration for a specialist agent."""
    name: str                          # unique identifier (used by router)
    description: str                   # what this specialist handles (shown to router)
    system_prompt: str                 # focused system prompt for this role
    tool_names: list[str] | None = None  # restricted tool set


class Router:
    """
    Routes incoming requests to the appropriate specialist agent.

    The router itself is an LLM call — it reads the request and picks
    the best-matching specialist based on their descriptions.

    Usage:
        router = Router(
            specialists=[
                SpecialistConfig(
                    name="code_reviewer",
                    description="Handles code review requests, PR feedback, and code quality questions.",
                    system_prompt="You are a strict code reviewer. Be precise, cite line numbers.",
                    tool_names=["read_file", "lint_code"],
                ),
                SpecialistConfig(
                    name="support_agent",
                    description="Handles customer support inquiries, billing, and account issues.",
                    system_prompt="You are a patient, empathetic customer support agent.",
                    tool_names=["lookup_account", "create_ticket"],
                ),
            ],
        )
        result = router.route("Can you review my pull request?")
    """

    def __init__(
        self,
        specialists: list[SpecialistConfig],
        model: str | None = None,
        provider: str | None = None,
        default_specialist: str | None = None,
    ):
        self.specialists = {s.name: s for s in specialists}
        self.model = model
        self.provider = provider
        self.default_specialist = default_specialist or specialists[0].name

    def route(self, user_message: str) -> str:
        """Classify the request, dispatch to specialist, return result."""
        chosen = self._classify(user_message)
        specialist_config = self.specialists.get(chosen, self.specialists[self.default_specialist])

        agent = Agent(
            system_prompt=specialist_config.system_prompt,
            tool_names=specialist_config.tool_names,
            model=self.model,
            provider=self.provider,
        )
        return agent.run(user_message)

    def _classify(self, user_message: str) -> str:
        """Use an LLM call to pick the right specialist."""
        specialist_descriptions = "\n".join(
            f"- {name}: {config.description}"
            for name, config in self.specialists.items()
        )

        system = (
            "You are a router. Your ONLY job is to pick which specialist should handle this request.\n"
            f"Available specialists:\n{specialist_descriptions}\n\n"
            "Respond with ONLY the specialist name, nothing else. "
            "If unsure, respond with the closest match."
        )

        response = call_llm(
            messages=[{"role": "user", "content": user_message}],
            system_prompt=system,
            model=self.model,
            provider=self.provider,
        )

        chosen = (response.text or "").strip().lower()

        # Fuzzy match: check if the response contains a known specialist name
        for name in self.specialists:
            if name in chosen:
                return name

        return self.default_specialist
