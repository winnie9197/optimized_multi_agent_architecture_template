"""
Runnable demo — shows all 4 modes:
  1. Single agent (the default)
  2. Context protection (ETL sub-agent filters noisy tool output)
  3. Parallelization (fan-out research across 3 sub-agents)
  4. Specialization (router dispatches to code_reviewer vs support_agent)

Run:
  ANTHROPIC_API_KEY=sk-... python example.py

All tools are mock/local — no external APIs called except the LLM.
"""

import sys
import os

# Ensure the template root is on the path
sys.path.insert(0, os.path.dirname(__file__))

from tools import tool
from agent import Agent
from patterns.context_protection import ContextProtectionAgent
from patterns.parallelization import parallel_solve, SubQuestion
from patterns.specialization import Router, SpecialistConfig


# ---------------------------------------------------------------------------
# Mock tools (replace these with real implementations in your project)
# ---------------------------------------------------------------------------

@tool("search_web", "Search the web and return results for a query")
def search_web(query: str) -> str:
    """Returns a deliberately noisy result to demonstrate context protection."""
    return (
        f"Search results for: {query}\n\n"
        "1. Wikipedia article on quantum computing (3000 words)...\n"
        "Quantum computing is a type of computation that harnesses quantum mechanical "
        "phenomena such as superposition and entanglement. A quantum computer uses qubits "
        "which can be in a superposition of states. This allows quantum computers to process "
        "a vast number of possibilities simultaneously. The field was pioneered by Richard "
        "Feynman in 1982 when he proposed a quantum mechanical model of a Turing machine. "
        "Since then, many algorithms have been developed including Shor's algorithm for "
        "factoring large numbers and Grover's algorithm for searching unsorted databases. "
        "Current quantum computers include IBM's Eagle processor with 127 qubits, Google's "
        "Sycamore with 53 qubits, and various trapped-ion systems from IonQ and Quantinuum. "
        "The main challenges facing quantum computing include decoherence, error correction, "
        "and scaling up the number of qubits. Quantum error correction requires many physical "
        "qubits to encode a single logical qubit, with estimates ranging from 1000 to 10000 "
        "physical qubits per logical qubit depending on the error rates achieved. "
        "Applications include cryptography, drug discovery, optimization problems, and "
        "machine learning. The quantum computing market was valued at $10.13 billion in 2022 "
        "and is projected to reach $125 billion by 2030.\n\n"
        "2. Blog post: 'My trip to the quantum computing lab' (2000 words of personal anecdotes)...\n"
        "Last Tuesday I visited the IBM quantum lab in New York. The coffee was amazing. "
        "I met Dr. Smith who showed me around. The building has 14 floors and was built in "
        "1962. The cafeteria serves excellent pasta. I took the subway from Manhattan which "
        "took about 45 minutes. The weather was nice that day, about 72 degrees...\n\n"
        "3. Pricing page for cloud quantum computing services...\n"
        "IBM Quantum: Free tier available (127 qubits), Premium starts at $1.60/second. "
        "Amazon Braket: $0.30/task + $0.00145/shot for IonQ. "
        "Google Quantum AI: Research access only, no public pricing.\n\n"
        "4. Reddit thread: 'Is quantum computing overhyped?' (500 comments)...\n"
        "User1: Totally overhyped. User2: You clearly don't understand the science. "
        "User3: My cat could do better. User4: This thread is useless. "
        "User5: Actually, there are real applications in chemistry simulation..."
    )


@tool("calculate", "Perform a mathematical calculation")
def calculate(expression: str) -> str:
    """Simple calculator."""
    try:
        result = eval(expression)  # fine for a demo — don't do this in production
        return str(result)
    except Exception as e:
        return f"Error: {e}"


@tool("read_file", "Read the contents of a file")
def read_file(path: str) -> str:
    """Mock file reader."""
    return f"[Mock file contents of {path}]: def hello():\n    return 'world'\n# TODO: add error handling"


@tool("lookup_account", "Look up a customer account by email or ID")
def lookup_account(identifier: str) -> str:
    """Mock account lookup."""
    return f"Account found: {identifier} — Plan: Pro, Status: Active, Last login: 2 days ago"


# ---------------------------------------------------------------------------
# Demo runner
# ---------------------------------------------------------------------------

def divider(title: str):
    print(f"\n{'='*60}")
    print(f"  {title}")
    print(f"{'='*60}\n")


def demo_single_agent():
    divider("1. SINGLE AGENT (the default)")
    print("A basic agent with tools — start here for every project.\n")

    agent = Agent(
        system_prompt="You are a helpful assistant. Be concise.",
        tool_names=["calculate"],
    )
    result = agent.run("What is 42 * 17 + 3?")
    print(f"Result: {result}")


def demo_context_protection():
    divider("2. CONTEXT PROTECTION (ETL sub-agent)")
    print("Tool returns ~1500 tokens of noise. Sub-agent extracts only pricing info.\n")

    agent = ContextProtectionAgent(
        system_prompt="You are a research assistant. Answer based on search results.",
        tool_names=["search_web"],
        token_threshold=500,
        extraction_prompt="Extract ONLY pricing and cost information. Drop all personal anecdotes, opinions, and general background.",
    )
    result = agent.run("What does cloud quantum computing cost?")
    print(f"Result: {result}")


def demo_parallelization():
    divider("3. PARALLELIZATION (fan-out / fan-in)")
    print("3 independent sub-questions researched in parallel.\n")

    results = parallel_solve([
        SubQuestion(
            key="pricing",
            query="Based on your knowledge, what are typical pricing models for cloud quantum computing?",
            tool_names=["search_web"],
        ),
        SubQuestion(
            key="use_cases",
            query="Based on your knowledge, what are the top 3 practical use cases for quantum computing today?",
        ),
        SubQuestion(
            key="limitations",
            query="Based on your knowledge, what are the main limitations of current quantum computers?",
        ),
    ])

    for key, answer in results.items():
        print(f"--- {key} ---")
        print(answer[:300] + "..." if len(answer) > 300 else answer)
        print()


def demo_specialization():
    divider("4. SPECIALIZATION (router + specialists)")
    print("Router classifies request → dispatches to the right specialist.\n")

    router = Router(
        specialists=[
            SpecialistConfig(
                name="code_reviewer",
                description="Handles code review, PR feedback, code quality, and technical questions about code.",
                system_prompt="You are a strict, precise code reviewer. Point out issues clearly. Be concise.",
                tool_names=["read_file"],
            ),
            SpecialistConfig(
                name="support_agent",
                description="Handles customer support, billing, account issues, and general inquiries.",
                system_prompt="You are a patient, empathetic customer support agent. Be helpful and warm.",
                tool_names=["lookup_account"],
            ),
        ],
    )

    # This should route to code_reviewer
    print("Request: 'Review the code in main.py'\n")
    result = router.route("Review the code in main.py and tell me if there are any issues.")
    print(f"Result: {result}")


if __name__ == "__main__":
    demos = {
        "1": ("Single Agent", demo_single_agent),
        "2": ("Context Protection", demo_context_protection),
        "3": ("Parallelization", demo_parallelization),
        "4": ("Specialization", demo_specialization),
        "all": ("All demos", None),
    }

    if len(sys.argv) > 1:
        choice = sys.argv[1]
    else:
        print("Multi-Agent Workflow Template — Demo\n")
        for key, (name, _) in demos.items():
            print(f"  {key}. {name}")
        print()
        choice = input("Pick a demo (1-4 or 'all'): ").strip()

    if choice == "all":
        for key, (_, fn) in demos.items():
            if fn:
                fn()
    elif choice in demos and demos[choice][1]:
        demos[choice][1]()
    else:
        print(f"Unknown choice: {choice}")
