"""
LLM abstraction layer.

Swap between Claude and Gemini by setting LLM_PROVIDER env var.
Default: anthropic
"""

import os
import json
from dataclasses import dataclass


# ---------------------------------------------------------------------------
# Unified response types
# ---------------------------------------------------------------------------

@dataclass
class ToolCall:
    id: str
    name: str
    input: dict


@dataclass
class LLMResponse:
    """Provider-agnostic response from an LLM call."""
    text: str | None  # final text content (None if the model only made tool calls)
    tool_calls: list[ToolCall]  # empty list if no tool use
    stop_reason: str  # "end_turn", "tool_use", etc.
    raw: object  # original SDK response for debugging


# ---------------------------------------------------------------------------
# Provider implementations
# ---------------------------------------------------------------------------

def _call_anthropic(messages: list[dict], tools: list[dict], system_prompt: str, model: str) -> LLMResponse:
    import anthropic

    client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY from env

    kwargs = {
        "model": model or "claude-sonnet-4-5-20250929",
        "max_tokens": 4096,
        "messages": messages,
    }
    if system_prompt:
        kwargs["system"] = system_prompt
    if tools:
        kwargs["tools"] = tools

    response = client.messages.create(**kwargs)

    text_parts = []
    tool_calls = []
    for block in response.content:
        if block.type == "text":
            text_parts.append(block.text)
        elif block.type == "tool_use":
            tool_calls.append(ToolCall(id=block.id, name=block.name, input=block.input))

    return LLMResponse(
        text="\n".join(text_parts) if text_parts else None,
        tool_calls=tool_calls,
        stop_reason=response.stop_reason,
        raw=response,
    )


def _call_gemini(messages: list[dict], tools: list[dict], system_prompt: str, model: str) -> LLMResponse:
    from google import genai
    from google.genai import types

    client = genai.Client()  # reads GOOGLE_API_KEY from env

    # Convert tools from Anthropic format -> Gemini function declarations
    gemini_tools = None
    if tools:
        declarations = []
        for t in tools:
            declarations.append(types.FunctionDeclaration(
                name=t["name"],
                description=t.get("description", ""),
                parameters=t.get("input_schema", {}),
            ))
        gemini_tools = [types.Tool(function_declarations=declarations)]

    # Convert messages from Anthropic format -> Gemini format
    gemini_contents = []
    for msg in messages:
        role = "user" if msg["role"] == "user" else "model"
        if isinstance(msg["content"], str):
            gemini_contents.append(types.Content(role=role, parts=[types.Part.from_text(text=msg["content"])]))
        elif isinstance(msg["content"], list):
            parts = []
            for block in msg["content"]:
                if isinstance(block, dict):
                    if block.get("type") == "text":
                        parts.append(types.Part.from_text(text=block["text"]))
                    elif block.get("type") == "tool_use":
                        parts.append(types.Part.from_function_call(
                            name=block["name"],
                            args=block["input"],
                        ))
                    elif block.get("type") == "tool_result":
                        parts.append(types.Part.from_function_response(
                            name=block.get("tool_use_id", "unknown"),
                            response={"result": block.get("content", "")},
                        ))
            if parts:
                gemini_contents.append(types.Content(role=role, parts=parts))

    config = types.GenerateContentConfig(
        system_instruction=system_prompt if system_prompt else None,
        tools=gemini_tools,
    )

    response = client.models.generate_content(
        model=model or "gemini-2.0-flash",
        contents=gemini_contents,
        config=config,
    )

    # Parse response
    text_parts = []
    tool_calls = []
    if response.candidates and response.candidates[0].content:
        for part in response.candidates[0].content.parts:
            if part.text:
                text_parts.append(part.text)
            elif part.function_call:
                fc = part.function_call
                tool_calls.append(ToolCall(
                    id=fc.name,  # Gemini doesn't have separate IDs
                    name=fc.name,
                    input=dict(fc.args) if fc.args else {},
                ))

    stop_reason = "tool_use" if tool_calls else "end_turn"

    return LLMResponse(
        text="\n".join(text_parts) if text_parts else None,
        tool_calls=tool_calls,
        stop_reason=stop_reason,
        raw=response,
    )


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

PROVIDERS = {
    "anthropic": _call_anthropic,
    "gemini": _call_gemini,
}


def call_llm(
    messages: list[dict],
    tools: list[dict] | None = None,
    system_prompt: str = "",
    model: str | None = None,
    provider: str | None = None,
) -> LLMResponse:
    """
    Call an LLM with tool support.

    Provider is resolved in order: explicit arg > LLM_PROVIDER env var > "anthropic"
    """
    provider = provider or os.environ.get("LLM_PROVIDER", "anthropic")
    call_fn = PROVIDERS.get(provider)
    if not call_fn:
        raise ValueError(f"Unknown provider: {provider}. Choose from: {list(PROVIDERS.keys())}")
    return call_fn(messages, tools or [], system_prompt, model)
