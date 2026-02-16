"""
Tool registry.

Decorate plain Python functions with @tool to make them available to agents.
"""

import inspect
import json
from typing import Callable

# Global registry: tool_name -> {function, schema}
_REGISTRY: dict[str, dict] = {}


def tool(name: str, description: str):
    """
    Register a function as an agent tool.

    The function's parameters become the tool's input schema.
    Type hints are mapped to JSON Schema types.

    Usage:
        @tool("search_web", "Search the web for a query")
        def search_web(query: str) -> str:
            return "results..."
    """
    def decorator(fn: Callable) -> Callable:
        # Build input schema from function signature
        sig = inspect.signature(fn)
        properties = {}
        required = []

        type_map = {str: "string", int: "integer", float: "number", bool: "boolean"}

        for param_name, param in sig.parameters.items():
            annotation = param.annotation
            json_type = type_map.get(annotation, "string")
            properties[param_name] = {"type": json_type}
            if param.default is inspect.Parameter.empty:
                required.append(param_name)

        schema = {
            "name": name,
            "description": description,
            "input_schema": {
                "type": "object",
                "properties": properties,
                "required": required,
            },
        }

        _REGISTRY[name] = {"function": fn, "schema": schema}
        fn._tool_name = name
        return fn

    return decorator


def get_tool_schemas(tool_names: list[str] | None = None) -> list[dict]:
    """Get tool schemas in the format expected by call_llm()."""
    if tool_names is None:
        return [entry["schema"] for entry in _REGISTRY.values()]
    return [_REGISTRY[n]["schema"] for n in tool_names if n in _REGISTRY]


def execute_tool(name: str, input: dict) -> str:
    """Execute a registered tool by name. Returns the result as a string."""
    entry = _REGISTRY.get(name)
    if not entry:
        return f"Error: unknown tool '{name}'"
    try:
        result = entry["function"](**input)
        return str(result)
    except Exception as e:
        return f"Error executing {name}: {e}"


def list_tools() -> list[str]:
    """List all registered tool names."""
    return list(_REGISTRY.keys())
