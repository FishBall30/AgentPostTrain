"""One source for six flat tool schemas and strict argument validation.

This implements the schema subset used here, not a general JSON Schema engine.
No type coercion, inferred slots, dynamic imports or arbitrary code execution.
"""
from __future__ import annotations

from copy import deepcopy
import re
from typing import Any

from .errors import ToolError

IDENTIFIER = {"type": "string", "minLength": 1, "maxLength": 64,
              "pattern": r"^[A-Za-z0-9_-]+$"}
QUANTITY = {"type": "integer", "minimum": 1, "maximum": 100}


def _tool(description: str, **properties: dict[str, Any]) -> dict[str, Any]:
    return {"description": description, "parameters": {
        "type": "object", "properties": deepcopy(properties),
        "required": list(properties), "additionalProperties": False,
    }}


TOOL_SPECS = {
    "get_order": _tool("Read one synthetic order.", order_id=IDENTIFIER),
    "get_policy": _tool("Read the change policy and current eligibility.", order_id=IDENTIFIER),
    "check_inventory": _tool("Check available unreserved units; does not reserve stock.",
                             sku=IDENTIFIER, quantity=QUANTITY),
    "quote_change": _tool("Create a server-side quote bound to the current order version.",
                          order_id=IDENTIFIER, target_sku=IDENTIFIER, quantity=QUANTITY),
    "apply_change": _tool("Atomically apply a quote with an idempotency key.",
                          order_id=IDENTIFIER, quote_id=IDENTIFIER, idempotency_key=IDENTIFIER),
    "get_change": _tool("Read a committed change result.", change_id=IDENTIFIER),
}


def tool_schemas() -> list[dict[str, Any]]:
    return [{"type": "function", "function": {"name": name, **deepcopy(spec)}}
            for name, spec in TOOL_SPECS.items()]


def validate_arguments(tool_name: str, arguments: Any, *, specs=None) -> dict[str, Any]:
    if not isinstance(arguments, dict):
        raise ToolError("INVALID_ARGUMENT", "Arguments must be a JSON object.")
    schema = (TOOL_SPECS if specs is None else specs)[tool_name]["parameters"]
    properties = schema["properties"]
    missing = [key for key in schema["required"] if key not in arguments]
    unexpected = [str(key) for key in arguments if key not in properties]
    invalid = []
    for key, rule in properties.items():
        if key not in arguments:
            continue
        value = arguments[key]
        if rule["type"] == "integer":
            # bool subclasses int in Python; accepting True as quantity is a bug.
            valid = type(value) is int and rule["minimum"] <= value <= rule["maximum"]
        else:
            valid = (type(value) is str
                     and rule["minLength"] <= len(value) <= rule["maxLength"]
                     and re.fullmatch(rule["pattern"], value) is not None)
        if not valid:
            invalid.append(key)
    if missing or unexpected or invalid:
        raise ToolError("INVALID_ARGUMENT", "Arguments do not match the tool schema.",
                        details={"missing": missing, "unexpected": unexpected, "invalid": invalid})
    return deepcopy(arguments)
