# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

from __future__ import annotations

_SCHEMA_TYPES = ("array", "boolean", "integer", "null", "number", "object", "string")
_SCHEMA_MAPS = ("properties", "patternProperties", "$defs", "definitions", "dependentSchemas")
_SCHEMA_ARRAYS = ("allOf", "anyOf", "oneOf", "prefixItems")
_SCHEMA_FIELDS = ("items", "additionalProperties", "contains", "propertyNames", "not", "if", "then", "else")


def _check_schema(schema, path: str) -> None:
    if isinstance(schema, bool):
        return
    if not isinstance(schema, dict):
        raise ValueError(f"{path} must be a JSON Schema object or boolean")

    if "type" in schema:
        value = schema["type"]
        types = value if isinstance(value, list) else [value]
        if not types or any(t not in _SCHEMA_TYPES for t in types) or len(set(types)) != len(types):
            raise ValueError(f"{path}.type must name a JSON Schema type or an array of distinct types")
    if "enum" in schema and (not isinstance(schema["enum"], list) or not schema["enum"]):
        raise ValueError(f"{path}.enum must be a nonempty array")
    if "required" in schema:
        required = schema["required"]
        if not isinstance(required, list) or any(not isinstance(key, str) for key in required):
            raise ValueError(f"{path}.required must be an array of property names")
        if len(set(required)) != len(required):
            raise ValueError(f"{path}.required must contain distinct property names")

    for key in _SCHEMA_MAPS:
        if key not in schema:
            continue
        children = schema[key]
        if not isinstance(children, dict):
            raise ValueError(f"{path}.{key} must be an object of schemas")
        for name, child in children.items():
            _check_schema(child, f"{path}.{key}.{name}")
    for key in _SCHEMA_ARRAYS:
        if key not in schema:
            continue
        children = schema[key]
        if not isinstance(children, list) or not children:
            raise ValueError(f"{path}.{key} must be a nonempty array of schemas")
        for index, child in enumerate(children):
            _check_schema(child, f"{path}.{key}[{index}]")
    for key in _SCHEMA_FIELDS:
        if key in schema:
            _check_schema(schema[key], f"{path}.{key}")


def validate_tools(tools) -> None:
    if tools is None:
        return
    if not isinstance(tools, list):
        raise ValueError("tools must be an array of tool definitions")
    for i, tool in enumerate(tools):
        path = f"tools[{i}]"
        if not isinstance(tool, dict) or tool.get("type", "function") != "function":
            raise ValueError(f"{path} must be a function tool definition")
        spec = tool.get("function", tool)
        if not isinstance(spec, dict) or not isinstance(spec.get("name"), str) or not spec["name"].strip():
            raise ValueError(f"{path} must have a nonempty function name")
        if spec.get("description") is not None and not isinstance(spec["description"], str):
            raise ValueError(f"{path}.description must be a string")
        if spec.get("strict") is not None and not isinstance(spec["strict"], bool):
            raise ValueError(f"{path}.strict must be a boolean")
        if spec.get("parameters") is not None:
            if not isinstance(spec["parameters"], dict):
                raise ValueError(f"{path}.parameters must be a JSON Schema object")
            _check_schema(spec["parameters"], f"{path}.parameters")
