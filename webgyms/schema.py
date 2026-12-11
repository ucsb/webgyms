"""
Action output schema for LLM policies.

The model outputs a JSON object:
    {"thought": "...", "action": "page.click", "params": {"x": 640, "y": 400}}

Parameter definitions are derived from ActionDef.params — single source of truth.
"""

from __future__ import annotations

import json
import re
from webgyms.actions import ActionSpace

SYSTEM_PROMPT = "You are a browser agent. You follow the user's instruction by outputting a JSON action."

ACTION_FORMAT = '{"thought":"<reasoning>","action":"<name>","params":{<params>}}'


def action_schema_prompt(actions: ActionSpace) -> str:
    """Generate a prompt describing the available actions and their parameters."""
    lines = []
    for action in actions:
        if action.params:
            p = ",".join(f'"{pd.name}":{pd.type}' for pd in action.params)
            lines.append(f'{action.name}{{{p}}}')
        else:
            lines.append(f'{action.name}{{}}')
    return (
        f"Output: {ACTION_FORMAT}\n"
        f"Actions: {' | '.join(lines)}\n"
        f"x,y=pixel coordinates. key=Enter|Tab|Escape|Backspace|ArrowDown|ArrowUp."
    )


def parse_action(output: str, actions: ActionSpace, viewport: tuple[int, int]) -> dict:
    """Parse model JSON output into env action dict.

    Returns:
        {"type": int, "x": int, "y": int, "text": str, ...}
        Extra keys like "to_x", "to_y" are included for drag actions.
    """
    W, H = viewport
    text = output.strip()
    if text.startswith("```"):
        text = re.sub(r"^```\w*\n?", "", text)
        text = re.sub(r"\n?```$", "", text)

    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r'\{[^{}]*"action"[^{}]*\}', text)
        if match:
            try:
                parsed = json.loads(match.group())
            except json.JSONDecodeError:
                return _noop(actions)
        else:
            return _noop(actions)

    if not isinstance(parsed, dict):
        return _noop(actions)

    action_name = parsed.get("action", "noop")
    params = parsed.get("params", {})

    if action_name not in actions:
        return _noop(actions)

    action_def = actions[action_name]
    action_id = action_def.id
    x = int(params.get("x", 0)) % W
    y = int(params.get("y", 0)) % H

    # Extract text value from the first matching str-typed param
    text_val = ""
    for pd in action_def.params:
        if pd.type == "str" and pd.name in params:
            text_val = str(params[pd.name])
            break

    result = {"type": action_id, "x": x, "y": y, "text": text_val}

    for pd in action_def.params:
        if pd.type == "str" and pd.name != "text" and pd.name in params:
            result[pd.name] = str(params[pd.name])

    # Extract extra int params beyond x/y (e.g. to_x, to_y for drag)
    for pd in action_def.params:
        if pd.type == "int" and pd.name not in ("x", "y") and pd.name in params:
            result[pd.name] = int(params[pd.name])

    return result


def _noop(actions: ActionSpace) -> dict:
    if "noop" in actions:
        return {"type": actions["noop"].id, "x": 0, "y": 0, "text": ""}
    if "done" in actions:
        return {"type": actions["done"].id, "x": 0, "y": 0, "text": "bad format"}
    return {"type": 0, "x": 0, "y": 0, "text": ""}
