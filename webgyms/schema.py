"""
Action output schema for LLM policies.

The model MUST output a JSON object matching this schema.
No freeform text. No parsing hacks. Enforced with constrained decoding.

Schema:
{
    "thought": "brief reasoning about what to do",
    "action": "click",
    "params": {"x": 640, "y": 400}
}

Each action type has a fixed params schema:

    click       → {"x": int, "y": int}
    type        → {"text": str}
    press       → {"key": str}
    scroll      → {"x": int, "y": int, "delta": int}
    open_url    → {"url": str}
    done        → {"result": str}
    ...etc from the action registry
"""

from __future__ import annotations

from webgyms.actions import ActionSpace, ActionDef

# Action params schema — what each action requires
PARAMS_SCHEMA = {
    # Mouse
    "click":        {"x": "int", "y": "int"},
    "double_click": {"x": "int", "y": "int"},
    "right_click":  {"x": "int", "y": "int"},
    "mouse_down":   {"x": "int", "y": "int"},
    "mouse_up":     {"x": "int", "y": "int"},
    "mouse_move":   {"x": "int", "y": "int"},
    "drag":         {"x": "int", "y": "int", "to_x": "int", "to_y": "int"},

    # Keyboard
    "type":         {"text": "str"},
    "press":        {"key": "str"},
    "key_down":     {"key": "str"},
    "key_up":       {"key": "str"},
    "hotkey":       {"keys": "str"},
    "clear":        {},
    "select_all":   {},
    "copy":         {},
    "paste":        {},
    "cut":          {},
    "undo":         {},

    # Scroll
    "scroll":              {"x": "int", "y": "int", "delta": "int"},
    "scroll_horizontal":   {"x": "int", "y": "int", "delta": "int"},

    # Touch
    "tap":          {"x": "int", "y": "int"},
    "double_tap":   {"x": "int", "y": "int"},
    "long_press":   {"x": "int", "y": "int"},
    "swipe_up":     {"x": "int", "y": "int"},
    "swipe_down":   {"x": "int", "y": "int"},
    "swipe_left":   {"x": "int", "y": "int"},
    "swipe_right":  {"x": "int", "y": "int"},
    "pinch_in":     {"x": "int", "y": "int"},
    "pinch_out":    {"x": "int", "y": "int"},
    "touch_drag":   {"x": "int", "y": "int", "to_x": "int", "to_y": "int"},

    # Browser
    "go_back":      {},
    "go_forward":   {},
    "refresh":      {},
    "open_url":     {"url": "str"},
    "new_tab":      {},
    "close_tab":    {},
    "switch_tab":   {"tab": "str"},
    "bookmark":     {},
    "find_in_page": {"text": "str"},

    # Storage
    "set_cookie":           {"value": "str"},
    "delete_cookie":        {"name": "str"},
    "clear_cookies":        {},
    "set_local_storage":    {"value": "str"},
    "set_session_storage":  {"value": "str"},
    "clear_storage":        {},

    # Screen
    "wait":         {},
    "screenshot":   {},
    "done":         {"result": "str"},
    "noop":         {},
}


SYSTEM_PROMPT = "You are a browser agent. You follow the user's instruction by outputting a JSON action."

ACTION_FORMAT = '{"thought":"<reasoning>","action":"<name>","params":{<params>}}'


def action_schema_prompt(actions: ActionSpace) -> str:
    """
    Generate the compact action schema for the LLM prompt.
    Kept short to save tokens during training.
    """
    action_lines = []
    for action in actions:
        params = PARAMS_SCHEMA.get(action.name, {})
        if params:
            param_str = ",".join(f'"{k}":{v}' for k, v in params.items())
            action_lines.append(f'{action.name}{{{param_str}}}')
        else:
            action_lines.append(f'{action.name}{{}}')

    return (
        f"Output: {ACTION_FORMAT}\n"
        f"Actions: {' | '.join(action_lines)}\n"
        f"x,y=pixel coordinates. key=Enter|Tab|Escape|Backspace|ArrowDown|ArrowUp."
    )


def parse_action(output: str, actions: ActionSpace, viewport: tuple[int, int]) -> dict:
    """
    Parse model output into an env action dict.

    The model outputs: {"thought": "...", "action": "click", "params": {"x": 640, "y": 400}}
    We convert to:     {"type": 0, "x": 640, "y": 400, "text": ""}

    No fallback to random. If the model outputs invalid JSON, we
    return a noop so the model gets zero reward for bad formatting.
    """
    import json
    import re

    W, H = viewport

    # Strip markdown fences if present
    text = output.strip()
    if text.startswith("```"):
        text = re.sub(r"^```\w*\n?", "", text)
        text = re.sub(r"\n?```$", "", text)

    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        # Try to find JSON in the output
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

    # Look up action ID
    if action_name not in actions:
        return _noop(actions)

    action_id = actions[action_name].id
    x = int(params.get("x", 0)) % W
    y = int(params.get("y", 0)) % H

    # Build the text field from params
    text = ""
    if "text" in params:
        text = str(params["text"])
    elif "key" in params:
        text = str(params["key"])
    elif "keys" in params:
        text = str(params["keys"])
    elif "url" in params:
        text = str(params["url"])
    elif "result" in params:
        text = str(params["result"])
    elif "tab" in params:
        text = str(params["tab"])
    elif "delta" in params:
        text = str(params["delta"])

    return {"type": action_id, "x": x, "y": y, "text": text}


def _noop(actions: ActionSpace) -> dict:
    """Return a noop action — zero reward for bad formatting."""
    if "noop" in actions:
        return {"type": actions["noop"].id, "x": 0, "y": 0, "text": ""}
    if "done" in actions:
        return {"type": actions["done"].id, "x": 0, "y": 0, "text": "bad format"}
    return {"type": 0, "x": 0, "y": 0, "text": ""}
