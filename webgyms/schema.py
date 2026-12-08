"""
Action output schema for LLM policies.

The model outputs a JSON object:
    {"thought": "...", "action": "page.click", "params": {"x": 640, "y": 400}}
"""

from __future__ import annotations

import json
import re
from webgyms.actions import ActionSpace

SYSTEM_PROMPT = "You are a browser agent. You follow the user's instruction by outputting a JSON action."

ACTION_FORMAT = '{"thought":"<reasoning>","action":"<name>","params":{<params>}}'

# Params schema per action
PARAMS_SCHEMA = {
    "page.click": {"x": "int", "y": "int"},
    "page.double_click": {"x": "int", "y": "int"},
    "page.right_click": {"x": "int", "y": "int"},
    "page.hover": {"x": "int", "y": "int"},
    "page.drag": {"x": "int", "y": "int", "to_x": "int", "to_y": "int"},
    "page.type": {"text": "str"},
    "page.press": {"key": "str"},
    "page.hotkey": {"keys": "str"},
    "page.select_all": {}, "page.copy": {}, "page.paste": {},
    "page.cut": {}, "page.undo": {}, "page.clear": {},
    "page.scroll": {"x": "int", "y": "int", "delta": "int"},
    "page.scroll_h": {"x": "int", "y": "int", "delta": "int"},
    "page.find": {"text": "str"},
    "page.tap": {"x": "int", "y": "int"},
    "page.double_tap": {"x": "int", "y": "int"},
    "page.long_press": {"x": "int", "y": "int"},
    "page.swipe_up": {"x": "int", "y": "int"},
    "page.swipe_down": {"x": "int", "y": "int"},
    "page.swipe_left": {"x": "int", "y": "int"},
    "page.swipe_right": {"x": "int", "y": "int"},
    "page.pinch_in": {"x": "int", "y": "int"},
    "page.pinch_out": {"x": "int", "y": "int"},
    "browser.back": {}, "browser.forward": {}, "browser.refresh": {},
    "browser.goto": {"url": "str"},
    "browser.new_tab": {}, "browser.close_tab": {},
    "browser.switch_tab": {"tab": "str"},
    "browser.clear_history": {}, "browser.delete_history": {"url": "str"},
    "browser.set_cookie": {"value": "str"},
    "browser.delete_cookie": {"name": "str"}, "browser.clear_cookies": {},
    "browser.set_local_storage": {"value": "str"},
    "browser.set_session_storage": {"value": "str"},
    "browser.clear_storage": {},
    "browser.bookmark": {},
    "wait": {}, "done": {"result": "str"}, "noop": {},
}


def action_schema_prompt(actions: ActionSpace) -> str:
    lines = []
    for action in actions:
        params = PARAMS_SCHEMA.get(action.name, {})
        if params:
            p = ",".join(f'"{k}":{v}' for k, v in params.items())
            lines.append(f'{action.name}{{{p}}}')
        else:
            lines.append(f'{action.name}{{}}')
    return (
        f"Output: {ACTION_FORMAT}\n"
        f"Actions: {' | '.join(lines)}\n"
        f"x,y=pixel coordinates. key=Enter|Tab|Escape|Backspace|ArrowDown|ArrowUp."
    )


def parse_action(output: str, actions: ActionSpace, viewport: tuple[int, int]) -> dict:
    """Parse model JSON output into env action dict."""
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

    action_id = actions[action_name].id
    x = int(params.get("x", 0)) % W
    y = int(params.get("y", 0)) % H

    text_val = ""
    for key in ("text", "key", "keys", "url", "result", "tab", "name", "value", "delta"):
        if key in params:
            text_val = str(params[key])
            break

    return {"type": action_id, "x": x, "y": y, "text": text_val}


def _noop(actions: ActionSpace) -> dict:
    if "noop" in actions:
        return {"type": actions["noop"].id, "x": 0, "y": 0, "text": ""}
    if "done" in actions:
        return {"type": actions["done"].id, "x": 0, "y": 0, "text": "bad format"}
    return {"type": 0, "x": 0, "y": 0, "text": ""}
