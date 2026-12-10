"""
Action registry — defines all available actions and their parameters.

    from webgyms.actions.registry import ACTIONS, all_actions, by_id, describe
"""

from __future__ import annotations

from typing import Optional

from webgyms.actions.defs import ParamDef, ActionDef


# Shorthand for registration
def _P(name: str, type: str) -> ParamDef:
    return ParamDef(name=name, type=type)


# ─────────────────────────────────────────────────
# Registry
# ─────────────────────────────────────────────────

ACTIONS: dict[str, ActionDef] = {}
_next_id = 0


def _reg(name: str, category: str, params: tuple[ParamDef, ...], desc: str) -> ActionDef:
    global _next_id
    action = ActionDef(id=_next_id, name=name, category=category, params=params, description=desc)
    ACTIONS[name] = action
    _next_id += 1
    return action


# ── page.* — interact with the webpage ──

_XY = (_P("x", "int"), _P("y", "int"))

_reg("page.click",          "page", _XY,                                            "Click at pixel coordinates")
_reg("page.double_click",   "page", _XY,                                            "Double-click at pixel coordinates")
_reg("page.right_click",    "page", _XY,                                            "Right-click at pixel coordinates")
_reg("page.hover",          "page", _XY,                                            "Move cursor to coordinates")
_reg("page.drag",           "page", (*_XY, _P("to_x", "int"), _P("to_y", "int")),  "Drag from (x,y) to (to_x,to_y)")
_reg("page.type",           "page", (_P("text", "str"),),                            "Type text into the focused element")
_reg("page.press",          "page", (_P("key", "str"),),                             "Press a key (Enter, Tab, Escape, Backspace, etc.)")
_reg("page.hotkey",         "page", (_P("keys", "str"),),                            "Press a key combination (Ctrl+C, Cmd+A, etc.)")
_reg("page.select_all",     "page", (),                                              "Select all text in the focused field")
_reg("page.copy",           "page", (),                                              "Copy selection to clipboard")
_reg("page.paste",          "page", (),                                              "Paste from clipboard")
_reg("page.cut",            "page", (),                                              "Cut selection to clipboard")
_reg("page.undo",           "page", (),                                              "Undo last action")
_reg("page.clear",          "page", (),                                              "Clear the focused field")
_reg("page.scroll",         "page", (*_XY, _P("delta", "int")),                     "Scroll vertically (positive = down)")
_reg("page.scroll_h",       "page", (*_XY, _P("delta", "int")),                     "Scroll horizontally (positive = right)")
_reg("page.find",           "page", (_P("text", "str"),),                            "Find text on page (Ctrl+F)")

# page.* touch variants
_reg("page.tap",            "page", _XY,                                            "Tap at coordinates (touch)")
_reg("page.double_tap",     "page", _XY,                                            "Double-tap (touch)")
_reg("page.long_press",     "page", _XY,                                            "Long press (touch)")
_reg("page.swipe_up",       "page", _XY,                                            "Swipe up (touch)")
_reg("page.swipe_down",     "page", _XY,                                            "Swipe down (touch)")
_reg("page.swipe_left",     "page", _XY,                                            "Swipe left (touch)")
_reg("page.swipe_right",    "page", _XY,                                            "Swipe right (touch)")
_reg("page.pinch_in",       "page", _XY,                                            "Pinch to zoom in (touch)")
_reg("page.pinch_out",      "page", _XY,                                            "Pinch to zoom out (touch)")

# ── browser.* — interact with the browser chrome ──

# Navigation
_reg("browser.back",        "browser", (),                                           "Go back in history")
_reg("browser.forward",     "browser", (),                                           "Go forward in history")
_reg("browser.refresh",     "browser", (),                                           "Reload the current page")
_reg("browser.goto",        "browser", (_P("url", "str"),),                          "Navigate to a URL")

# Tabs
_reg("browser.new_tab",     "browser", (),                                           "Open a new tab")
_reg("browser.close_tab",   "browser", (),                                           "Close the current tab")
_reg("browser.switch_tab",  "browser", (_P("tab", "str"),),                          "Switch tab by index")

# History
_reg("browser.clear_history",  "browser", (),                                        "Clear browsing history")
_reg("browser.delete_history", "browser", (_P("url", "str"),),                       "Delete a URL from history")

# Cookies
_reg("browser.set_cookie",     "browser", (_P("value", "str"),),                     "Set a cookie (name=value)")
_reg("browser.delete_cookie",  "browser", (_P("name", "str"),),                      "Delete a cookie by name")
_reg("browser.clear_cookies",  "browser", (),                                        "Clear all cookies")

# Storage
_reg("browser.set_local_storage",    "browser", (_P("value", "str"),),               "Set localStorage item (key=value)")
_reg("browser.set_session_storage",  "browser", (_P("value", "str"),),               "Set sessionStorage item (key=value)")
_reg("browser.clear_storage",        "browser", (),                                  "Clear localStorage and sessionStorage")

# Bookmarks
_reg("browser.bookmark",    "browser", (),                                           "Bookmark the current page")

# ── Control ──
_reg("wait",                "control", (_P("duration", "int"),),                     "Wait for given milliseconds (default 500)")
_reg("done",                "control", (_P("result", "str"),),                       "Signal task completion with result")
_reg("noop",                "control", (),                                           "Do nothing this step")


# ─────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────

def by_id(action_id: int) -> Optional[ActionDef]:
    for a in ACTIONS.values():
        if a.id == action_id:
            return a
    return None


def all_actions() -> list[ActionDef]:
    seen = set()
    result = []
    for a in ACTIONS.values():
        if a.id not in seen:
            seen.add(a.id)
            result.append(a)
    result.sort(key=lambda a: a.id)
    return result


NUM_ACTIONS = len(all_actions())


def describe() -> str:
    lines = []
    current = ""
    for a in all_actions():
        cat = a.category
        if cat != current:
            current = cat
            lines.append(f"\n  {cat.upper()}")
        params = ", ".join(p.name for p in a.params) if a.params else ""
        lines.append(f"    {a.id:2d}  {a.name:<30s}  ({params:<30s})  {a.description}")
    return "\n".join(lines)


def get_action_info() -> list[dict]:
    """Return structured info about all available actions.

    Each entry contains:
        id, name, category, description, params (list of {name, type}),
        and a usage example.

    Useful for agents to discover what actions are available and how to use them.
    """
    result = []
    for a in all_actions():
        params_list = [{"name": p.name, "type": p.type} for p in a.params]

        # Build usage example
        example_params = {}
        for p in a.params:
            if p.name == "x":
                example_params["x"] = 640
            elif p.name == "y":
                example_params["y"] = 400
            elif p.name == "to_x":
                example_params["to_x"] = 800
            elif p.name == "to_y":
                example_params["to_y"] = 600
            elif p.name == "delta":
                example_params["delta"] = 300
            elif p.name == "duration":
                example_params["duration"] = 1000
            elif p.name == "text":
                example_params["text"] = "hello world"
            elif p.name == "key":
                example_params["key"] = "Enter"
            elif p.name == "keys":
                example_params["keys"] = "ControlOrMeta+c"
            elif p.name == "url":
                example_params["url"] = "https://example.com"
            elif p.name == "tab":
                example_params["tab"] = "0"
            elif p.name == "value":
                example_params["value"] = "name=value"
            elif p.name == "name":
                example_params["name"] = "cookie_name"
            elif p.name == "result":
                example_params["result"] = "task complete"
            else:
                example_params[p.name] = ""

        result.append({
            "id": a.id,
            "name": a.name,
            "category": a.category,
            "description": a.description,
            "params": params_list,
            "usage": {"action": a.name, "params": example_params},
        })
    return result
