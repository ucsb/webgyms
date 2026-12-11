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

# Chrome extension operations. Keep previous action IDs stable.
CHROME_NATIVE = {"browser.bookmark"}
for _name, _params, _description in (
    ("activate_tab", "tab_id", "Activate a tab by its Chrome ID"),
    ("duplicate_tab", "", "Duplicate the current tab and select the copy"),
    ("pin_tab", "", "Pin the current tab"),
    ("unpin_tab", "", "Unpin the current tab"),
    ("mute_tab", "", "Mute the current tab"),
    ("unmute_tab", "", "Unmute the current tab"),
    ("move_tab", "index", "Move the current tab to a zero-based position"),
    ("move_tab_to_window", "window", "Move the current tab into the specified window"),
    ("set_zoom", "percent", "Set the tab zoom percentage"),
    ("group_tab", "title", "Create a named tab group containing the current tab"),
    ("add_tab_to_group", "group", "Add the current tab to an existing group"),
    ("ungroup_tab", "", "Remove the active tab from its group"),
    ("rename_group", "group title", "Rename a tab group"),
    ("collapse_group", "group", "Collapse a tab group"),
    ("expand_group", "group", "Expand a tab group"),
    ("new_window", "", "Open a new Chrome window"),
    ("switch_window", "window", "Select a window by ID"),
    ("close_window", "", "Close the active window and select another window"),
    ("set_window_state", "state", "Set window state to normal, maximized, minimized or fullscreen"),
    ("resize_window", "width height", "Resize the outer Chrome window in pixels"),
    ("search_bookmarks", "query", "Find bookmarks and folders by text"),
    ("new_bookmark_folder", "title", "Create a bookmark folder"),
    ("rename_bookmark", "bookmark title", "Rename a bookmark or folder"),
    ("move_bookmark", "bookmark folder", "Move a bookmark into a folder"),
    ("remove_bookmark", "bookmark", "Remove a bookmark or empty folder"),
    ("open_bookmark", "bookmark", "Open a bookmarked page in this tab"),
    ("search_history", "query", "Search the training profile browsing history"),
    ("download", "url", "Download a web resource into the episode download directory"),
    ("list_downloads", "", "List recent downloads and their IDs and states"),
    ("pause_download", "download", "Pause a download"),
    ("resume_download", "download", "Resume a paused download"),
    ("cancel_download", "download", "Cancel a download"),
    ("forget_download", "download", "Remove a download history entry"),
):
    _full_name = "browser." + _name
    _fields = tuple(_P(p, "int" if p in {"index", "percent", "width", "height", "tab_id", "window", "group", "download"} else "str") for p in _params.split())
    _reg(_full_name, "browser", _fields, _description)
    CHROME_NATIVE.add(_full_name)

_reg("page.redo", "page", (), "Redo the last edit")
_reg("page.upload", "page", (_P("file", "str"),), "Choose a file from the configured training upload directory")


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


def get_action_info(actions=None) -> list[dict]:
    """Return structured info about all available actions.

    Each entry contains:
        id, name, category, description, params (list of {name, type}),
        and a usage example.

    Useful for agents to discover what actions are available and how to use them.
    """
    result = []
    for a in (all_actions() if actions is None else actions):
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
            elif p.name in {"tab_id", "window", "group", "download", "index"}:
                example_params[p.name] = 1
            elif p.name in {"bookmark", "folder"}:
                example_params[p.name] = "1"
            elif p.name == "state":
                example_params[p.name] = "normal"
            elif p.name == "file":
                example_params[p.name] = "invoice.txt"
            elif p.name == "title":
                example_params[p.name] = "Research"
            elif p.name == "query":
                example_params[p.name] = "invoice"
            elif p.name == "percent":
                example_params[p.name] = 125
            elif p.name in {"width", "height"}:
                example_params[p.name] = 800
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
