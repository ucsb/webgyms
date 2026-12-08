"""
WebGyms Action Registry — all possible browser interactions.

Organized by input device, covering desktop, mobile, and accessibility.
Each action has an ID, name, device, required parameters, and description.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np


@dataclass(frozen=True)
class ActionDef:
    """Definition of a single browser action."""
    id: int
    name: str
    device: str                        # mouse, keyboard, touch, scroll, browser, screen
    params: tuple[str, ...]            # required parameter names
    description: str
    aliases: tuple[str, ...] = ()      # alternative names


# ─────────────────────────────────────────────────
# Action Registry
# ─────────────────────────────────────────────────

ACTIONS: dict[str, ActionDef] = {}
_next_id = 0


def _register(name: str, device: str, params: tuple[str, ...],
              description: str, aliases: tuple[str, ...] = ()) -> ActionDef:
    global _next_id
    action = ActionDef(id=_next_id, name=name, device=device,
                       params=params, description=description, aliases=aliases)
    ACTIONS[name] = action
    for alias in aliases:
        ACTIONS[alias] = action
    _next_id += 1
    return action


# ── Mouse ──
CLICK           = _register("click",           "mouse",    ("x", "y"),             "Single left click at pixel coordinates")
DOUBLE_CLICK    = _register("double_click",    "mouse",    ("x", "y"),             "Double left click at pixel coordinates")
RIGHT_CLICK     = _register("right_click",     "mouse",    ("x", "y"),             "Right click (context menu) at pixel coordinates")
MOUSE_DOWN      = _register("mouse_down",      "mouse",    ("x", "y"),             "Press and hold mouse button at coordinates")
MOUSE_UP        = _register("mouse_up",        "mouse",    ("x", "y"),             "Release mouse button at coordinates")
MOUSE_MOVE      = _register("mouse_move",      "mouse",    ("x", "y"),             "Move mouse cursor to coordinates (hover)")
DRAG            = _register("drag",            "mouse",    ("x", "y", "to_x", "to_y"), "Drag from (x,y) to (to_x,to_y)")

# ── Keyboard ──
TYPE            = _register("type",            "keyboard", ("text",),              "Type text into the focused element")
PRESS           = _register("press",           "keyboard", ("text",),              "Press a single key (Enter, Tab, Escape, Backspace, etc.)")
KEY_DOWN        = _register("key_down",        "keyboard", ("text",),              "Hold a key down")
KEY_UP          = _register("key_up",          "keyboard", ("text",),              "Release a held key")
HOTKEY          = _register("hotkey",          "keyboard", ("text",),              "Press a key combination (Ctrl+C, Cmd+A, etc.)")
CLEAR           = _register("clear",           "keyboard", (),                     "Clear the focused field (select all + delete)")
SELECT_ALL      = _register("select_all",      "keyboard", (),                     "Select all text in the focused field")
COPY            = _register("copy",            "keyboard", (),                     "Copy selected text to clipboard")
PASTE           = _register("paste",           "keyboard", (),                     "Paste from clipboard")
CUT             = _register("cut",             "keyboard", (),                     "Cut selected text to clipboard")
UNDO            = _register("undo",            "keyboard", (),                     "Undo last action")

# ── Scroll ──
SCROLL          = _register("scroll",          "scroll",   ("x", "y", "delta_y"),  "Scroll vertically at position (positive = down)")
SCROLL_H        = _register("scroll_horizontal", "scroll", ("x", "y", "delta_x"),  "Scroll horizontally at position (positive = right)")

# ── Touch (mobile / tablet) ──
TAP             = _register("tap",             "touch",    ("x", "y"),             "Single tap at coordinates")
DOUBLE_TAP      = _register("double_tap",      "touch",    ("x", "y"),             "Double tap at coordinates")
LONG_PRESS      = _register("long_press",      "touch",    ("x", "y"),             "Long press (tap and hold) at coordinates")
SWIPE_UP        = _register("swipe_up",        "touch",    ("x", "y"),             "Swipe up from coordinates")
SWIPE_DOWN      = _register("swipe_down",      "touch",    ("x", "y"),             "Swipe down from coordinates")
SWIPE_LEFT      = _register("swipe_left",      "touch",    ("x", "y"),             "Swipe left from coordinates")
SWIPE_RIGHT     = _register("swipe_right",     "touch",    ("x", "y"),             "Swipe right from coordinates")
PINCH_IN        = _register("pinch_in",        "touch",    ("x", "y"),             "Pinch to zoom in at coordinates")
PINCH_OUT       = _register("pinch_out",       "touch",    ("x", "y"),             "Pinch to zoom out at coordinates")
TOUCH_DRAG      = _register("touch_drag",      "touch",    ("x", "y", "to_x", "to_y"), "Touch drag from (x,y) to (to_x,to_y)")

# ── Browser navigation ──
GO_BACK         = _register("go_back",         "browser",  (),                     "Navigate back in browser history")
GO_FORWARD      = _register("go_forward",      "browser",  (),                     "Navigate forward in browser history")
REFRESH         = _register("refresh",         "browser",  (),                     "Reload the current page")
OPEN_URL        = _register("open_url",        "browser",  ("text",),              "Navigate to a URL", aliases=("goto", "navigate"))
NEW_TAB         = _register("new_tab",         "browser",  (),                     "Open a new empty tab")
CLOSE_TAB       = _register("close_tab",       "browser",  (),                     "Close the current tab")
SWITCH_TAB      = _register("switch_tab",      "browser",  ("text",),              "Switch to tab by index or title")
BOOKMARK        = _register("bookmark",        "browser",  (),                     "Bookmark the current page")
FIND_IN_PAGE    = _register("find_in_page",    "keyboard", ("text",),              "Open find bar and search for text (Ctrl+F)")

# ── History ──
CLEAR_HISTORY   = _register("clear_history",   "browser",  (),                     "Clear all browsing history")
DELETE_HISTORY   = _register("delete_history", "browser",  ("text",),              "Delete a URL from history")

# ── Storage (cookies, localStorage, sessionStorage) ──
SET_COOKIE      = _register("set_cookie",      "storage",  ("text",),              "Set a cookie (name=value format)")
DELETE_COOKIE   = _register("delete_cookie",   "storage",  ("text",),              "Delete a cookie by name")
CLEAR_COOKIES   = _register("clear_cookies",   "storage",  (),                     "Delete all cookies")
SET_LOCAL       = _register("set_local_storage","storage",  ("text",),              "Set localStorage item (key=value)")
SET_SESSION     = _register("set_session_storage","storage",("text",),              "Set sessionStorage item (key=value)")
CLEAR_STORAGE   = _register("clear_storage",   "storage",  (),                     "Clear localStorage and sessionStorage")

# ── Screen / viewport ──
WAIT            = _register("wait",            "screen",   (),                     "Wait for page to update")
SCREENSHOT      = _register("screenshot",      "screen",   (),                     "Capture the current viewport")
DONE            = _register("done",            "screen",   ("text",),              "Signal task completion with result")
NOOP            = _register("noop",            "screen",   (),                     "Do nothing this step")


# ─────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────

def by_id(action_id: int) -> Optional[ActionDef]:
    """Look up action by numeric ID."""
    for a in ACTIONS.values():
        if a.id == action_id:
            return a
    return None


def by_device(device: str) -> list[ActionDef]:
    """Get all actions for a device (mouse, keyboard, touch, etc.)."""
    seen = set()
    result = []
    for a in ACTIONS.values():
        if a.device == device and a.id not in seen:
            seen.add(a.id)
            result.append(a)
    return result


def all_actions() -> list[ActionDef]:
    """All unique actions, ordered by ID."""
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
    """Human-readable listing of all actions."""
    lines = []
    current_device = ""
    for a in all_actions():
        if a.device != current_device:
            current_device = a.device
            lines.append(f"\n  {current_device.upper()}")
        params = ", ".join(a.params) if a.params else ""
        lines.append(f"    {a.id:2d}  {a.name:<22s}  ({params:<30s})  {a.description}")
    return "\n".join(lines)


# ─────────────────────────────────────────────────
# ActionSpace — indexable, iterable, subscriptable
# ─────────────────────────────────────────────────

class ActionSpace:
    """
    Manages the action set. Indexable like a list.

        actions = ActionSpace()
        actions[0]                  # → ActionDef(click)
        actions["type"]             # → ActionDef(type)
        actions.mouse               # → [click, double_click, ...]
        len(actions)                # → total count
        actions.names               # → ["click", "type", ...]

    Use a subset for simpler environments:
        actions = ActionSpace(devices=["mouse", "keyboard"])
        actions = ActionSpace(names=["click", "type", "press", "done"])
    """

    def __init__(self, names: list[str] | None = None, devices: list[str] | None = None):
        pool = all_actions()
        if names:
            pool = [a for a in pool if a.name in names]
        if devices:
            pool = [a for a in pool if a.device in devices]
        # Re-index from 0
        self._actions = []
        self._by_name: dict[str, ActionDef] = {}
        self._by_id: dict[int, ActionDef] = {}
        for i, a in enumerate(pool):
            reindexed = ActionDef(id=i, name=a.name, device=a.device,
                                  params=a.params, description=a.description, aliases=a.aliases)
            self._actions.append(reindexed)
            self._by_name[a.name] = reindexed
            self._by_id[i] = reindexed
            for alias in a.aliases:
                self._by_name[alias] = reindexed

    def __getitem__(self, key) -> ActionDef:
        if isinstance(key, (int, np.integer)):
            return self._actions[int(key)]
        if isinstance(key, str):
            return self._by_name[key]
        raise KeyError(f"Unknown action: {key}")

    def __contains__(self, key) -> bool:
        if isinstance(key, (int, np.integer)):
            return 0 <= int(key) < len(self._actions)
        if isinstance(key, str):
            return key in self._by_name
        return False

    def __len__(self) -> int:
        return len(self._actions)

    def __iter__(self):
        return iter(self._actions)

    def __repr__(self) -> str:
        return f"ActionSpace({[a.name for a in self._actions]})"

    @property
    def names(self) -> list[str]:
        return [a.name for a in self._actions]

    @property
    def n(self) -> int:
        return len(self._actions)

    # Device filters
    @property
    def mouse(self) -> list[ActionDef]:
        return [a for a in self._actions if a.device == "mouse"]

    @property
    def keyboard(self) -> list[ActionDef]:
        return [a for a in self._actions if a.device == "keyboard"]

    @property
    def touch(self) -> list[ActionDef]:
        return [a for a in self._actions if a.device == "touch"]

    @property
    def scroll(self) -> list[ActionDef]:
        return [a for a in self._actions if a.device == "scroll"]

    @property
    def browser(self) -> list[ActionDef]:
        return [a for a in self._actions if a.device == "browser"]

    @property
    def screen(self) -> list[ActionDef]:
        return [a for a in self._actions if a.device == "screen"]


# Default: all actions
ALL = ActionSpace()

# Common subsets
DESKTOP = ActionSpace(devices=["mouse", "keyboard", "scroll", "browser", "storage", "screen"])
MOBILE = ActionSpace(devices=["touch", "keyboard", "scroll", "browser", "storage", "screen"])
BASIC = ActionSpace(names=["click", "type", "press", "scroll", "open_url", "done"])
