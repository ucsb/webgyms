"""
WebGyms Action Registry.

Two categories — same as how a human interacts with a browser:

    page.*      Actions on the webpage (click, type, scroll, etc.)
    browser.*   Actions on the browser chrome (tabs, history, cookies, etc.)

"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np


@dataclass(frozen=True)
class ActionDef:
    """Definition of a single browser action."""
    id: int
    name: str
    category: str       # "page" or "browser"
    params: tuple[str, ...]
    description: str


# ─────────────────────────────────────────────────
# Registry
# ─────────────────────────────────────────────────

ACTIONS: dict[str, ActionDef] = {}
_next_id = 0


def _reg(name: str, category: str, params: tuple[str, ...], desc: str) -> ActionDef:
    global _next_id
    action = ActionDef(id=_next_id, name=name, category=category, params=params, description=desc)
    ACTIONS[name] = action
    _next_id += 1
    return action


# ── page.* — interact with the webpage ──

_reg("page.click",          "page", ("x", "y"),                     "Click at pixel coordinates")
_reg("page.double_click",   "page", ("x", "y"),                     "Double-click at pixel coordinates")
_reg("page.right_click",    "page", ("x", "y"),                     "Right-click at pixel coordinates")
_reg("page.hover",          "page", ("x", "y"),                     "Move cursor to coordinates")
_reg("page.drag",           "page", ("x", "y", "to_x", "to_y"),    "Drag from (x,y) to (to_x,to_y)")
_reg("page.type",           "page", ("text",),                      "Type text into the focused element")
_reg("page.press",          "page", ("text",),                      "Press a key (Enter, Tab, Escape, Backspace, etc.)")
_reg("page.hotkey",         "page", ("text",),                      "Press a key combination (Ctrl+C, Cmd+A, etc.)")
_reg("page.select_all",     "page", (),                             "Select all text in the focused field")
_reg("page.copy",           "page", (),                             "Copy selection to clipboard")
_reg("page.paste",          "page", (),                             "Paste from clipboard")
_reg("page.cut",            "page", (),                             "Cut selection to clipboard")
_reg("page.undo",           "page", (),                             "Undo last action")
_reg("page.clear",          "page", (),                             "Clear the focused field")
_reg("page.scroll",         "page", ("x", "y", "delta_y"),          "Scroll vertically (positive = down)")
_reg("page.scroll_h",       "page", ("x", "y", "delta_x"),          "Scroll horizontally (positive = right)")
_reg("page.find",           "page", ("text",),                      "Find text on page (Ctrl+F)")

# page.* touch variants
_reg("page.tap",            "page", ("x", "y"),                     "Tap at coordinates (touch)")
_reg("page.double_tap",     "page", ("x", "y"),                     "Double-tap (touch)")
_reg("page.long_press",     "page", ("x", "y"),                     "Long press (touch)")
_reg("page.swipe_up",       "page", ("x", "y"),                     "Swipe up (touch)")
_reg("page.swipe_down",     "page", ("x", "y"),                     "Swipe down (touch)")
_reg("page.swipe_left",     "page", ("x", "y"),                     "Swipe left (touch)")
_reg("page.swipe_right",    "page", ("x", "y"),                     "Swipe right (touch)")
_reg("page.pinch_in",       "page", ("x", "y"),                     "Pinch to zoom in (touch)")
_reg("page.pinch_out",      "page", ("x", "y"),                     "Pinch to zoom out (touch)")

# ── browser.* — interact with the browser chrome ──

# Navigation
_reg("browser.back",        "browser", (),                          "Go back in history")
_reg("browser.forward",     "browser", (),                          "Go forward in history")
_reg("browser.refresh",     "browser", (),                          "Reload the current page")
_reg("browser.goto",        "browser", ("text",),                   "Navigate to a URL")

# Tabs
_reg("browser.new_tab",     "browser", (),                          "Open a new tab")
_reg("browser.close_tab",   "browser", (),                          "Close the current tab")
_reg("browser.switch_tab",  "browser", ("text",),                   "Switch tab by index or title")

# History
_reg("browser.clear_history",  "browser", (),                       "Clear browsing history")
_reg("browser.delete_history", "browser", ("text",),                 "Delete a URL from history")

# Cookies
_reg("browser.set_cookie",     "browser", ("text",),                 "Set a cookie (name=value)")
_reg("browser.delete_cookie",  "browser", ("text",),                 "Delete a cookie by name")
_reg("browser.clear_cookies",  "browser", (),                        "Clear all cookies")

# Storage
_reg("browser.set_local_storage",    "browser", ("text",),           "Set localStorage item (key=value)")
_reg("browser.set_session_storage",  "browser", ("text",),           "Set sessionStorage item (key=value)")
_reg("browser.clear_storage",        "browser", (),                  "Clear localStorage and sessionStorage")

# Bookmarks
_reg("browser.bookmark",    "browser", (),                           "Bookmark the current page")

# ── Control ──
_reg("wait",                "control", (),                           "Wait for page to update")
_reg("done",                "control", ("text",),                    "Signal task completion with result")
_reg("noop",                "control", (),                           "Do nothing this step")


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
        params = ", ".join(a.params) if a.params else ""
        lines.append(f"    {a.id:2d}  {a.name:<30s}  ({params:<30s})  {a.description}")
    return "\n".join(lines)


# ─────────────────────────────────────────────────
# ActionSpace — indexable, iterable
# ─────────────────────────────────────────────────

class ActionSpace:
    """
    Manages the action set.

        actions = ActionSpace()
        actions[0]                       # → ActionDef(page.click)
        actions["page.type"]             # → ActionDef(page.type)
        actions.page                     # → [page.click, page.type, ...]
        actions.browser                  # → [browser.back, browser.goto, ...]
        len(actions)                     # → total count
    """

    def __init__(self, names: list[str] | None = None, categories: list[str] | None = None):
        pool = all_actions()
        if names:
            pool = [a for a in pool if a.name in names]
        if categories:
            pool = [a for a in pool if a.category in categories]
        self._actions = []
        self._by_name: dict[str, ActionDef] = {}
        for i, a in enumerate(pool):
            reindexed = ActionDef(id=i, name=a.name, category=a.category,
                                  params=a.params, description=a.description)
            self._actions.append(reindexed)
            self._by_name[a.name] = reindexed

    def __getitem__(self, key) -> ActionDef:
        if isinstance(key, (int, np.integer)):
            return self._actions[int(key)]
        if isinstance(key, str):
            return self._by_name[key]
        raise KeyError(f"Unknown action: {key}")

    def __len__(self) -> int:
        return len(self._actions)

    def __iter__(self):
        return iter(self._actions)

    def __contains__(self, key) -> bool:
        if isinstance(key, (int, np.integer)):
            return 0 <= int(key) < len(self._actions)
        if isinstance(key, str):
            return key in self._by_name
        return False

    def __repr__(self) -> str:
        return f"ActionSpace({len(self._actions)} actions)"

    @property
    def names(self) -> list[str]:
        return [a.name for a in self._actions]

    @property
    def n(self) -> int:
        return len(self._actions)

    @property
    def page(self) -> list[ActionDef]:
        return [a for a in self._actions if a.category == "page"]

    @property
    def browser(self) -> list[ActionDef]:
        return [a for a in self._actions if a.category == "browser"]


# ── Presets ──
ALL = ActionSpace()
DESKTOP = ActionSpace(categories=["page", "browser", "control"])
MOBILE = ActionSpace(categories=["page", "browser", "control"])
BASIC = ActionSpace(names=["page.click", "page.type", "page.press", "page.scroll",
                           "browser.goto", "done"])
