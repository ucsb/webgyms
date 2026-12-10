"""
WebGyms Action Registry.

Two categories — same as how a human interacts with a browser:

    page.*      Actions on the webpage (click, type, scroll, etc.)
    browser.*   Actions on the browser chrome (tabs, history, cookies, etc.)

"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Optional

import numpy as np

if TYPE_CHECKING:
    from webgyms.browser import Browser


# ─────────────────────────────────────────────────
# Data classes
# ─────────────────────────────────────────────────

@dataclass(frozen=True)
class ParamDef:
    """Definition of a single action parameter."""
    name: str
    type: str  # "int" or "str"


@dataclass(frozen=True)
class ActionDef:
    """Definition of a single browser action."""
    id: int
    name: str
    category: str       # "page", "browser", or "control"
    params: tuple[ParamDef, ...]
    description: str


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
_reg("wait",                "control", (),                                           "Wait for page to update")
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


# ─────────────────────────────────────────────────
# Centralized action execution
# ─────────────────────────────────────────────────

async def execute_action(
    browser: Browser,
    name: str,
    x: int = 0,
    y: int = 0,
    text: str = "",
    extra: Optional[dict] = None,
) -> tuple[int, int] | None:
    """Execute a named action on the browser.

    This is the single dispatch point — both WebEnv and WebTaskEnv call this
    instead of maintaining their own if/elif chains.

    Args:
        browser: The Browser instance to act on.
        name: Action name (e.g. "page.click", "browser.goto").
        x: Pixel x-coordinate (for mouse actions).
        y: Pixel y-coordinate (for mouse actions).
        text: Text parameter (typed text, key name, URL, etc.).
        extra: Additional params (e.g. {"to_x": int, "to_y": int} for drag).

    Returns:
        (x, y) cursor position for mouse-moving actions, None otherwise.
        Does NOT sleep — callers handle post-action timing.
    """
    extra = extra or {}

    # ── page.* — mouse ──
    if name == "page.click":
        await browser.click(x, y)
        return (x, y)
    elif name == "page.double_click":
        await browser.double_click(x, y)
        return (x, y)
    elif name == "page.right_click":
        await browser.right_click(x, y)
        return (x, y)
    elif name == "page.hover":
        await browser.hover(x, y)
        return (x, y)
    elif name == "page.drag":
        to_x = int(extra.get("to_x", x))
        to_y = int(extra.get("to_y", y))
        await browser.drag(x, y, to_x, to_y)
        return (to_x, to_y)

    # ── page.* — touch (dispatch to click) ──
    elif name.startswith("page.tap") or name.startswith("page.swipe") or \
         name.startswith("page.long_press") or name.startswith("page.pinch"):
        await browser.click(x, y)
        return (x, y)

    # ── page.* — keyboard ──
    elif name == "page.type":
        if text:
            await browser.type_text(text)
    elif name == "page.press":
        await browser.press_key(text or "Enter")
    elif name == "page.hotkey":
        if text:
            await browser.press_key(text)
    elif name == "page.select_all":
        await browser.press_key("ControlOrMeta+a")
    elif name == "page.copy":
        await browser.press_key("ControlOrMeta+c")
    elif name == "page.paste":
        await browser.press_key("ControlOrMeta+v")
    elif name == "page.cut":
        await browser.press_key("ControlOrMeta+x")
    elif name == "page.undo":
        await browser.press_key("ControlOrMeta+z")
    elif name == "page.clear":
        await browser.select_all_and_replace("")

    # ── page.* — scroll ──
    elif name == "page.scroll":
        delta = int(text) if text.lstrip("-").isdigit() else 300
        await browser.scroll(x, y, delta)
    elif name == "page.scroll_h":
        delta = int(text) if text.lstrip("-").isdigit() else 300
        await browser.scroll_horizontal(x, y, delta)

    # ── page.* — find ──
    elif name == "page.find":
        if text:
            await browser.press_key("ControlOrMeta+f")
            await browser.type_text(text)

    # ── browser.* — navigation ──
    elif name == "browser.back":
        await browser.go_back()
    elif name == "browser.forward":
        await browser.go_forward()
    elif name == "browser.refresh":
        await browser.reload()
    elif name == "browser.goto":
        if text:
            url = text if text.startswith("http") else f"https://{text}"
            await browser.goto(url)

    # ── browser.* — tabs ──
    elif name == "browser.new_tab":
        await browser.new_tab()
    elif name == "browser.close_tab":
        if browser.tab_count > 1:
            await browser.close_tab()
    elif name == "browser.switch_tab":
        if text:
            try:
                await browser.switch_tab(int(text))
            except (ValueError, IndexError):
                pass

    # ── browser.* — history ──
    elif name == "browser.clear_history":
        browser.clear_history()
    elif name == "browser.delete_history":
        if text:
            browser.delete_history_entry(text)

    # ── browser.* — cookies ──
    elif name == "browser.set_cookie":
        if text:
            parts = text.split("=", 1)
            if len(parts) == 2:
                await browser.set_cookie(parts[0], parts[1])
    elif name == "browser.delete_cookie":
        if text:
            await browser.delete_cookies(text)
    elif name == "browser.clear_cookies":
        await browser.delete_cookies()

    # ── browser.* — storage ──
    elif name == "browser.set_local_storage":
        if text:
            parts = text.split("=", 1)
            if len(parts) == 2:
                await browser.set_local_storage(parts[0], parts[1])
    elif name == "browser.set_session_storage":
        if text:
            parts = text.split("=", 1)
            if len(parts) == 2:
                await browser.set_session_storage(parts[0], parts[1])
    elif name == "browser.clear_storage":
        await browser.clear_storage()

    # ── browser.* — bookmarks ──
    elif name == "browser.bookmark":
        pass  # bookmarks tracked by env if needed

    # ── control ──
    elif name in ("wait", "done", "noop"):
        pass

    return None
