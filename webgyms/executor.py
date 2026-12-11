"""
Centralized action execution — maps action names to Browser method calls.

This is the single dispatch point. Both WebEnv and WebTaskEnv call
execute_action() instead of maintaining their own if/elif chains.

    from webgyms.executor import execute_action

    cursor = await execute_action(browser, "page.click", x=640, y=400)
    # cursor = (640, 400) for mouse actions, None for others
"""

from __future__ import annotations

import asyncio
import json
from typing import TYPE_CHECKING, Optional

from webgyms.actions.registry import ACTIONS, CHROME_NATIVE

if TYPE_CHECKING:
    from webgyms.browser import Browser


async def execute_action(
    browser: Browser,
    name: str,
    x: int = 0,
    y: int = 0,
    text: str = "",
    extra: Optional[dict] = None,
) -> tuple[int, int] | None:
    """Execute a named action on the browser.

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
    if name in CHROME_NATIVE or (browser.engine == "chrome" and name in {"browser.clear_history", "browser.delete_history"}):
        fields = ACTIONS[name].params
        if fields and text.startswith("{") and not any(p.name in extra for p in fields):
            # Fixed-shape Gymnasium dicts can carry multiple named parameters in their text slot.
            params = json.loads(text)
            if not isinstance(params, dict) or set(params) != {p.name for p in fields}:
                raise ValueError(f"Invalid named parameters for {name}")
        else:
            params = {p.name: extra.get(p.name, text) for p in fields}
        await browser.chrome_action(name, params)
        return None
    if name == "page.upload":
        await browser.upload(text)
        return None
    if name == "page.redo":
        await browser.press_key("ControlOrMeta+Shift+z")
        return None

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
        delta = int(extra.get("delta", text or 300))
        await browser.scroll(x, y, delta)
    elif name == "page.scroll_h":
        delta = int(extra.get("delta", text or 300))
        await browser.scroll_horizontal(x, y, delta)

    # ── page.* — find ──
    elif name == "page.find":
        if text:
            await browser.page.evaluate("query => window.find(query, false, false, true)", text)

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


    # ── control ──
    elif name == "wait":
        ms = int(extra.get("duration", text or 500))
        await asyncio.sleep(max(ms, 0) / 1000.0)
    elif name in ("done", "noop"):
        pass

    return None
