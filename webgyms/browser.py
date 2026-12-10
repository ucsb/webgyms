"""
Browser engine — supports multiple engines, tab management, and human mode.

    browser = Browser(engine="chromium")     # fast, some sites block
    browser = Browser(engine="firefox")      # better stealth
    browser = Browser(engine="camoufox")     # best stealth
    browser = Browser(headless=False)        # human mode — visible window for CAPTCHA solving
"""

from __future__ import annotations

import io
import time
from pathlib import Path
from typing import Any, Optional

import numpy as np
from PIL import Image
from playwright.async_api import async_playwright, Page, BrowserContext
from statemachine.exceptions import TransitionNotAllowed

from webgyms.states import BrowserState


class Browser:
    """Real browser — Chromium, Firefox, or Camoufox.

    All actions target the **active tab**. Use the tab management methods
    (new_tab, close_tab, switch_tab) to control which tab is active.
    """

    ENGINES = ("chromium", "firefox", "camoufox")

    def __init__(
        self,
        engine: str = "chromium",
        headless: bool = True,
        viewport: tuple[int, int] = (1280, 800),
        profile_dir: Optional[str] = None,
        user_agent: Optional[str] = None,
        proxy: Optional[str] = None,
    ):
        """
        Args:
            engine: "chromium", "firefox", or "camoufox"
            headless: True for training, False for human mode
            viewport: Browser window size (width, height)
            profile_dir: Path to persist cookies/sessions
            user_agent: Custom user agent string
            proxy: Proxy URL — residential proxy avoids datacenter IP blocks
                   e.g. "http://user:pass@proxy.com:8080"
                        "socks5://user:pass@proxy.com:1080"
        """
        if engine not in self.ENGINES:
            raise ValueError(f"Unknown engine '{engine}'. Choose from: {self.ENGINES}")
        self.engine = engine
        self.headless = headless
        self.viewport = {"width": viewport[0], "height": viewport[1]}
        self.profile_dir = profile_dir
        self.proxy = proxy
        self.user_agent = user_agent or (
            "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
            "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
        )
        self._state = BrowserState()
        self._pw = None
        self._camoufox = None
        self._camoufox_browser = None
        self._context: Optional[BrowserContext] = None
        self._pages: list[Page] = []
        self._active_idx: int = 0
        self._history: list[dict] = []

    # ── lifecycle ──────────────────────────────────

    @property
    def is_launched(self) -> bool:
        """True if the browser has been launched and is running."""
        return BrowserState.launched in self._state.configuration

    async def launch(self):
        self._state.send("launch")
        if self.engine == "camoufox":
            await self._launch_camoufox()
        else:
            await self._launch_playwright()

    async def _launch_playwright(self):
        self._pw = await async_playwright().start()
        launch_kwargs = dict(
            headless=self.headless,
            args=[
                "--disable-blink-features=AutomationControlled",
                "--no-first-run",
                "--no-default-browser-check",
            ],
            ignore_default_args=["--enable-automation"],
        )
        engine = self._pw.chromium if self.engine == "chromium" else self._pw.firefox

        proxy_config = {"server": self.proxy} if self.proxy else None

        if self.profile_dir:
            Path(self.profile_dir).mkdir(parents=True, exist_ok=True)
            ctx_kwargs = dict(user_agent=self.user_agent, viewport=self.viewport,
                              accept_downloads=False, **launch_kwargs)
            if proxy_config:
                ctx_kwargs["proxy"] = proxy_config
            self._context = await engine.launch_persistent_context(
                self.profile_dir, **ctx_kwargs,
            )
        else:
            if proxy_config:
                launch_kwargs["proxy"] = proxy_config
            browser = await engine.launch(**launch_kwargs)
            self._context = await browser.new_context(
                user_agent=self.user_agent, viewport=self.viewport,
                accept_downloads=False,
            )
        # Stealth
        await self._context.add_init_script("""
            Object.defineProperty(navigator, 'webdriver', {get: () => undefined});
            window.chrome = {runtime: {}};
        """)
        page = await self._context.new_page()
        self._pages = [page]
        self._active_idx = 0

    async def _launch_camoufox(self):
        from camoufox.async_api import AsyncCamoufox
        self._camoufox = AsyncCamoufox(headless=self.headless)
        self._camoufox_browser = await self._camoufox.__aenter__()
        page = await self._camoufox_browser.new_page()
        await page.set_viewport_size(self.viewport)
        self._pages = [page]
        self._active_idx = 0

    async def close(self):
        if BrowserState.closed in self._state.configuration:
            return
        self._state.send("close")
        if self._camoufox:
            await self._camoufox.__aexit__(None, None, None)
            self._camoufox = None
            self._camoufox_browser = None
        if self._context:
            await self._context.close()
        if self._pw:
            await self._pw.stop()
        self._pages = []
        self._active_idx = 0
        self._context = self._pw = None

    @property
    def page(self) -> Page:
        """The active tab's Page object."""
        if not self.is_launched:
            raise RuntimeError("Browser not launched. Call launch() first.")
        return self._pages[self._active_idx]

    # ── tab management ────────────────────────────

    @property
    def tab_count(self) -> int:
        """Number of open tabs."""
        return len(self._pages)

    @property
    def active_tab(self) -> int:
        """Index of the active tab."""
        return self._active_idx

    async def new_tab(self, url: str = "about:blank") -> int:
        """Open a new tab and make it active. Returns the new tab's index."""
        if self._camoufox_browser:
            page = await self._camoufox_browser.new_page()
            await page.set_viewport_size(self.viewport)
        elif self._context:
            page = await self._context.new_page()
        else:
            raise RuntimeError("Browser not launched.")
        self._pages.append(page)
        self._active_idx = len(self._pages) - 1
        if url != "about:blank":
            await self.goto(url)
        return self._active_idx

    async def close_tab(self, index: Optional[int] = None) -> None:
        """Close a tab. Defaults to the active tab.

        After closing, switches to the nearest remaining tab.
        Raises RuntimeError if closing the last tab.
        """
        if len(self._pages) <= 1:
            raise RuntimeError("Cannot close the last tab.")
        idx = index if index is not None else self._active_idx
        if idx < 0 or idx >= len(self._pages):
            raise IndexError(f"Tab index {idx} out of range (0-{len(self._pages) - 1}).")
        page = self._pages.pop(idx)
        await page.close()
        # Adjust active index
        if self._active_idx >= len(self._pages):
            self._active_idx = len(self._pages) - 1
        elif self._active_idx > idx:
            self._active_idx -= 1

    async def switch_tab(self, index: int) -> None:
        """Switch to the tab at the given index."""
        if index < 0 or index >= len(self._pages):
            raise IndexError(f"Tab index {index} out of range (0-{len(self._pages) - 1}).")
        self._active_idx = index
        await self._pages[self._active_idx].bring_to_front()

    # ── navigation ────────────────────────────────

    async def goto(self, url: str, wait_until: str = "domcontentloaded"):
        await self.page.goto(url, wait_until=wait_until, timeout=30_000)
        self.record_history()

    async def go_back(self):
        await self.page.go_back()

    async def go_forward(self):
        await self.page.go_forward()

    async def reload(self):
        await self.page.reload()

    def record_history(self):
        """Record the current URL in browsing history."""
        url = self.page.url
        if url and url != "about:blank":
            if not self._history or self._history[-1]["url"] != url:
                self._history.append({"url": url, "title": "", "timestamp": time.time()})

    @property
    def url(self) -> str:
        return self.page.url

    # ── observation ───────────────────────────────

    async def screenshot(self) -> np.ndarray:
        raw = await self.page.screenshot(type="png", timeout=10_000)
        img = Image.open(io.BytesIO(raw)).convert("RGB")
        return np.array(img)

    async def content(self) -> str:
        """Return the full HTML source of the active page."""
        return await self.page.content()

    async def is_loading(self) -> bool:
        """Return True if the active page is still loading."""
        return await self.page.evaluate("() => document.readyState") != "complete"

    async def evaluate(self, expression: str) -> Any:
        """Run a JS expression on the active page and return the result."""
        return await self.page.evaluate(expression)

    # ── page actions — mouse ─────────────────────

    async def click(self, x: int, y: int):
        await self.page.mouse.click(x, y)

    async def double_click(self, x: int, y: int):
        await self.page.mouse.dblclick(x, y)

    async def right_click(self, x: int, y: int):
        await self.page.mouse.click(x, y, button="right")

    async def hover(self, x: int, y: int):
        await self.page.mouse.move(x, y)

    async def drag(self, x: int, y: int, to_x: int, to_y: int, steps: int = 10):
        await self.page.mouse.move(x, y)
        await self.page.mouse.down()
        await self.page.mouse.move(to_x, to_y, steps=steps)
        await self.page.mouse.up()

    # ── page actions — keyboard ──────────────────

    async def type_text(self, text: str):
        await self.page.keyboard.insert_text(text)

    async def press_key(self, key: str):
        await self.page.keyboard.press(key)

    async def select_all_and_replace(self, text: str):
        await self.page.keyboard.press("ControlOrMeta+a")
        await self.page.keyboard.insert_text(text)

    # ── page actions — scroll ────────────────────

    async def scroll(self, x: int, y: int, delta_y: int):
        await self.page.mouse.move(x, y)
        await self.page.mouse.wheel(0, delta_y)

    async def scroll_horizontal(self, x: int, y: int, delta_x: int):
        await self.page.mouse.move(x, y)
        await self.page.mouse.wheel(delta_x, 0)

    # ── history ───────────────────────────────────

    def get_history(self) -> list[dict]:
        return list(self._history)

    def clear_history(self):
        self._history.clear()

    def delete_history_entry(self, url: str):
        self._history = [h for h in self._history if h["url"] != url]

    # ── cookies ───────────────────────────────────

    async def get_cookies(self) -> list[dict]:
        if self._context:
            return await self._context.cookies()
        return []

    async def set_cookie(self, name: str, value: str, **kwargs):
        if not self._context:
            return
        from urllib.parse import urlsplit
        domain = kwargs.pop("domain", urlsplit(self.url).hostname or "localhost")
        await self._context.add_cookies([{
            "name": name, "value": value, "domain": domain, "path": "/", **kwargs,
        }])

    async def delete_cookies(self, name: Optional[str] = None):
        if not self._context:
            return
        if name:
            cookies = await self._context.cookies()
            keep = [c for c in cookies if c["name"] != name]
            await self._context.clear_cookies()
            if keep:
                await self._context.add_cookies(keep)
        else:
            await self._context.clear_cookies()

    # ── web storage ───────────────────────────────

    async def get_local_storage(self) -> dict:
        return await self.page.evaluate("() => ({...localStorage})")

    async def set_local_storage(self, key: str, value: str):
        await self.page.evaluate("([k,v]) => localStorage.setItem(k,v)", [key, value])

    async def get_session_storage(self) -> dict:
        return await self.page.evaluate("() => ({...sessionStorage})")

    async def set_session_storage(self, key: str, value: str):
        await self.page.evaluate("([k,v]) => sessionStorage.setItem(k,v)", [key, value])

    async def clear_storage(self):
        await self.page.evaluate("() => { localStorage.clear(); sessionStorage.clear(); }")
