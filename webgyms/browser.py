"""
Browser engine — supports multiple engines and human mode.

    browser = Browser(engine="chromium")     # fast, some sites block
    browser = Browser(engine="firefox")      # better stealth
    browser = Browser(engine="camoufox")     # best stealth
    browser = Browser(headless=False)        # human mode — visible window for CAPTCHA solving
"""

from __future__ import annotations

import asyncio
import base64
import io
import time
from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image
from playwright.async_api import async_playwright, Page, BrowserContext


class Browser:
    """Real browser — Chromium, Firefox, or Camoufox."""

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
        self._pw = None
        self._camoufox = None
        self._context: Optional[BrowserContext] = None
        self._page: Optional[Page] = None
        self._history: list[dict] = []

    # -- lifecycle --

    async def launch(self):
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
        self._page = await self._context.new_page()

    async def _launch_camoufox(self):
        from camoufox.async_api import AsyncCamoufox
        self._camoufox = AsyncCamoufox(headless=self.headless)
        browser = await self._camoufox.__aenter__()
        self._page = await browser.new_page()
        await self._page.set_viewport_size(self.viewport)

    async def close(self):
        if self._camoufox:
            await self._camoufox.__aexit__(None, None, None)
            self._camoufox = None
        if self._context:
            await self._context.close()
        if self._pw:
            await self._pw.stop()
        self._page = self._context = self._pw = None

    @property
    def page(self) -> Page:
        assert self._page, "Call launch() first."
        return self._page

    # -- navigation --

    async def goto(self, url: str, wait_until: str = "domcontentloaded"):
        await self.page.goto(url, wait_until=wait_until, timeout=30_000)
        self._record_history()

    def _record_history(self):
        url = self.page.url
        if url and url != "about:blank":
            if not self._history or self._history[-1]["url"] != url:
                self._history.append({"url": url, "title": "", "timestamp": time.time()})

    @property
    def url(self) -> str:
        return self.page.url

    # -- observation --

    async def screenshot(self) -> np.ndarray:
        raw = await self.page.screenshot(type="png", timeout=10_000)
        img = Image.open(io.BytesIO(raw)).convert("RGB")
        return np.array(img)

    # -- actions --

    async def click(self, x: int, y: int):
        await self.page.mouse.click(x, y)

    async def type_text(self, text: str):
        await self.page.keyboard.insert_text(text)

    async def press_key(self, key: str):
        await self.page.keyboard.press(key)

    async def scroll(self, x: int, y: int, delta_y: int):
        await self.page.mouse.move(x, y)
        await self.page.mouse.wheel(0, delta_y)

    async def select_all_and_replace(self, text: str):
        await self.page.keyboard.press("ControlOrMeta+a")
        await self.page.keyboard.insert_text(text)

    # -- history --

    def get_history(self) -> list[dict]:
        return list(self._history)

    def clear_history(self):
        self._history.clear()

    def delete_history_entry(self, url: str):
        self._history = [h for h in self._history if h["url"] != url]

    # -- storage --

    async def get_cookies(self) -> list[dict]:
        if self._context:
            return await self._context.cookies()
        return []

    async def set_cookie(self, name: str, value: str, **kwargs):
        if not self._context:
            return
        from urllib.parse import urlsplit
        domain = kwargs.pop("domain", urlsplit(self.url).hostname or "localhost")
        await self._context.add_cookies([{"name": name, "value": value, "domain": domain, "path": "/", **kwargs}])

    async def delete_cookies(self, name: str = None):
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
