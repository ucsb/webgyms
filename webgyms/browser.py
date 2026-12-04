"""Playwright browser lifecycle — shared across environments."""

from __future__ import annotations

import asyncio
import base64
import io
from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image
from playwright.async_api import async_playwright, Page, BrowserContext


class Browser:
    """Manages a single Chromium instance with stealth defaults."""

    def __init__(
        self,
        headless: bool = True,
        viewport: tuple[int, int] = (1280, 800),
        profile_dir: Optional[str] = None,
        user_agent: Optional[str] = None,
    ):
        self.headless = headless
        self.viewport = {"width": viewport[0], "height": viewport[1]}
        self.profile_dir = profile_dir
        self.user_agent = user_agent or (
            "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
            "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
        )
        self._pw = None
        self._context: Optional[BrowserContext] = None
        self._page: Optional[Page] = None
        self._loop = None

    # -- lifecycle --

    async def launch(self):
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
        if self.profile_dir:
            Path(self.profile_dir).mkdir(parents=True, exist_ok=True)
            self._context = await self._pw.chromium.launch_persistent_context(
                self.profile_dir, user_agent=self.user_agent,
                viewport=self.viewport, accept_downloads=False, **launch_kwargs,
            )
        else:
            browser = await self._pw.chromium.launch(**launch_kwargs)
            self._context = await browser.new_context(
                user_agent=self.user_agent, viewport=self.viewport,
                accept_downloads=False,
            )
        # Stealth: remove webdriver flag on every new page
        await self._context.add_init_script("""
            Object.defineProperty(navigator, 'webdriver', {get: () => undefined});
            window.chrome = {runtime: {}};
        """)
        self._page = await self._context.new_page()

    async def close(self):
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

    @property
    def url(self) -> str:
        return self.page.url

    @property
    def title(self) -> str:
        return asyncio.get_event_loop().run_until_complete(self.page.title())

    # -- observation --

    async def screenshot(self) -> np.ndarray:
        """Capture the viewport as an RGB numpy array."""
        raw = await self.page.screenshot(type="png", timeout=10_000)
        img = Image.open(io.BytesIO(raw)).convert("RGB")
        return np.array(img)

    async def screenshot_base64(self) -> str:
        raw = await self.page.screenshot(type="png", timeout=10_000)
        return base64.b64encode(raw).decode()

    # -- actions (raw input only, no DOM selectors) --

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

    # -- tracing (for demonstration recording) --

    async def start_tracing(self, screenshots: bool = True):
        await self._context.tracing.start(screenshots=screenshots, snapshots=True)

    async def stop_tracing(self, path: str):
        await self._context.tracing.stop(path=path)
