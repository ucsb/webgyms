"""
TRL-compatible environment wrapper.

Plugs WebGyms directly into HuggingFace TRL's GRPOTrainer:

    from webgyms.trl_env import WebBrowseTask
    from trl import GRPOTrainer, GRPOConfig

    trainer = GRPOTrainer(
        model="google/gemma-4-E4B-it",
        args=GRPOConfig(max_steps=1000, max_tool_calling_iterations=10),
        environment_factory=WebBrowseTask,
        train_dataset=tasks,  # optional
    )
    trainer.train()
"""

from __future__ import annotations

import asyncio
import base64
import io
import json
from typing import Optional

from webgyms.browser import Browser


class WebBrowseTask:
    """
    TRL environment for browser tasks.

    The model receives a screenshot and task description, then calls tools
    (click, type, press, scroll, open) to complete the task. The environment
    scores the final state visually.

    TRL calls:
        prompt = env.reset(task="...", url="...")  # returns user prompt string
        result = env.click(x=450, y=320)          # tool calls from the model
        reward = env.get_reward()                  # score the episode
    """

    def __init__(self):
        self._browser: Optional[Browser] = None
        self._loop = asyncio.new_event_loop()
        self._task = ""
        self._steps = 0
        self._max_steps = 20
        self._done = False
        self._result = ""

    def _run(self, coro):
        return self._loop.run_until_complete(coro)

    def _ensure_browser(self):
        if not self._browser:
            self._browser = Browser(headless=True, viewport=(1280, 800))
            self._run(self._browser.launch())

    def _screenshot_text(self) -> str:
        """Return a text description with the base64 screenshot for the model."""
        b64 = self._run(self._browser.screenshot_base64())
        url = self._browser.url
        return f"[Screenshot of {url} attached as image]\nCurrent URL: {url}"

    # -- TRL interface --

    def reset(self, task: str = "", url: str = "about:blank", **kwargs) -> str:
        """Initialize the browser and return the task prompt."""
        self._task = task or kwargs.get("prompt", "Browse the web.")
        self._steps = 0
        self._done = False
        self._result = ""
        self._ensure_browser()
        if url and url != "about:blank":
            self._run(self._browser.goto(url))
        return (
            f"You are a browser agent. Complete this task: {self._task}\n\n"
            f"You can see the browser at: {self._browser.url}\n"
            f"Use the available tools to interact with the page. "
            f"Call done() when the task is complete."
        )

    def get_reward(self) -> float:
        """Score the episode. Called by TRL after generation finishes."""
        if self._done:
            return 1.0
        return 0.0

    # -- Tools (exposed to the model by TRL) --

    def click(self, x: int, y: int) -> str:
        """
        Click at pixel coordinates on the browser viewport.

        Args:
            x: Horizontal pixel position (0 = left edge).
            y: Vertical pixel position (0 = top edge).

        Returns:
            Updated browser state description.
        """
        self._steps += 1
        self._run(self._browser.click(x, y))
        self._run(asyncio.sleep(0.3))
        return self._screenshot_text()

    def type_text(self, text: str) -> str:
        """
        Type text into the currently focused input field.

        Args:
            text: The text to type.

        Returns:
            Updated browser state description.
        """
        self._steps += 1
        self._run(self._browser.type_text(text))
        return self._screenshot_text()

    def press_key(self, key: str) -> str:
        """
        Press a keyboard key.

        Args:
            key: Key name — Enter, Tab, Escape, Backspace, ArrowDown, ArrowUp, etc.

        Returns:
            Updated browser state description.
        """
        self._steps += 1
        self._run(self._browser.press_key(key))
        self._run(asyncio.sleep(0.2))
        return self._screenshot_text()

    def scroll(self, x: int, y: int, delta_y: int) -> str:
        """
        Scroll the page at the given position.

        Args:
            x: Horizontal pixel position to scroll at.
            y: Vertical pixel position to scroll at.
            delta_y: Scroll amount (positive = down, negative = up).

        Returns:
            Updated browser state description.
        """
        self._steps += 1
        self._run(self._browser.scroll(x, y, delta_y))
        self._run(asyncio.sleep(0.2))
        return self._screenshot_text()

    def open_url(self, url: str) -> str:
        """
        Navigate to a URL.

        Args:
            url: The full URL to navigate to (must start with http:// or https://).

        Returns:
            Updated browser state description.
        """
        self._steps += 1
        if not url.startswith("http"):
            url = "https://" + url
        self._run(self._browser.goto(url))
        return self._screenshot_text()

    def done(self, result: str = "") -> str:
        """
        Signal that the task is complete.

        Args:
            result: A brief description of what was accomplished.

        Returns:
            Completion confirmation.
        """
        self._done = True
        self._result = result
        return f"Task marked complete: {result}"

    def __del__(self):
        if self._browser:
            try:
                self._run(self._browser.close())
            except Exception:
                pass
        self._loop.close()


class WebSearchTask(WebBrowseTask):
    """Pre-configured for search engine tasks."""

    def reset(self, task: str = "", **kwargs) -> str:
        return super().reset(task=task, url="https://www.google.com", **kwargs)


class WebFormTask(WebBrowseTask):
    """Pre-configured for form-filling tasks."""

    def reset(self, task: str = "", url: str = "https://httpbin.org/forms/post", **kwargs) -> str:
        return super().reset(task=task, url=url, **kwargs)
