"""WebBrowse-v0 — open-ended browser environment with vision-only observations."""

from __future__ import annotations

import asyncio
from typing import Any, Optional

import gymnasium
import numpy as np
from gymnasium import spaces

from webgyms.browser import Browser


class WebBrowseEnv(gymnasium.Env):
    """
    Vision-first browser environment.

    Observation: RGB screenshot + cursor position + URL.
    Actions: click(x,y), type(text), press(key), scroll, open(url), wait, done.
    No DOM. No selectors. Just pixels.
    """

    metadata = {"render_modes": ["rgb_array"]}

    # Action types
    CLICK = 0
    TYPE = 1
    PRESS = 2
    SCROLL = 3
    OPEN = 4
    WAIT = 5
    DONE = 6

    ACTION_NAMES = ["click", "type", "press", "scroll", "open", "wait", "done"]
    PRESS_KEYS = ["Enter", "Tab", "Escape", "Backspace", "Delete",
                  "ArrowUp", "ArrowDown", "ArrowLeft", "ArrowRight", "BrowserBack"]

    def __init__(
        self,
        viewport: tuple[int, int] = (1280, 800),
        headless: bool = True,
        default_url: str = "about:blank",
        max_steps: int = 50,
        profile_dir: Optional[str] = None,
        render_mode: str = "rgb_array",
    ):
        super().__init__()
        self.viewport = viewport
        self.headless = headless
        self.default_url = default_url
        self.max_steps = max_steps
        self.profile_dir = profile_dir
        self.render_mode = render_mode

        self._browser = Browser(
            headless=headless,
            viewport=viewport,
            profile_dir=profile_dir,
        )
        self._loop = asyncio.new_event_loop()
        self._launched = False
        self._step_count = 0
        self._task = ""
        self._cursor = np.array([0.5, 0.5], dtype=np.float32)
        self._last_screenshot: Optional[np.ndarray] = None

        W, H = viewport
        self.observation_space = spaces.Dict({
            "screenshot": spaces.Box(0, 255, shape=(H, W, 3), dtype=np.uint8),
            "cursor": spaces.Box(0.0, 1.0, shape=(2,), dtype=np.float32),
            "url": spaces.Text(max_length=2048),
        })

        self.action_space = spaces.Dict({
            "type": spaces.Discrete(7),
            "x": spaces.Box(0, W - 1, shape=(), dtype=np.int32),
            "y": spaces.Box(0, H - 1, shape=(), dtype=np.int32),
            "text": spaces.Text(max_length=2000),
        })

    # -- Gymnasium interface --

    def reset(self, *, seed=None, options=None, task: str = "") -> tuple[dict, dict]:
        super().reset(seed=seed, options=options)
        self._task = task or (options or {}).get("task", "")
        url = (options or {}).get("url", self.default_url)
        self._step_count = 0
        self._cursor = np.array([0.5, 0.5], dtype=np.float32)

        if not self._launched:
            self._run(self._browser.launch())
            self._launched = True

        self._run(self._browser.goto(url))
        obs = self._observe()
        return obs, {"task": self._task, "url": self._browser.url}

    def step(self, action: dict) -> tuple[dict, float, bool, bool, dict]:
        self._step_count += 1
        action_type = int(action.get("type", self.CLICK))
        x = int(action.get("x", 0))
        y = int(action.get("y", 0))
        text = str(action.get("text", ""))

        reward = 0.0
        terminated = False
        info: dict[str, Any] = {"action": self.ACTION_NAMES[action_type]}

        if action_type == self.CLICK:
            self._run(self._browser.click(x, y))
            W, H = self.viewport
            self._cursor = np.array([x / W, y / H], dtype=np.float32)

        elif action_type == self.TYPE:
            self._run(self._browser.type_text(text))

        elif action_type == self.PRESS:
            key = text if text in self.PRESS_KEYS else "Enter"
            self._run(self._browser.press_key(key))

        elif action_type == self.SCROLL:
            delta = int(action.get("text", "300") if text else "300")
            self._run(self._browser.scroll(x, y, delta))

        elif action_type == self.OPEN:
            url = text if text.startswith("http") else f"https://{text}"
            self._run(self._browser.goto(url))

        elif action_type == self.WAIT:
            self._run(asyncio.sleep(0.5))

        elif action_type == self.DONE:
            terminated = True
            info["result"] = text

        # Small pause for page to settle
        self._run(asyncio.sleep(0.15))

        truncated = self._step_count >= self.max_steps
        obs = self._observe()
        info["url"] = self._browser.url
        info["step"] = self._step_count

        return obs, reward, terminated, truncated, info

    def render(self) -> Optional[np.ndarray]:
        return self._last_screenshot

    def close(self):
        if self._launched:
            self._run(self._browser.close())
            self._launched = False
        self._loop.close()

    # -- helpers --

    def _observe(self) -> dict:
        screenshot = self._run(self._browser.screenshot())
        self._last_screenshot = screenshot
        return {
            "screenshot": screenshot,
            "cursor": self._cursor.copy(),
            "url": self._browser.url,
        }

    def _run(self, coro):
        return self._loop.run_until_complete(coro)
