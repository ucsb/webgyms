"""
Web-v0 — Real browser environment.

    env = webgyms.make("Web-v0")
    obs, info = env.reset(options={"url": "https://www.google.com", "task": "Search for penguins"})

Observation — what a real browser provides:
    obs["screenshot"]   # np.ndarray (H, W, 3) — the rendered pixels
    obs["html"]         # str — the page source (View Page Source)
    obs["url"]          # str — the address bar
"""

from __future__ import annotations

import asyncio
from typing import Optional

import gymnasium
import numpy as np
from gymnasium import spaces

from webgyms.browser import Browser
from webgyms.actions import ActionSpace, BASIC, DESKTOP, MOBILE
from webgyms.spaces import WebActionSpace
from webgyms.rewards import EmbeddingReward

PRESS_KEYS = ["Enter", "Tab", "Escape", "Backspace", "Delete",
              "ArrowUp", "ArrowDown", "ArrowLeft", "ArrowRight"]


class WebEnv(gymnasium.Env):
    """Real Chromium browser. Any URL. Any task."""

    metadata = {"render_modes": ["human", "rgb_array"]}

    def __init__(
        self,
        viewport: tuple[int, int] = (1280, 800),
        max_steps: int = 30,
        render_mode: Optional[str] = None,
        action_set: str | ActionSpace = "basic",
        profile_dir: Optional[str] = None,
        reward_mode: str = "embedding",
        **kwargs,
    ):
        super().__init__()
        self.viewport = viewport
        self.max_steps = max_steps
        self.render_mode = render_mode
        self.reward_mode = reward_mode

        if isinstance(action_set, str):
            self.actions = {"basic": BASIC, "desktop": DESKTOP, "mobile": MOBILE}[action_set]
        else:
            self.actions = action_set

        W, H = viewport
        self._browser = Browser(headless=(render_mode != "human"),
                                viewport=viewport, profile_dir=profile_dir)
        self._loop = asyncio.new_event_loop()
        self._launched = False
        self._step_count = 0
        self._task = ""
        self._last_screenshot = None
        self._cursor = np.array([W // 2, H // 2], dtype=np.int32)
        self._reward_fn = None
        self.observation_space = spaces.Dict({
            "screenshot": spaces.Box(0, 255, shape=(H, W, 3), dtype=np.uint8),
            "html": spaces.Text(max_length=500_000),
            "url": spaces.Text(max_length=2048),
            "cursor": spaces.Box(low=np.array([0, 0]), high=np.array([W - 1, H - 1]), dtype=np.int32),
            "viewport": spaces.Box(low=np.array([1, 1]), high=np.array([W, H]), dtype=np.int32),
            "cookies": spaces.Text(max_length=50_000),
            "local_storage": spaces.Text(max_length=50_000),
            "session_storage": spaces.Text(max_length=50_000),
            "history": spaces.Text(max_length=50_000),
            "loading": spaces.Discrete(2),  # 0=loaded, 1=still loading
        })
        self.action_space = WebActionSpace(self.actions, W, H)

    def reset(self, *, seed=None, options=None) -> tuple[dict, dict]:
        super().reset(seed=seed, options=options)
        self._step_count = 0
        options = options or {}
        self._task = options.get("task", "")
        url = options.get("url", "about:blank")

        if not self._launched:
            self._run(self._browser.launch())
            self._launched = True

        self._run(self._browser.goto(url))
        self._run(asyncio.sleep(1.0))

        self._reward_fn = None
        if self._task and self.reward_mode == "embedding":
            self._reward_fn = EmbeddingReward()
            self._reward_fn.set_goal(self._task)

        obs = self._observe()

        if self._reward_fn:
            self._reward_fn.set_state(obs["html"][:2000])

        return obs, {"task": self._task, "url": obs["url"]}

    def step(self, action) -> tuple[dict, float, bool, bool, dict]:
        self._step_count += 1

        if isinstance(action, str):
            from webgyms.schema import parse_action
            action = parse_action(action, self.actions, self.viewport)

        action_id = int(action["type"])
        x = int(action.get("x", 0))
        y = int(action.get("y", 0))
        text = str(action.get("text", ""))
        name = self.actions[action_id].name

        try:
            # page.* — interact with the webpage
            if name == "page.click":
                self._cursor = np.array([x, y], dtype=np.int32)
                before = self._browser.url
                self._run(self._browser.click(x, y))
                self._run(asyncio.sleep(0.3))
                if self._browser.url != before:
                    self._browser._record_history()
            elif name == "page.double_click":
                self._cursor = np.array([x, y], dtype=np.int32)
                self._run(self._browser.page.mouse.dblclick(x, y))
            elif name == "page.right_click":
                self._cursor = np.array([x, y], dtype=np.int32)
                self._run(self._browser.page.mouse.click(x, y, button="right"))
            elif name == "page.hover":
                self._cursor = np.array([x, y], dtype=np.int32)
                self._run(self._browser.page.mouse.move(x, y))
            elif name == "page.type" and text:
                self._run(self._browser.type_text(text))
            elif name == "page.press":
                self._run(self._browser.press_key(text if text in PRESS_KEYS else "Enter"))
                self._run(asyncio.sleep(0.3))
            elif name == "page.hotkey" and text:
                self._run(self._browser.press_key(text))
            elif name == "page.clear":
                self._run(self._browser.select_all_and_replace(""))
            elif name == "page.select_all":
                self._run(self._browser.press_key("ControlOrMeta+a"))
            elif name == "page.copy":
                self._run(self._browser.press_key("ControlOrMeta+c"))
            elif name == "page.paste":
                self._run(self._browser.press_key("ControlOrMeta+v"))
            elif name == "page.cut":
                self._run(self._browser.press_key("ControlOrMeta+x"))
            elif name == "page.undo":
                self._run(self._browser.press_key("ControlOrMeta+z"))
            elif name == "page.scroll":
                delta = int(text) if text.lstrip("-").isdigit() else 300
                self._run(self._browser.scroll(x, y, delta))
            elif name == "page.find" and text:
                self._run(self._browser.press_key("ControlOrMeta+f"))
                self._run(asyncio.sleep(0.3))
                self._run(self._browser.type_text(text))
            elif name.startswith("page.tap") or name.startswith("page.swipe"):
                self._cursor = np.array([x, y], dtype=np.int32)
                self._run(self._browser.click(x, y))

            # browser.* — interact with the browser chrome
            elif name == "browser.back":
                self._run(self._browser.page.go_back())
            elif name == "browser.forward":
                self._run(self._browser.page.go_forward())
            elif name == "browser.refresh":
                self._run(self._browser.page.reload())
            elif name == "browser.goto" and text:
                url = text if text.startswith("http") else f"https://{text}"
                try:
                    self._run(self._browser.goto(url))
                except Exception:
                    pass
            elif name == "browser.set_cookie" and text:
                parts = text.split("=", 1)
                if len(parts) == 2:
                    self._run(self._browser.set_cookie(parts[0], parts[1]))
            elif name == "browser.delete_cookie" and text:
                self._run(self._browser.delete_cookies(text))
            elif name == "browser.clear_cookies":
                self._run(self._browser.delete_cookies())
            elif name == "browser.set_local_storage" and text:
                parts = text.split("=", 1)
                if len(parts) == 2:
                    self._run(self._browser.set_local_storage(parts[0], parts[1]))
            elif name == "browser.set_session_storage" and text:
                parts = text.split("=", 1)
                if len(parts) == 2:
                    self._run(self._browser.set_session_storage(parts[0], parts[1]))
            elif name == "browser.clear_storage":
                self._run(self._browser.clear_storage())
            elif name == "browser.clear_history":
                self._browser.clear_history()
            elif name == "browser.delete_history" and text:
                self._browser.delete_history_entry(text)
            elif name == "wait":
                self._run(asyncio.sleep(0.5))
        except Exception:
            pass

        obs = self._observe()

        reward = 0.0
        if self._reward_fn:
            r, _ = self._reward_fn.step(obs["html"][:2000])
            reward += r
        if self._step_count < self.max_steps and name != "done":
            reward -= 0.01

        terminated = name == "done"
        truncated = self._step_count >= self.max_steps

        return obs, reward, terminated, truncated, {
            "action": name, "step": self._step_count,
            "task": self._task, "url": obs["url"],
        }

    def render(self):
        if self.render_mode == "rgb_array":
            return self._last_screenshot

    def close(self):
        if self._launched:
            self._run(self._browser.close())
            self._launched = False
        self._loop.close()

    def _observe(self) -> dict:
        try:
            screenshot = self._run(self._browser.screenshot())
            self._last_screenshot = screenshot
        except Exception:
            screenshot = np.zeros((*reversed(self.viewport), 3), dtype=np.uint8)
        try:
            html = self._run(self._browser.page.content())
        except Exception:
            html = ""
        try:
            cookies = self._run(self._browser.get_cookies())
        except Exception:
            cookies = []
        try:
            local_storage = self._run(self._browser.get_local_storage())
        except Exception:
            local_storage = {}
        try:
            session_storage = self._run(self._browser.get_session_storage())
        except Exception:
            session_storage = {}
        W, H = self.viewport
        import json
        return {
            "screenshot": screenshot,
            "html": html,
            "url": self._browser.url,
            "cursor": self._cursor.copy(),
            "viewport": np.array([W, H], dtype=np.int32),
            "cookies": json.dumps(cookies, default=str),
            "local_storage": json.dumps(local_storage),
            "session_storage": json.dumps(session_storage),
            "history": json.dumps(self._browser.get_history(), default=str),
            "loading": self._is_loading(),
        }

    def _is_loading(self) -> bool:
        """Check if the page is still loading — like the spinner in the tab."""
        try:
            state = self._run(self._browser.page.evaluate("() => document.readyState"))
            return state != "complete"
        except Exception:
            return False

    def _run(self, coro):
        return self._loop.run_until_complete(coro)
