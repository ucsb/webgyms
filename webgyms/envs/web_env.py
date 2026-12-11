"""
Web-v0 — Real browser environment.

    def my_reward(obs, action, info):
        if "wikipedia.org" in obs["url"]:
            return 1.0
        return 0.0

    env = webgyms.make("Web-v0", reward_fn=my_reward)
    obs, info = env.reset(options={"url": "https://www.google.com", "task": "Find Wikipedia"})

    done = False
    while not done:
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated

    env.close()

Observation — what a real browser shows you:
    obs["screenshot"]       — the rendered screen
    obs["html"]             — page source
    obs["url"]              — address bar
    obs["cursor"]           — cursor position [x, y]
    obs["viewport"]         — window size [w, h]
    obs["cookies"]          — browser cookies (JSON)
    obs["local_storage"]    — localStorage (JSON)
    obs["session_storage"]  — sessionStorage (JSON)
    obs["history"]          — browsing history (JSON)
    obs["loading"]          — is the page still loading?

Reward — YOU provide the reward function. The env just executes it.
"""

from __future__ import annotations

import asyncio
import json
from typing import Any, Callable, Optional

import gymnasium
import numpy as np
from gymnasium import spaces

from webgyms.browser import Browser
from webgyms.actions import ActionSpace, BASIC, CHROME, DESKTOP, MOBILE
from webgyms.executor import execute_action
from webgyms.spaces import BrowserText, WebActionSpace
from webgyms.states import EnvironmentState

# Type: reward_fn(obs, action, info) -> float
RewardFn = Callable[[dict, dict, dict], float]

# Actions that move the mouse — get a post-action delay for navigation
_NAVIGATION_ACTIONS = frozenset({"page.click", "page.press", "page.hotkey"})


def _no_reward(obs, action, info):
    raise ValueError(
        "No reward function provided. Pass reward_fn to webgyms.make():\n\n"
        "    def my_reward(obs, action, info):\n"
        "        return 1.0 if 'wikipedia' in obs['url'] else 0.0\n\n"
        "    env = webgyms.make('Web-v0', reward_fn=my_reward)\n"
    )


class WebEnv(gymnasium.Env):
    """Chrome training environment. Any URL. Any task. You provide the reward."""

    metadata = {"render_modes": ["human", "rgb_array"]}

    def __init__(
        self,
        reward_fn: RewardFn = _no_reward,
        engine: str = "chrome",
        viewport: tuple[int, int] = (1280, 800),
        max_steps: int = 30,
        render_mode: Optional[str] = None,
        action_set: str | ActionSpace | None = None,
        profile_dir: Optional[str] = None,
        proxy: Optional[str] = None,
        upload_dir: Optional[str] = None,
        download_dir: Optional[str] = None,
        **kwargs,
    ):
        """
        Args:
            reward_fn: Your reward function — reward_fn(obs, action, info) -> float
            engine: "chrome" (default), "chromium", "firefox" (better stealth), "camoufox" (best stealth)
            viewport: Browser window size (width, height)
            max_steps: Maximum steps per episode
            render_mode: "human" opens a visible browser window (for CAPTCHA solving)
            action_set: "chrome", "basic", "desktop", "mobile", or an ActionSpace instance
            profile_dir: Path to persist cookies/sessions between runs
            proxy: Proxy URL for residential IP (e.g. "http://user:pass@proxy.com:8080")
        """
        super().__init__()
        self.viewport = viewport
        self.max_steps = max_steps
        self.render_mode = render_mode
        self.reward_fn = reward_fn
        self._engine = engine

        if action_set is None:
            action_set = "chrome" if engine == "chrome" else "basic"
        if isinstance(action_set, str):
            self.actions = {"basic": BASIC, "chrome": CHROME, "desktop": DESKTOP, "mobile": MOBILE}[action_set]
        else:
            self.actions = action_set

        W, H = viewport
        self._browser = Browser(engine=engine,
                                headless=(render_mode != "human"),
                                viewport=viewport, profile_dir=profile_dir,
                                proxy=proxy, upload_dir=upload_dir, download_dir=download_dir)
        self._loop = asyncio.new_event_loop()
        self._state = EnvironmentState()
        self._step_count = 0
        self._task = ""
        self._has_reset = False
        self._last_screenshot = None
        self._cursor = np.array([W // 2, H // 2], dtype=np.int32)

        self.observation_space = spaces.Dict({
            "screenshot": spaces.Box(0, 255, shape=(H, W, 3), dtype=np.uint8),
            "html": BrowserText(max_length=500_000),
            "url": BrowserText(max_length=2048),
            "cursor": spaces.Box(low=np.array([0, 0]), high=np.array([W - 1, H - 1]), dtype=np.int32),
            "viewport": spaces.Box(low=np.array([1, 1]), high=np.array([W, H]), dtype=np.int32),
            "cookies": BrowserText(max_length=50_000),
            "local_storage": BrowserText(max_length=50_000),
            "session_storage": BrowserText(max_length=50_000),
            "history": BrowserText(max_length=50_000),
            "loading": spaces.Discrete(2),
        })
        if self._engine == "chrome":
            self.observation_space["browser_state"] = BrowserText(max_length=500_000)
        self.action_space = WebActionSpace(self.actions, W, H)

    def reset(self, *, seed=None, options=None) -> tuple[dict, dict]:
        super().reset(seed=seed, options=options)
        self._state.send("reset")
        self._step_count = 0
        W, H = self.viewport
        self._cursor = np.array([W // 2, H // 2], dtype=np.int32)
        options = options or {}
        self._task = options.get("task", "")
        url = options.get("url", "about:blank")

        if self._engine == "chrome" and self._has_reset and not self._browser.profile_dir:
            old = self._browser
            self._run(old.close())
            self._browser = Browser(engine=self._engine, headless=old.headless, viewport=self.viewport,
                                    proxy=old.proxy, upload_dir=old.upload_dir, download_dir=old.download_dir)
        self._browser.last_result = None
        if not self._browser.is_launched:
            self._run(self._browser.launch())

        self._run(self._browser.goto(url))
        self._run(asyncio.sleep(1.0))

        obs = self._observe()
        self._has_reset = True
        return obs, {"task": self._task, "url": obs["url"]}

    def step(self, action) -> tuple[dict, float, bool, bool, dict]:
        self._state.send("step")
        self._step_count += 1

        if isinstance(action, str):
            from webgyms.schema import parse_action
            action = parse_action(action, self.actions, self.viewport)

        action_id = int(action["type"])
        x = int(action.get("x", 0))
        y = int(action.get("y", 0))
        text = str(action.get("text", ""))
        name = self.actions[action_id].name

        extra = action

        # Capture URL before action for history tracking
        before_url = self._browser.url

        # Execute via centralized dispatcher
        action_error = None
        try:
            cursor_pos = self._run(execute_action(
                self._browser, name, x, y, text, extra=extra,
            ))
            if cursor_pos is not None:
                self._cursor = np.array(cursor_pos, dtype=np.int32)
        except Exception as exc:
            if self._engine == "chrome":
                action_error = str(exc)
                self._browser.last_result = {"error": action_error}

        # Post-action timing
        if name in _NAVIGATION_ACTIONS:
            self._run(asyncio.sleep(0.3))
            # Track URL changes from click-triggered navigations
            if name == "page.click" and self._browser.url != before_url:
                self._browser.record_history()
        elif name == "page.find":
            self._run(asyncio.sleep(0.3))
        elif name == "wait":
            pass  # executor handles the sleep

        # Observe
        obs = self._observe()
        info = {"action": name, "step": self._step_count,
                "task": self._task, "url": obs["url"]}

        if action_error:
            info["action_error"] = action_error
        reward = self.reward_fn(obs, action, info)

        terminated = name == "done"
        truncated = self._step_count >= self.max_steps

        if terminated or truncated:
            self._state.send("end_episode")

        return obs, reward, terminated, truncated, info

    def render(self):
        if self.render_mode == "rgb_array":
            return self._last_screenshot

    def close(self):
        if EnvironmentState.closed in self._state.configuration:
            return
        self._state.send("close")
        if self._browser.is_launched:
            self._run(self._browser.close())
        self._loop.close()

    def _observe(self) -> dict:
        try:
            screenshot = self._run(self._browser.screenshot())
            self._last_screenshot = screenshot
        except Exception:
            screenshot = np.zeros((*reversed(self.viewport), 3), dtype=np.uint8)
        try:
            html = self._run(self._browser.content())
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
        try:
            loading = self._run(self._browser.is_loading())
        except Exception:
            loading = False

        W, H = self.viewport
        return {
            **({"browser_state": json.dumps(self._run(self._browser.chrome_state()))} if self._engine == "chrome" else {}),
            "screenshot": screenshot,
            "html": html,
            "url": self._browser.url,
            "cursor": self._cursor.copy(),
            "viewport": np.array([W, H], dtype=np.int32),
            "cookies": json.dumps(cookies, default=str),
            "local_storage": json.dumps(local_storage),
            "session_storage": json.dumps(session_storage),
            "history": json.dumps(self._browser.get_history(), default=str),
            "loading": loading,
        }

    def _run(self, coro):
        return self._loop.run_until_complete(coro)
