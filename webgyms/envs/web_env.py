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
from webgyms.actions import ActionSpace, BASIC, DESKTOP, MOBILE
from webgyms.spaces import WebActionSpace

PRESS_KEYS = ["Enter", "Tab", "Escape", "Backspace", "Delete",
              "ArrowUp", "ArrowDown", "ArrowLeft", "ArrowRight"]

# Type: reward_fn(obs, action, info) -> float
RewardFn = Callable[[dict, dict, dict], float]


def _no_reward(obs, action, info):
    raise ValueError(
        "No reward function provided. Pass reward_fn to webgyms.make():\n\n"
        "    def my_reward(obs, action, info):\n"
        "        return 1.0 if 'wikipedia' in obs['url'] else 0.0\n\n"
        "    env = webgyms.make('Web-v0', reward_fn=my_reward)\n"
    )


class WebEnv(gymnasium.Env):
    """Real Chromium browser. Any URL. Any task. You provide the reward."""

    metadata = {"render_modes": ["human", "rgb_array"]}

    def __init__(
        self,
        reward_fn: RewardFn = _no_reward,
        engine: str = "chromium",
        viewport: tuple[int, int] = (1280, 800),
        max_steps: int = 30,
        render_mode: Optional[str] = None,
        action_set: str | ActionSpace = "basic",
        profile_dir: Optional[str] = None,
        proxy: Optional[str] = None,
        **kwargs,
    ):
        """
        Args:
            reward_fn: Your reward function — reward_fn(obs, action, info) -> float
            engine: "chromium" (fast), "firefox" (better stealth), "camoufox" (best stealth)
            viewport: Browser window size (width, height)
            max_steps: Maximum steps per episode
            render_mode: "human" opens a visible browser window (for CAPTCHA solving)
            action_set: "basic", "desktop", "mobile", or ActionSpace instance
            profile_dir: Path to persist cookies/sessions between runs
            proxy: Proxy URL for residential IP (e.g. "http://user:pass@proxy.com:8080")
        """
        super().__init__()
        self.viewport = viewport
        self.max_steps = max_steps
        self.render_mode = render_mode
        self.reward_fn = reward_fn
        self._engine = engine

        if isinstance(action_set, str):
            self.actions = {"basic": BASIC, "desktop": DESKTOP, "mobile": MOBILE}[action_set]
        else:
            self.actions = action_set

        W, H = viewport
        # render_mode="human" opens a visible window — for watching the agent or solving CAPTCHAs
        self._browser = Browser(engine=engine,
                                headless=(render_mode != "human"),
                                viewport=viewport, profile_dir=profile_dir,
                                proxy=proxy)
        self._loop = asyncio.new_event_loop()
        self._launched = False
        self._step_count = 0
        self._task = ""
        self._last_screenshot = None
        self._cursor = np.array([W // 2, H // 2], dtype=np.int32)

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
            "loading": spaces.Discrete(2),
        })
        self.action_space = WebActionSpace(self.actions, W, H)

    def reset(self, *, seed=None, options=None) -> tuple[dict, dict]:
        super().reset(seed=seed, options=options)
        self._step_count = 0
        W, H = self.viewport
        self._cursor = np.array([W // 2, H // 2], dtype=np.int32)
        options = options or {}
        self._task = options.get("task", "")
        url = options.get("url", "about:blank")

        if not self._launched:
            self._run(self._browser.launch())
            self._launched = True

        self._run(self._browser.goto(url))
        self._run(asyncio.sleep(1.0))

        obs = self._observe()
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

        # Execute action
        try:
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

        # Observe
        obs = self._observe()
        info = {"action": name, "step": self._step_count,
                "task": self._task, "url": obs["url"]}

        # User's reward function
        reward = self.reward_fn(obs, action, info)

        terminated = name == "done"
        truncated = self._step_count >= self.max_steps

        return obs, reward, terminated, truncated, info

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
        try:
            loading = self._run(self._browser.page.evaluate("() => document.readyState")) != "complete"
        except Exception:
            loading = False

        W, H = self.viewport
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
            "loading": loading,
        }

    def _run(self, coro):
        return self._loop.run_until_complete(coro)
