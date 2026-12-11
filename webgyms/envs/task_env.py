"""
Task-based environments with built-in reward from fixtures.

Each environment serves a self-hosted HTML page, the agent interacts
via screenshot + pixel actions, and reward is computed from the page's
internal state via a single JS call.

Usage:
    env = webgyms.make("WebClick-v0")       # like CartPole-v1
    obs, info = env.reset()                  # randomized button position
    obs, reward, done, _, info = env.step({"type": 0, "x": 450, "y": 320})
    # reward = 1.0 if button was clicked, 0.0 otherwise
"""

from __future__ import annotations

import asyncio
import json
from typing import Any, Optional

import gymnasium
import numpy as np
from gymnasium import spaces

from webgyms.browser import Browser
from webgyms.actions import ActionSpace, BASIC, CHROME, DESKTOP, MOBILE
from webgyms.executor import execute_action
from webgyms.spaces import BrowserText, WebActionSpace
from webgyms.schema import parse_action, action_schema_prompt
from webgyms.states import EnvironmentState
from webgyms.tasks.server import FixtureServer
from webgyms.tasks.generators import (
    Task, click_task, type_task, search_task, nav_task, curriculum,
)


class WebTaskEnv(gymnasium.Env):
    """
    Base task environment — like CartPole but for the browser.

    Observation: screenshot (VLM) or page text (LLM).
    Actions: standardized from webgyms.actions registry.
    Reward: from the fixture's __webgyms_check() JS function.

    Action subsets:
        action_set="basic"   → click, type, press, scroll, open_url, done
        action_set="desktop" → all mouse + keyboard + scroll + browser + screen
        action_set="mobile"  → all touch + keyboard + scroll + browser + screen
        action_set=ActionSpace(names=["click", "type", "done"])  → custom
    """

    metadata = {"render_modes": ["human", "rgb_array"]}

    def __init__(
        self,
        task_generator=None,
        difficulty: int = -1,
        viewport: tuple[int, int] = (1280, 800),
        max_steps: int = 20,
        render_mode: Optional[str] = None,
        action_set: str | ActionSpace = "basic",
        engine: str = "chrome",
        upload_dir: Optional[str] = None,
        download_dir: Optional[str] = None,
        **kwargs,
    ):
        super().__init__()
        self._engine = engine
        self._upload_dir, self._download_dir = upload_dir, download_dir
        self._task_gen = task_generator or click_task
        self._difficulty = difficulty
        self.viewport = viewport
        self.max_steps = max_steps
        self.render_mode = render_mode

        if isinstance(action_set, str):
            self.actions = {"basic": BASIC, "chrome": CHROME, "desktop": DESKTOP, "mobile": MOBILE}[action_set]
        else:
            self.actions = action_set

        W, H = viewport
        self.schema_prompt = action_schema_prompt(self.actions)

        self.observation_space = spaces.Dict({
            "screenshot": spaces.Box(0, 255, shape=(H, W, 3), dtype=np.uint8),
            "html": BrowserText(max_length=500_000),
            "url": BrowserText(max_length=2048),
            "cursor": spaces.Box(low=np.array([0, 0]), high=np.array([W - 1, H - 1]), dtype=np.int32),
            "viewport": spaces.Box(low=np.array([1, 1]), high=np.array([W, H]), dtype=np.int32),
        })

        if self._engine == "chrome":
            self.observation_space["browser_state"] = BrowserText(max_length=500_000)
        self.action_space = WebActionSpace(self.actions, W, H)

        self._browser: Optional[Browser] = None
        self._server: Optional[FixtureServer] = None
        self._loop = asyncio.new_event_loop()
        self._state = EnvironmentState()
        self._task: Optional[Task] = None
        self._step_count = 0
        self._cursor = np.array([W // 2, H // 2], dtype=np.int32)
        self._last_screenshot: Optional[np.ndarray] = None
        self._episode_count = 0

    def reset(self, *, seed=None, options=None) -> tuple[dict, dict]:
        super().reset(seed=seed, options=options)
        self._state.send("reset")
        self._episode_count += 1
        self._step_count = 0
        W, H = self.viewport
        self._cursor = np.array([W // 2, H // 2], dtype=np.int32)

        # Generate a new task
        d = self._difficulty if self._difficulty >= 0 else (self._episode_count % 3)
        task_seed = (seed or 0) + self._episode_count
        self._task = self._task_gen(seed=task_seed, difficulty=d)

        # Launch browser + fixture server if needed
        if not self._server:
            self._server = FixtureServer()
        if self._browser and self._engine == "chrome":
            self._run(self._browser.close())
            self._browser = None
        if not self._browser:
            self._browser = Browser(
                engine=self._engine, upload_dir=self._upload_dir, download_dir=self._download_dir,
                headless=(self.render_mode != "human"),
                viewport=self.viewport,
            )
            self._run(self._browser.launch())

        # Serve the task page
        self._server.set_page(self._task.html)
        self._run(self._browser.goto(self._server.url))
        self._run(asyncio.sleep(0.3))

        obs = self._observe()
        info = {
            "task": self._task.instruction,
            "difficulty": self._task.difficulty,
            "env_id": self._task.env_id,
            "schema": self.schema_prompt,
        }
        return obs, info

    def step(self, action) -> tuple[dict, float, bool, bool, dict]:
        """
        Execute one step.

        Args:
            action: either
                - dict: {"type": int, "x": int, "y": int, "text": str}
                - str:  raw JSON from the model, e.g.
                        '{"action": "click", "params": {"x": 640, "y": 400}}'
                        The env parses it using the action schema.

        Returns:
            Standard Gymnasium (obs, reward, terminated, truncated, info) tuple.
        """
        self._state.send("step")
        self._step_count += 1

        # Accept raw model JSON string — env handles parsing
        if isinstance(action, str):
            action = parse_action(action, self.actions, self.viewport)

        action_id = int(action["type"])
        x = int(action.get("x", 0))
        y = int(action.get("y", 0))
        text = str(action.get("text", ""))
        name = self.actions[action_id].name

        extra = action

        # Execute via centralized dispatcher
        cursor_pos = self._run(execute_action(
            self._browser, name, x, y, text, extra=extra,
        ))
        if cursor_pos is not None:
            self._cursor = np.array(cursor_pos, dtype=np.int32)

        # Post-action timing
        if name in ("page.click", "page.press"):
            self._run(asyncio.sleep(0.2))
        elif name == "page.find":
            self._run(asyncio.sleep(0.3))
        elif name == "wait":
            pass  # executor handles the sleep

        # Compute reward from fixture
        reward = self._compute_reward()
        terminated = reward > 0.5 or name == "done"
        truncated = self._step_count >= self.max_steps

        if terminated or truncated:
            self._state.send("end_episode")

        obs = self._observe()
        info = {
            "action": name,
            "step": self._step_count,
            "task": self._task.instruction if self._task else "",
        }

        return obs, reward, terminated, truncated, info

    def render(self) -> Optional[np.ndarray]:
        if self.render_mode == "human":
            obs = self._observe()
            if "text" in obs:
                print(obs["text"][:2000])
            elif "screenshot" in obs:
                s = obs["screenshot"]
                print(f"[Screenshot {s.shape[1]}x{s.shape[0]}]")
            return None
        elif self.render_mode == "rgb_array":
            if self._last_screenshot is not None:
                return self._last_screenshot
            return self._run(self._browser.screenshot())
        return None

    def close(self):
        if EnvironmentState.closed in self._state.configuration:
            return
        self._state.send("close")
        if self._browser:
            self._run(self._browser.close())
            self._browser = None
        if self._server:
            self._server.close()
            self._server = None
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

        W, H = self.viewport
        return {
            **({"browser_state": json.dumps(self._run(self._browser.chrome_state()))} if self._engine == "chrome" else {}),
            "screenshot": screenshot,
            "html": html,
            "url": self._browser.url,
            "cursor": self._cursor.copy(),
            "viewport": np.array([W, H], dtype=np.int32),
        }

    def _compute_reward(self) -> float:
        """Run the fixture's success check — the ONLY DOM call we make."""
        if not self._task:
            return 0.0
        try:
            result = self._run(self._browser.evaluate(self._task.success_fn))
            return 1.0 if result else 0.0
        except Exception:
            return 0.0

    def _run(self, coro):
        return self._loop.run_until_complete(coro)


# -- Concrete environments --

class WebClickEnv(WebTaskEnv):
    """Click a target button. Like CartPole — simple, fast, well-defined reward."""
    def __init__(self, difficulty: int = -1, **kwargs):
        super().__init__(task_generator=click_task, difficulty=difficulty, max_steps=5, **kwargs)

class WebTypeEnv(WebTaskEnv):
    """Type text into form fields. Like FrozenLake — navigate to the right state."""
    def __init__(self, difficulty: int = -1, **kwargs):
        super().__init__(task_generator=type_task, difficulty=difficulty, max_steps=15, **kwargs)

class WebSearchEnv(WebTaskEnv):
    """Search and click results. Like MountainCar — multi-step to reach the goal."""
    def __init__(self, difficulty: int = -1, **kwargs):
        super().__init__(task_generator=search_task, difficulty=difficulty, max_steps=15, **kwargs)

class WebNavEnv(WebTaskEnv):
    """Navigate a multi-page site. Like LunarLander — shaped reward landscape."""
    def __init__(self, difficulty: int = -1, **kwargs):
        super().__init__(task_generator=nav_task, difficulty=difficulty, max_steps=10, **kwargs)
