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
from typing import Any, Optional

import gymnasium
import numpy as np
from gymnasium import spaces

from webgyms.browser import Browser
from webgyms.tasks.server import FixtureServer
from webgyms.tasks.generators import (
    Task, click_task, type_task, search_task, nav_task, curriculum,
)


class WebTaskEnv(gymnasium.Env):
    """
    Base task environment — like CartPole but for the browser.

    Observation: RGB screenshot.
    Actions: click(x,y), type(text), press(key), scroll, done.
    Reward: from the fixture's __webgyms_check() JS function.
    """

    metadata = {"render_modes": ["human", "rgb_array"]}

    # Action types
    CLICK = 0
    TYPE = 1
    PRESS = 2
    SCROLL = 3
    DONE = 4

    ACTION_NAMES = ["click", "type", "press", "scroll", "done"]
    PRESS_KEYS = ["Enter", "Tab", "Escape", "Backspace", "Delete",
                  "ArrowUp", "ArrowDown", "ArrowLeft", "ArrowRight"]

    def __init__(
        self,
        task_generator=None,
        difficulty: int = -1,
        viewport: tuple[int, int] = (1280, 800),
        max_steps: int = 20,
        render_mode: Optional[str] = None,
        obs_mode: str = "vision",  # "vision" (VLM) | "text" (LLM) | "both"
    ):
        super().__init__()
        self._task_gen = task_generator or click_task
        self._difficulty = difficulty
        self.viewport = viewport
        self.max_steps = max_steps
        self.render_mode = render_mode
        self.obs_mode = obs_mode

        W, H = viewport
        obs_dict = {"cursor": spaces.Box(0.0, 1.0, shape=(2,), dtype=np.float32)}
        if obs_mode in ("vision", "both"):
            obs_dict["screenshot"] = spaces.Box(0, 255, shape=(H, W, 3), dtype=np.uint8)
        if obs_mode in ("text", "both"):
            obs_dict["text"] = spaces.Text(max_length=4096)
            obs_dict["url"] = spaces.Text(max_length=2048)
        self.observation_space = spaces.Dict(obs_dict)

        self.action_space = spaces.Dict({
            "type": spaces.Discrete(5),
            "x": spaces.Box(0, W - 1, shape=(), dtype=np.int32),
            "y": spaces.Box(0, H - 1, shape=(), dtype=np.int32),
            "text": spaces.Text(max_length=500),
        })

        self._browser: Optional[Browser] = None
        self._server: Optional[FixtureServer] = None
        self._loop = asyncio.new_event_loop()
        self._task: Optional[Task] = None
        self._step_count = 0
        self._cursor = np.array([0.5, 0.5], dtype=np.float32)
        self._last_screenshot: Optional[np.ndarray] = None
        self._episode_count = 0

    def reset(self, *, seed=None, options=None) -> tuple[dict, dict]:
        super().reset(seed=seed, options=options)
        self._episode_count += 1
        self._step_count = 0
        self._cursor = np.array([0.5, 0.5], dtype=np.float32)

        # Generate a new task
        d = self._difficulty if self._difficulty >= 0 else (self._episode_count % 3)
        task_seed = (seed or 0) + self._episode_count
        self._task = self._task_gen(seed=task_seed, difficulty=d)

        # Launch browser + fixture server if needed
        if not self._server:
            self._server = FixtureServer()
        if not self._browser:
            self._browser = Browser(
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
        }
        return obs, info

    def step(self, action: dict) -> tuple[dict, float, bool, bool, dict]:
        self._step_count += 1
        action_type = int(action.get("type", self.CLICK))
        x = int(action.get("x", 0))
        y = int(action.get("y", 0))
        text = str(action.get("text", ""))

        # Execute action
        if action_type == self.CLICK:
            self._run(self._browser.click(x, y))
            W, H = self.viewport
            self._cursor = np.array([x / W, y / H], dtype=np.float32)
            self._run(asyncio.sleep(0.2))

        elif action_type == self.TYPE:
            self._run(self._browser.type_text(text))

        elif action_type == self.PRESS:
            key = text if text in self.PRESS_KEYS else "Enter"
            self._run(self._browser.press_key(key))
            self._run(asyncio.sleep(0.2))

        elif action_type == self.SCROLL:
            delta = int(text) if text.lstrip("-").isdigit() else 300
            self._run(self._browser.scroll(x, y, delta))

        elif action_type == self.DONE:
            pass

        # Compute reward from fixture
        reward = self._compute_reward()
        terminated = reward > 0.5 or action_type == self.DONE
        truncated = self._step_count >= self.max_steps

        obs = self._observe()
        info = {
            "action": self.ACTION_NAMES[action_type],
            "step": self._step_count,
            "reward": reward,
            "task": self._task.instruction if self._task else "",
        }

        return obs, reward, terminated, truncated, info

    def render(self) -> Optional[np.ndarray]:
        if self.render_mode == "rgb_array":
            return self._last_screenshot
        return None

    def close(self):
        if self._browser:
            self._run(self._browser.close())
            self._browser = None
        if self._server:
            self._server.close()
            self._server = None
        self._loop.close()

    def _observe(self) -> dict:
        obs = {"cursor": self._cursor.copy()}

        if self.obs_mode in ("vision", "both"):
            screenshot = self._run(self._browser.screenshot())
            self._last_screenshot = screenshot
            obs["screenshot"] = screenshot

        if self.obs_mode in ("text", "both"):
            # Text observation for regular LLMs — page text + structure
            text = self._run(self._browser.page.evaluate(
                "() => document.body.innerText.slice(0, 4000)"
            ))
            obs["text"] = text or ""
            obs["url"] = self._browser.url

        if self.obs_mode == "vision":
            self._last_screenshot = obs.get("screenshot")

        return obs

    def _compute_reward(self) -> float:
        """Run the fixture's success check — the ONLY DOM call we make."""
        if not self._task:
            return 0.0
        try:
            result = self._run(
                self._browser.page.evaluate(self._task.success_fn)
            )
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
