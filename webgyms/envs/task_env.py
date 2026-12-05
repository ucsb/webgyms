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
from webgyms.actions import ActionSpace, BASIC, DESKTOP, MOBILE
from webgyms.spaces import WebActionSpace
from webgyms.schema import parse_action, action_schema_prompt
from webgyms.tasks.server import FixtureServer
from webgyms.tasks.generators import (
    Task, click_task, type_task, search_task, nav_task, curriculum,
)

PRESS_KEYS = ["Enter", "Tab", "Escape", "Backspace", "Delete",
              "ArrowUp", "ArrowDown", "ArrowLeft", "ArrowRight"]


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
        obs_mode: str = "vision",  # "vision" (VLM) | "text" (LLM) | "both"
        action_set: str | ActionSpace = "basic",  # "basic" | "desktop" | "mobile" | ActionSpace
    ):
        super().__init__()
        self._task_gen = task_generator or click_task
        self._difficulty = difficulty
        self.viewport = viewport
        self.max_steps = max_steps
        self.render_mode = render_mode
        self.obs_mode = obs_mode

        # Standardized action set from registry
        if isinstance(action_set, str):
            self.actions = {"basic": BASIC, "desktop": DESKTOP, "mobile": MOBILE}[action_set]
        else:
            self.actions = action_set

        W, H = viewport
        # Schema prompt — given to the model so it knows the output format
        self.schema_prompt = action_schema_prompt(self.actions)

        # Observation includes everything — researchers pick what they need
        obs_dict = {
            "cursor": spaces.Box(0.0, 1.0, shape=(2,), dtype=np.float32),
            "url": spaces.Text(max_length=2048),
        }
        if obs_mode in ("vision", "all"):
            obs_dict["screenshot"] = spaces.Box(0, 255, shape=(H, W, 3), dtype=np.uint8)
        if obs_mode in ("text", "all"):
            obs_dict["text"] = spaces.Text(max_length=8192)
        if obs_mode in ("html", "all"):
            obs_dict["html"] = spaces.Text(max_length=100_000)
        self.observation_space = spaces.Dict(obs_dict)

        # Action: {"type": int, "x": int, "y": int, "text": str}
        #   type indexes into self.actions[i]
        #   x, y: pixel coordinates (for spatial actions)
        #   text: content for text actions
        self.action_space = WebActionSpace(self.actions, W, H)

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
        self._step_count += 1

        # Accept raw model JSON string — env handles parsing
        if isinstance(action, str):
            action = parse_action(action, self.actions, self.viewport)

        action_id = int(action["type"])
        x = int(action.get("x", 0))
        y = int(action.get("y", 0))
        text = str(action.get("text", ""))
        action_def = self.actions[action_id]
        name = action_def.name
        W, H = self.viewport

        # Execute action — the env handles all dispatch, not the policy
        if name == "click":
            self._run(self._browser.click(x, y))
            self._cursor = np.array([x / W, y / H], dtype=np.float32)
            self._run(asyncio.sleep(0.2))
        elif name == "double_click":
            self._run(self._browser.page.mouse.dblclick(x, y))
            self._cursor = np.array([x / W, y / H], dtype=np.float32)
        elif name == "right_click":
            self._run(self._browser.page.mouse.click(x, y, button="right"))
            self._cursor = np.array([x / W, y / H], dtype=np.float32)
        elif name == "mouse_move":
            self._run(self._browser.page.mouse.move(x, y))
            self._cursor = np.array([x / W, y / H], dtype=np.float32)
        elif name == "drag":
            to_x, to_y = int(action.get("to_x", x)), int(action.get("to_y", y))
            self._run(self._browser.page.mouse.move(x, y))
            self._run(self._browser.page.mouse.down())
            self._run(self._browser.page.mouse.move(to_x, to_y, steps=10))
            self._run(self._browser.page.mouse.up())
            self._cursor = np.array([to_x / W, to_y / H], dtype=np.float32)
        elif name == "type":
            if text:
                self._run(self._browser.type_text(text))
        elif name == "press":
            key = text if text in PRESS_KEYS else "Enter"
            self._run(self._browser.press_key(key))
            self._run(asyncio.sleep(0.2))
        elif name == "hotkey":
            if text:
                self._run(self._browser.press_key(text))
        elif name == "clear":
            self._run(self._browser.select_all_and_replace(""))
        elif name == "select_all":
            self._run(self._browser.press_key("ControlOrMeta+a"))
        elif name == "copy":
            self._run(self._browser.press_key("ControlOrMeta+c"))
        elif name == "paste":
            self._run(self._browser.press_key("ControlOrMeta+v"))
        elif name == "cut":
            self._run(self._browser.press_key("ControlOrMeta+x"))
        elif name == "undo":
            self._run(self._browser.press_key("ControlOrMeta+z"))
        elif name == "scroll":
            delta = int(text) if text.lstrip("-").isdigit() else 300
            self._run(self._browser.scroll(x, y, delta))
        elif name == "scroll_horizontal":
            delta = int(text) if text.lstrip("-").isdigit() else 300
            self._run(self._browser.page.mouse.move(x, y))
            self._run(self._browser.page.mouse.wheel(delta, 0))
        elif name in ("tap", "swipe_up", "swipe_down", "swipe_left", "swipe_right"):
            # Touch actions map to mouse equivalents in desktop Chromium
            self._run(self._browser.click(x, y))
            self._cursor = np.array([x / W, y / H], dtype=np.float32)
        elif name == "go_back":
            self._run(self._browser.page.go_back())
        elif name == "go_forward":
            self._run(self._browser.page.go_forward())
        elif name == "refresh":
            self._run(self._browser.page.reload())
        elif name == "open_url":
            if text:
                url = text if text.startswith("http") else f"https://{text}"
                try:
                    self._run(self._browser.goto(url))
                except Exception:
                    pass  # invalid URL — no-op
        elif name == "new_tab":
            self._run(self._browser._context.new_page())
        elif name == "find_in_page":
            self._run(self._browser.press_key("ControlOrMeta+f"))
            if text:
                self._run(asyncio.sleep(0.3))
                self._run(self._browser.type_text(text))
        elif name == "wait":
            self._run(asyncio.sleep(0.5))
        elif name == "done":
            pass
        elif name == "noop":
            pass

        # Compute reward from fixture
        reward = self._compute_reward()
        terminated = reward > 0.5 or name == "done"
        truncated = self._step_count >= self.max_steps

        obs = self._observe()
        info = {
            "action": name,
            "step": self._step_count,
            "task": self._task.instruction if self._task else "",
        }

        return obs, reward, terminated, truncated, info

    def render(self) -> Optional[np.ndarray]:
        """
        Render the environment.

        render_mode="human"     → prints text obs to stdout (like Gym's text rendering)
        render_mode="rgb_array" → returns screenshot as numpy array
        """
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
        if self._browser:
            self._run(self._browser.close())
            self._browser = None
        if self._server:
            self._server.close()
            self._server = None
        self._loop.close()

    def _observe(self) -> dict:
        """
        Return the full browser state. Researchers pick what they need.

        obs_mode controls which fields are populated:
            "text"       → text + url + cursor
            "html"       → html + url + cursor
            "vision"     → screenshot + url + cursor
            "all"        → everything
        """
        obs = {
            "cursor": self._cursor.copy(),
            "url": self._browser.url,
        }

        if self.obs_mode in ("vision", "all"):
            try:
                screenshot = self._run(self._browser.screenshot())
                self._last_screenshot = screenshot
                obs["screenshot"] = screenshot
            except Exception:
                pass

        if self.obs_mode in ("html", "all"):
            try:
                obs["html"] = self._run(self._browser.page.content())[:100_000]
            except Exception:
                obs["html"] = ""

        if self.obs_mode in ("text", "all"):
            try:
                obs["text"] = self._run(self._browser.page.evaluate("""() => {
                    const lines = [];
                    const title = document.title;
                    if (title) lines.push('Title: ' + title);
                    const els = document.querySelectorAll(
                        'a, button, input, textarea, select, [role=button], [role=link], h1, h2, h3, label, nav a'
                    );
                    const W = innerWidth, H = innerHeight;
                    for (const el of els) {
                        const rect = el.getBoundingClientRect();
                        if (rect.width === 0 || rect.height === 0) continue;
                        const x = Math.round(rect.left + rect.width/2);
                        const y = Math.round(rect.top + rect.height/2);
                        if (x < 0 || y < 0 || x > W || y > H) continue;
                        const tag = el.tagName.toLowerCase();
                        const text = (el.textContent || '').trim().slice(0, 80);
                        const type = el.type || '';
                        const value = el.value || '';
                        const placeholder = el.placeholder || '';
                        const name = el.name || el.id || '';
                        const focused = el === document.activeElement ? ' [FOCUSED]' : '';
                        if (tag === 'input' || tag === 'textarea') {
                            lines.push('[' + x + ',' + y + '] <' + tag + ' name="' + name + '"' +
                                (type ? ' type="'+type+'"' : '') +
                                (placeholder ? ' placeholder="'+placeholder+'"' : '') +
                                (value ? ' value="'+value+'"' : '') + '>' + focused);
                        } else if (tag === 'button' || el.getAttribute('role') === 'button') {
                            lines.push('[' + x + ',' + y + '] [button] ' + text);
                        } else if (tag === 'a' || el.getAttribute('role') === 'link') {
                            lines.push('[' + x + ',' + y + '] [link] ' + text);
                        } else if (tag.startsWith('h')) {
                            lines.push('[' + x + ',' + y + '] [' + tag + '] ' + text);
                        } else if (tag === 'label') {
                            lines.push('[' + x + ',' + y + '] [label] ' + text);
                        } else if (tag === 'select') {
                            const selected = el.options[el.selectedIndex]?.text || '';
                            lines.push('[' + x + ',' + y + '] <select name="' + name + '"> ' + selected + focused);
                        }
                    }
                    const body = document.body.innerText.trim().slice(0, 1000);
                    if (body) lines.push('---');
                    if (body) lines.push(body);
                    return lines.join('\\n');
                }""")) or ""
            except Exception:
                obs["text"] = ""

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
