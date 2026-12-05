"""
WebLive-v0 — Real browser environment.

    env = webgyms.make("WebLive-v0")
    obs, info = env.reset(options={"url": "https://www.google.com", "task": "Search for penguins"})

    done = False
    while not done:
        action = env.action_space.sample()
        obs, reward, done, trunc, info = env.step(action)
        done = done or trunc

    env.close()

The agent gets a real Chromium browser. That's it.
Give it a URL and a task, or just a task and let the agent navigate.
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
from webgyms.rewards import EmbeddingReward, RuleReward

PRESS_KEYS = ["Enter", "Tab", "Escape", "Backspace", "Delete",
              "ArrowUp", "ArrowDown", "ArrowLeft", "ArrowRight"]


class WebLiveEnv(gymnasium.Env):
    """
    Real browser on real websites.

    reset(options={"url": "...", "task": "..."}) → opens the URL, returns observation.
    step(action) → executes in browser, returns obs/reward/done.

    If no URL given, starts on about:blank — the agent can navigate with open_url.
    If no task given, reward is always 0 (user computes their own).
    """

    metadata = {"render_modes": ["human", "rgb_array"]}

    def __init__(
        self,
        viewport: tuple[int, int] = (1280, 800),
        max_steps: int = 30,
        render_mode: Optional[str] = None,
        obs_mode: str = "all",
        action_set: str | ActionSpace = "basic",
        profile_dir: Optional[str] = None,
        reward_mode: str = "embedding",
    ):
        super().__init__()
        self.viewport = viewport
        self.max_steps = max_steps
        self.render_mode = render_mode
        self.obs_mode = obs_mode
        self.reward_mode = reward_mode

        if isinstance(action_set, str):
            self.actions = {"basic": BASIC, "desktop": DESKTOP, "mobile": MOBILE}[action_set]
        else:
            self.actions = action_set

        self._browser = Browser(headless=(render_mode != "human"),
                                viewport=viewport, profile_dir=profile_dir)
        self._loop = asyncio.new_event_loop()
        self._launched = False
        self._step_count = 0
        self._task = ""
        self._before_url = ""
        self._cursor = np.array([0.5, 0.5], dtype=np.float32)
        self._last_screenshot = None
        self._embedding_reward = None
        self._rule_reward = None

        W, H = viewport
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
        self.action_space = WebActionSpace(self.actions, W, H)

    def reset(self, *, seed=None, options=None) -> tuple[dict, dict]:
        super().reset(seed=seed, options=options)
        self._step_count = 0
        self._cursor = np.array([0.5, 0.5], dtype=np.float32)

        options = options or {}
        self._task = options.get("task", "")
        url = options.get("url", "about:blank")

        if not self._launched:
            self._run(self._browser.launch())
            self._launched = True

        self._run(self._browser.goto(url))
        self._run(asyncio.sleep(1.0))
        self._before_url = self._browser.url

        # Init reward
        self._embedding_reward = None
        self._rule_reward = None
        if self._task and self.reward_mode in ("embedding", "both"):
            self._embedding_reward = EmbeddingReward()
            self._embedding_reward.set_goal(self._task)
        if self.reward_mode in ("rule", "both"):
            self._rule_reward = RuleReward()

        obs = self._observe()

        if self._embedding_reward:
            self._embedding_reward.set_state(obs.get("text", ""))

        return obs, {"task": self._task, "url": self._browser.url}

    def step(self, action) -> tuple[dict, float, bool, bool, dict]:
        self._step_count += 1

        # Accept raw JSON string from model
        if isinstance(action, str):
            from webgyms.schema import parse_action
            action = parse_action(action, self.actions, self.viewport)

        action_id = int(action["type"])
        x = int(action.get("x", 0))
        y = int(action.get("y", 0))
        text = str(action.get("text", ""))
        action_def = self.actions[action_id]
        name = action_def.name
        W, H = self.viewport

        # Execute
        try:
            if name == "click":
                self._run(self._browser.click(x, y))
                self._cursor = np.array([x / W, y / H], dtype=np.float32)
                self._run(asyncio.sleep(0.3))
            elif name == "type":
                if text:
                    self._run(self._browser.type_text(text))
            elif name == "press":
                key = text if text in PRESS_KEYS else "Enter"
                self._run(self._browser.press_key(key))
                self._run(asyncio.sleep(0.3))
            elif name == "scroll":
                delta = int(text) if text.lstrip("-").isdigit() else 300
                self._run(self._browser.scroll(x, y, delta))
            elif name == "open_url":
                if text:
                    url = text if text.startswith("http") else f"https://{text}"
                    try:
                        self._run(self._browser.goto(url))
                    except Exception:
                        pass
            elif name == "go_back":
                self._run(self._browser.page.go_back())
            elif name == "go_forward":
                self._run(self._browser.page.go_forward())
            elif name == "refresh":
                self._run(self._browser.page.reload())
            elif name == "wait":
                self._run(asyncio.sleep(0.5))
            elif name in ("done", "noop"):
                pass
        except Exception:
            pass

        # Observe
        obs = self._observe()
        page_text = obs.get("text", "")

        # Reward
        reward = 0.0
        evidence = ""

        if self._embedding_reward:
            r, info = self._embedding_reward.step(page_text)
            reward += r
            evidence = f"sim={info['similarity']:.3f}"

        if self._rule_reward and self._task:
            # Simple URL check — did we navigate somewhere new?
            if self._browser.url != self._before_url:
                reward += 0.1
                evidence += " url_changed"

        if not (name == "done") and self._step_count < self.max_steps:
            reward -= 0.01  # time pressure

        terminated = name == "done"
        truncated = self._step_count >= self.max_steps

        return obs, reward, terminated, truncated, {
            "action": name,
            "step": self._step_count,
            "task": self._task,
            "url": self._browser.url,
            "evidence": evidence,
        }

    def render(self):
        if self.render_mode == "human":
            obs = self._observe()
            if "text" in obs:
                print(obs["text"][:2000])
        elif self.render_mode == "rgb_array":
            return self._last_screenshot

    def close(self):
        if self._launched:
            self._run(self._browser.close())
            self._launched = False
        self._loop.close()

    def _observe(self) -> dict:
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
                        'a, button, input, textarea, select, [role=button], [role=link], h1, h2, h3, label'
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
                        }
                    }
                    const body = document.body.innerText.trim().slice(0, 1000);
                    if (body) lines.push('---');
                    if (body) lines.push(body);
                    return lines.join('\\n');
                }"""))
            except Exception:
                obs["text"] = ""

        return obs

    def _run(self, coro):
        return self._loop.run_until_complete(coro)
