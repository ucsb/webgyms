"""WebDemo-v0 — Human demonstration recording environment."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Optional

import numpy as np

from webgyms.envs.browse import WebBrowseEnv


class Transition:
    """One (before, action, after) tuple."""
    __slots__ = ("timestamp", "before", "action", "after", "intent")

    def __init__(self, before: np.ndarray, action: dict, after: np.ndarray, intent: str = ""):
        self.timestamp = time.time()
        self.before = before
        self.action = action
        self.after = after
        self.intent = intent

    def to_dict(self) -> dict:
        return {
            "timestamp": self.timestamp,
            "action": self.action,
            "intent": self.intent,
            "before_shape": list(self.before.shape),
            "after_shape": list(self.after.shape),
        }


class WebDemoEnv(WebBrowseEnv):
    """
    Records human demonstrations as (screenshot, action, screenshot) pairs.

    Usage:
        env = webgyms.make("WebDemo-v0")
        env.reset(task="Search for cats on Google")
        env.start_recording()

        # Human demonstrates via env.step() calls
        env.step({"type": 4, "text": "https://google.com"})     # open
        env.step({"type": 0, "x": 450, "y": 320})                # click search
        env.step({"type": 1, "text": "cats"})                    # type
        env.step({"type": 2, "text": "Enter"})                   # press enter
        env.step({"type": 6, "text": "Search results visible"})  # done

        env.save_demonstration("demos/search_cats.jsonl")
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._recording = False
        self._transitions: list[Transition] = []
        self._before_screenshot: Optional[np.ndarray] = None

    def start_recording(self):
        """Begin capturing (before, action, after) transitions."""
        self._recording = True
        self._transitions = []
        self._before_screenshot = self._last_screenshot
        # Also start Playwright tracing for full browser trace
        self._run(self._browser.start_tracing(screenshots=True))

    def stop_recording(self):
        self._recording = False

    def step(self, action: dict):
        before = self._last_screenshot.copy() if self._last_screenshot is not None else None

        obs, reward, terminated, truncated, info = super().step(action)

        if self._recording and before is not None:
            self._transitions.append(
                Transition(
                    before=before,
                    action={
                        "type": self.ACTION_NAMES[int(action.get("type", 0))],
                        "x": int(action.get("x", 0)),
                        "y": int(action.get("y", 0)),
                        "text": str(action.get("text", "")),
                    },
                    after=obs["screenshot"],
                    intent=self._task,
                )
            )

        return obs, reward, terminated, truncated, info

    def save_demonstration(self, path: str, save_images: bool = True):
        """Save recorded transitions to JSONL + PNG files."""
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)

        img_dir = out.with_suffix("") / "frames"
        if save_images:
            img_dir.mkdir(parents=True, exist_ok=True)

        with open(out, "w") as f:
            for i, t in enumerate(self._transitions):
                record = {
                    "step": i,
                    "task": self._task,
                    **t.to_dict(),
                }
                if save_images:
                    from PIL import Image
                    before_path = img_dir / f"{i:04d}_before.png"
                    after_path = img_dir / f"{i:04d}_after.png"
                    Image.fromarray(t.before).save(before_path)
                    Image.fromarray(t.after).save(after_path)
                    record["before_image"] = str(before_path)
                    record["after_image"] = str(after_path)

                f.write(json.dumps(record) + "\n")

        return len(self._transitions)

    def save_trace(self, path: str):
        """Save the Playwright trace (viewable with `playwright show-trace`)."""
        self._run(self._browser.stop_tracing(path))

    @property
    def transitions(self) -> list[Transition]:
        return list(self._transitions)

    @property
    def num_recorded(self) -> int:
        return len(self._transitions)
