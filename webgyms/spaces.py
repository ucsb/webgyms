"""
Custom Gymnasium spaces for WebGyms.

The default Text space samples random gibberish. WebActionSpace
samples realistic actions: real words for type, valid keys for press,
reasonable scroll deltas, and proper URLs.
"""

from __future__ import annotations

import numpy as np
from gymnasium import spaces
from webgyms.actions import ActionSpace


# Words an agent might type during exploration
SAMPLE_WORDS = [
    "hello", "test", "search", "click", "python", "penguin", "coffee",
    "news", "weather", "wikipedia", "google", "help", "login", "submit",
    "yes", "no", "cancel", "ok", "next", "back", "open", "close",
]

SAMPLE_KEYS = [
    "Enter", "Tab", "Escape", "Backspace", "ArrowDown", "ArrowUp",
    "ArrowLeft", "ArrowRight", "Delete",
]

SAMPLE_URLS = [
    "https://www.google.com", "https://en.wikipedia.org",
    "https://news.ycombinator.com", "https://duckduckgo.com",
    "https://github.com", "https://www.example.com",
]

SAMPLE_SCROLLS = ["-300", "-200", "-100", "100", "200", "300", "500"]


class WebActionSpace(spaces.Dict):
    """
    Action space that samples realistic browser actions.

    sample() returns:
        {"type": 0, "x": 640, "y": 400, "text": "penguin"}

    Not:
        {"type": 3, "x": 478, "y": 164, "text": "2GVMevrvrBY186z..."}
    """

    def __init__(self, actions: ActionSpace, width: int, height: int):
        self._actions = actions
        self._width = width
        self._height = height
        super().__init__({
            "type": spaces.Discrete(actions.n),
            "x": spaces.Discrete(width),
            "y": spaces.Discrete(height),
            "text": spaces.Text(min_length=0, max_length=500),
        })

    def sample(self, mask=None) -> dict:
        rng = self.np_random
        action_id = int(rng.integers(0, self._actions.n))
        action_def = self._actions[action_id]
        x = int(rng.integers(0, self._width))
        y = int(rng.integers(0, self._height))

        # Sample sensible text based on action type
        if action_def.name in ("type", "find_in_page"):
            text = rng.choice(SAMPLE_WORDS)
        elif action_def.name == "press":
            text = rng.choice(SAMPLE_KEYS)
        elif action_def.name in ("open_url", "goto", "navigate"):
            text = rng.choice(SAMPLE_URLS)
        elif action_def.name in ("scroll", "scroll_horizontal"):
            text = rng.choice(SAMPLE_SCROLLS)
        elif action_def.name in ("hotkey",):
            text = rng.choice(["ControlOrMeta+c", "ControlOrMeta+v", "ControlOrMeta+a", "ControlOrMeta+z"])
        elif action_def.name == "switch_tab":
            text = str(rng.integers(0, 5))
        elif action_def.name == "done":
            text = "task complete"
        else:
            text = ""

        return {"type": action_id, "x": x, "y": y, "text": text}
