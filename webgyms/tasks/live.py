"""
Live web task loader.

Loads tasks from live_tasks.json, substitutes {word}/{query}/{name} etc.
at runtime with random vocabulary, and provides verification logic.
"""

from __future__ import annotations

import json
import random
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Optional
from urllib.parse import urlsplit


TASKS_FILE = Path(__file__).parent / "live_tasks.json"


@dataclass
class LiveTask:
    """A concrete task instance with URL, instruction, and verification."""
    site_name: str
    url: str
    instruction: str
    verify: dict
    difficulty: int
    actions_needed: list[str]
    substitutions: dict[str, str]  # what was filled in: {"word": "penguin", ...}


class LiveTaskLoader:
    """
    Loads and samples tasks from the JSON task file.

        loader = LiveTaskLoader()
        task = loader.sample(seed=42)
        task = loader.sample(site="Google", difficulty=0)
        tasks = loader.curriculum(n=100)
    """

    def __init__(self, path: str | Path = TASKS_FILE):
        with open(path) as f:
            data = json.load(f)
        self.vocabulary = data["vocabulary"]
        self.sites = data["sites"]
        self._all_tasks = []
        for site in self.sites:
            for task in site["tasks"]:
                self._all_tasks.append((site, task))

    @property
    def site_names(self) -> list[str]:
        return [s["name"] for s in self.sites]

    @property
    def num_tasks(self) -> int:
        return len(self._all_tasks)

    def sample(
        self,
        seed: Optional[int] = None,
        site: Optional[str] = None,
        difficulty: Optional[int] = None,
    ) -> LiveTask:
        """Sample a random task, optionally filtered by site or difficulty."""
        rng = random.Random(seed)

        pool = self._all_tasks
        if site:
            pool = [(s, t) for s, t in pool if s["name"].lower() == site.lower()]
        if difficulty is not None:
            pool = [(s, t) for s, t in pool if t["difficulty"] == difficulty]
        if not pool:
            pool = self._all_tasks

        site_data, task_data = rng.choice(pool)

        # Substitute placeholders with random vocabulary
        subs = {}
        instruction = task_data["instruction"]
        verify = json.loads(json.dumps(task_data["verify"]))  # deep copy

        for placeholder in re.findall(r'\{(\w+)\}', instruction):
            if placeholder in self.vocabulary and placeholder not in subs:
                subs[placeholder] = rng.choice(self.vocabulary[placeholder])

        for key, value in subs.items():
            instruction = instruction.replace(f"{{{key}}}", value)
            if "value" in verify and isinstance(verify["value"], str):
                verify["value"] = verify["value"].replace(f"{{{key}}}", value)

        return LiveTask(
            site_name=site_data["name"],
            url=site_data["url"],
            instruction=instruction,
            verify=verify,
            difficulty=task_data["difficulty"],
            actions_needed=task_data["actions_needed"],
            substitutions=subs,
        )

    def curriculum(
        self,
        n: int = 100,
        seed: int = 42,
        difficulty: Optional[int] = None,
        sites: Optional[list[str]] = None,
    ) -> list[LiveTask]:
        """Generate a balanced curriculum of n tasks."""
        tasks = []
        for i in range(n):
            site = None
            if sites:
                site = sites[i % len(sites)]
            tasks.append(self.sample(seed=seed + i, site=site, difficulty=difficulty))
        return tasks

    def verify_task(self, task: LiveTask, before_url: str, after_url: str,
                    page_text: str = "", field_values: dict = {}) -> tuple[float, str]:
        """
        Check if a task was completed based on before/after state.

        Returns (reward, evidence).
        """
        v = task.verify
        vtype = v.get("type", "")
        expected = v.get("value", "")

        if vtype == "url_changed":
            if after_url != before_url:
                return 1.0, f"URL changed: {_host(before_url)} → {_host(after_url)}"
            return 0.0, "URL did not change"

        elif vtype == "url_contains":
            if expected.lower() in after_url.lower():
                return 1.0, f"URL contains '{expected}'"
            return 0.0, f"URL does not contain '{expected}': {after_url[:100]}"

        elif vtype == "text_visible":
            if expected.lower() in page_text.lower():
                return 1.0, f"Text '{expected}' found on page"
            return 0.0, f"Text '{expected}' not found on page"

        elif vtype == "field_contains":
            for field_name, field_val in field_values.items():
                if expected.lower() in field_val.lower():
                    return 1.0, f"Field '{field_name}' contains '{expected}'"
            # Also check page text as fallback
            if expected.lower() in page_text.lower():
                return 0.5, f"Text '{expected}' visible but field verification unavailable"
            return 0.0, f"'{expected}' not found in any field"

        elif vtype == "element_state":
            # Requires JS check — return partial for now
            return 0.0, "Element state check requires JS evaluation"

        return 0.0, f"Unknown verify type: {vtype}"


def _host(url: str) -> str:
    return urlsplit(url).hostname or url[:50]
