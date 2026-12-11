"""
ActionSpace — indexable, iterable, filterable action set.

    from webgyms.actions.space import ActionSpace, ALL, BASIC

    actions = ActionSpace(names=["page.click", "page.type", "done"])
    actions[0]            # → ActionDef(page.click)
    actions["page.type"]  # → ActionDef(page.type)
    len(actions)          # → 3
"""

from __future__ import annotations

import numpy as np

from webgyms.actions.defs import ActionDef
from webgyms.actions.registry import CHROME_NATIVE, all_actions


class ActionSpace:
    """
    Manages the action set.

        actions = ActionSpace()
        actions[0]                       # → ActionDef(page.click)
        actions["page.type"]             # → ActionDef(page.type)
        actions.page                     # → [page.click, page.type, ...]
        actions.browser                  # → [browser.back, browser.goto, ...]
        len(actions)                     # → total count
    """

    def __init__(self, names: list[str] | None = None, categories: list[str] | None = None):
        pool = all_actions()
        if names:
            pool = [a for a in pool if a.name in names]
        if categories:
            pool = [a for a in pool if a.category in categories]
        self._actions = []
        self._by_name: dict[str, ActionDef] = {}
        for i, a in enumerate(pool):
            reindexed = ActionDef(id=i, name=a.name, category=a.category,
                                  params=a.params, description=a.description)
            self._actions.append(reindexed)
            self._by_name[a.name] = reindexed

    def __getitem__(self, key) -> ActionDef:
        if isinstance(key, (int, np.integer)):
            return self._actions[int(key)]
        if isinstance(key, str):
            return self._by_name[key]
        raise KeyError(f"Unknown action: {key}")

    def __len__(self) -> int:
        return len(self._actions)

    def __iter__(self):
        return iter(self._actions)

    def __contains__(self, key) -> bool:
        if isinstance(key, (int, np.integer)):
            return 0 <= int(key) < len(self._actions)
        if isinstance(key, str):
            return key in self._by_name
        return False

    def __repr__(self) -> str:
        return f"ActionSpace({len(self._actions)} actions)"

    @property
    def names(self) -> list[str]:
        return [a.name for a in self._actions]

    @property
    def n(self) -> int:
        return len(self._actions)

    @property
    def page(self) -> list[ActionDef]:
        return [a for a in self._actions if a.category == "page"]

    @property
    def browser(self) -> list[ActionDef]:
        return [a for a in self._actions if a.category == "browser"]


# ── Presets ──
ALL = ActionSpace()
# Preserve legacy preset IDs for explicitly selected engines.
DESKTOP = ActionSpace(names=[a.name for a in ALL if a.name not in CHROME_NATIVE - {"browser.bookmark"}
                             and a.name not in {"page.redo", "page.upload"}])
MOBILE = ActionSpace(names=DESKTOP.names)
CHROME = ActionSpace(names=[a.name for a in ALL if not a.name.startswith(
    ("page.tap", "page.double_tap", "page.long_press", "page.swipe", "page.pinch",
     "browser.set_cookie", "browser.delete_cookie", "browser.clear_cookies", "browser.set_local_storage",
     "browser.set_session_storage", "browser.clear_storage"))])
BASIC = ActionSpace(names=["page.click", "page.type", "page.press", "page.scroll",
                           "browser.goto", "done"])
