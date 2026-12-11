"""
WebGyms Action Registry.

Two categories — same as how a human interacts with a browser:

    page.*      Actions on the webpage (click, type, scroll, etc.)
    browser.*   Actions on the browser chrome (tabs, history, cookies, etc.)
"""

from webgyms.actions.defs import ParamDef, ActionDef
from webgyms.actions.registry import ACTIONS, by_id, all_actions, NUM_ACTIONS, describe, get_action_info
from webgyms.actions.space import ActionSpace, ALL, DESKTOP, CHROME, MOBILE, BASIC

__all__ = [
    "ParamDef", "ActionDef",
    "ACTIONS", "by_id", "all_actions", "NUM_ACTIONS", "describe", "get_action_info",
    "ActionSpace", "ALL", "DESKTOP", "CHROME", "MOBILE", "BASIC",
]
