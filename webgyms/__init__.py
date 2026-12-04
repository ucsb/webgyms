"""
WebGyms — Reinforcement learning environments for web browser tasks.

Environment groups (like Gymnasium's Classic Control, MuJoCo, Atari):

    Click Control        Simple targeting tasks (like CartPole)
    ├── WebClick-v0      Click a named button
    └── WebType-v0       Type text into form fields

    Navigation           Multi-step browsing (like MuJoCo locomotion)
    ├── WebNav-v0        Navigate a multi-page site
    └── WebSearch-v0     Search and find information

    Open-Ended           Live web, no built-in reward (like Montezuma's Revenge)
    ├── WebBrowse-v0     Any URL, any task
    └── WebDemo-v0       Human demonstration recording

    TRL Environments     Direct HuggingFace TRL integration
    ├── WebBrowseTask    Open-ended browser with tool calling
    ├── WebSearchTask    Search engine tasks
    └── WebFormTask      Form filling tasks

Supports both VLMs (screenshot observations) and text-only LLMs
(accessibility text observations).
"""

__version__ = "0.1.0"

from webgyms.actions import ActionSpace, ActionDef, BASIC, DESKTOP, MOBILE, ALL, all_actions, describe
from webgyms.envs.registration import make
from webgyms.envs.task_env import WebClickEnv, WebTypeEnv, WebSearchEnv, WebNavEnv
from webgyms.envs.browse import WebBrowseEnv
from webgyms.envs.demo import WebDemoEnv
from webgyms.trl_env import WebBrowseTask, WebSearchTask, WebFormTask

__all__ = [
    "make",
    # Click Control
    "WebClickEnv",
    "WebTypeEnv",
    # Navigation
    "WebSearchEnv",
    "WebNavEnv",
    # Open-Ended
    "WebBrowseEnv",
    "WebDemoEnv",
    # TRL
    "WebBrowseTask",
    "WebSearchTask",
    "WebFormTask",
]
