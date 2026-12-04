"""WebGyms — Reinforcement learning environments for web browser tasks."""

__version__ = "0.1.0"

from webgyms.envs.browse import WebBrowseEnv
from webgyms.envs.demo import WebDemoEnv
from webgyms.envs.registration import make
from webgyms.trl_env import WebBrowseTask, WebSearchTask, WebFormTask

__all__ = [
    "make",
    "WebBrowseEnv",
    "WebDemoEnv",
    "WebBrowseTask",
    "WebSearchTask",
    "WebFormTask",
]
