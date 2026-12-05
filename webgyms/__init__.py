"""
WebGyms — Reinforcement learning environments for web browser tasks.

    import webgyms

    env = webgyms.make("WebClick-v0")
    obs, info = env.reset()

    done = False
    while not done:
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated

    env.close()
"""

__version__ = "0.1.0"

from webgyms.envs.registration import make
from webgyms.actions import ActionSpace, BASIC, DESKTOP, MOBILE, ALL, all_actions, describe

__all__ = ["make", "ActionSpace", "BASIC", "DESKTOP", "MOBILE", "ALL", "all_actions", "describe"]
