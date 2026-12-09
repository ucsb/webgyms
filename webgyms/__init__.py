"""
WebGyms — Reinforcement learning environments for web browser tasks.

    import webgyms

    env = webgyms.make("Web-v0")
    obs, info = env.reset(options={"url": "https://www.google.com", "task": "Search for penguins"})

    done = False
    while not done:
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated

    env.close()

Observation:
    obs["screenshot"]   # np.ndarray (H, W, 3) — raw pixels
    obs["html"]         # str — full page DOM source
    obs["url"]          # str — current page URL
"""

__version__ = "0.4.0"

from webgyms.envs.registration import make
from webgyms.vec import make_vec
from webgyms.actions import ActionSpace, BASIC, DESKTOP, MOBILE, ALL, all_actions, describe

__all__ = ["make", "ActionSpace", "BASIC", "DESKTOP", "MOBILE", "ALL", "all_actions", "describe"]
