"""
WebGyms — Gymnasium-compatible browser environments for RL agents.

    import webgyms

    # Discover available actions
    for a in webgyms.get_action_info():
        print(f"{a['name']}: {a['description']}")

    # Create environment
    env = webgyms.make("Web-v0", reward_fn=my_reward)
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

Key functions:
    webgyms.make()              # create an environment
    webgyms.make_vec()          # create parallel environments
    webgyms.get_action_info()   # structured action descriptions for agents
    webgyms.describe()          # human-readable action summary
"""

__version__ = "0.6.0"

from webgyms.envs.registration import make
from webgyms.vec import make_vec
from webgyms.actions import ActionSpace, BASIC, DESKTOP, CHROME, MOBILE, ALL, all_actions, describe, get_action_info

__all__ = ["make", "make_vec", "ActionSpace", "BASIC", "DESKTOP", "CHROME", "MOBILE", "ALL",
           "all_actions", "describe", "get_action_info"]
