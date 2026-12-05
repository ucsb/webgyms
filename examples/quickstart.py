"""Quickstart — run a random agent on WebGyms."""

import webgyms

env = webgyms.make("WebClick-v0", obs_mode="text")
obs, info = env.reset()

print(f"Task: {info['task']}")

done = False
while not done:
    action = env.action_space.sample()
    obs, reward, terminated, truncated, info = env.step(action)
    done = terminated or truncated

    if reward > 0:
        print(f"  Reward: {reward}")

env.close()
