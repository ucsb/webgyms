"""
Random baseline — the simplest possible WebGyms agent.
Identical pattern to OpenAI Gym / Gymnasium.

Usage:
    cd /Users/naveenmysore/Documents/projects/openagent/webgyms
    python examples/random_baseline.py
"""

import sys
sys.path.insert(0, ".")
import webgyms

# ── Exactly like CartPole ──

env = webgyms.make("WebClick-v0", obs_mode="text", render_mode="human")
obs, info = env.reset()

print(f"Task: {info['task']}\n")

done = False
step = 0
while not done:
    action = env.action_space.sample()      # random action dict
    obs, reward, done, truncated, info = env.step(action)
    done = done or truncated
    step += 1

    aname = env.unwrapped.actions[action["type"]].name
    print(f"Step {step}: {aname}(x={action['x']}, y={action['y']}, text='{action['text'][:20]}')  reward={reward}")
    env.render()

    if reward > 0:
        print(f"\n*** Got reward: {reward} ***")

env.close()
print(f"\nDone. Total steps: {step}")
