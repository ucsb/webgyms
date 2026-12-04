"""
Random agent — baseline for all WebGyms environments.

Samples random actions and prints rewards. Run this to verify
your setup works before training a real agent.

Usage:
    cd /Users/naveenmysore/Documents/projects/openagent/webgyms
    python examples/random_agent.py
"""

import sys
import time
import numpy as np

sys.path.insert(0, ".")
import webgyms


def run_episode(env_id: str, seed: int = 42, max_steps: int = 10):
    """Run one episode with random actions."""
    env = webgyms.make(env_id)
    obs, info = env.reset(seed=seed)

    print(f"\n{'='*60}")
    print(f"  {env_id}")
    print(f"  Task: {info.get('task', 'open-ended')}")
    print(f"  Difficulty: {info.get('difficulty', '?')}")
    print(f"  Screenshot: {obs['screenshot'].shape}")
    print(f"{'='*60}")

    total_reward = 0.0
    start = time.time()

    for step in range(max_steps):
        # Random action
        action_type = np.random.randint(0, env.unwrapped.action_space["type"].n)
        W, H = env.unwrapped.viewport
        action = {
            "type": action_type,
            "x": np.random.randint(0, W),
            "y": np.random.randint(0, H),
            "text": np.random.choice(["hello", "test", "Enter", "Tab", ""]),
        }

        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward

        action_name = env.unwrapped.ACTION_NAMES[action_type]
        status = "DONE" if terminated else ("TRUNC" if truncated else "")
        print(f"  Step {step+1:2d}  {action_name:6s}  "
              f"({action['x']:4d},{action['y']:4d})  "
              f"reward={reward:.1f}  total={total_reward:.1f}  {status}")

        if terminated or truncated:
            break

    elapsed = time.time() - start
    env.close()

    print(f"  ────────────────────────────────────────────")
    print(f"  Total reward: {total_reward:.1f}  "
          f"Steps: {step+1}  "
          f"Time: {elapsed:.1f}s  "
          f"({elapsed/(step+1)*1000:.0f}ms/step)")
    return total_reward


def main():
    print("WebGyms Random Agent Baseline")
    print("Sampling random actions across all task environments.\n")

    envs = ["WebClick-v0", "WebType-v0", "WebSearch-v0", "WebNav-v0"]
    results = {}

    for env_id in envs:
        rewards = []
        for episode in range(3):
            r = run_episode(env_id, seed=episode * 100, max_steps=8)
            rewards.append(r)
        results[env_id] = rewards

    # Summary
    print(f"\n{'='*60}")
    print(f"  SUMMARY — Random Agent Baseline")
    print(f"{'='*60}")
    print(f"  {'Environment':<16s}  {'Mean':>6s}  {'Max':>5s}  {'Episodes':>8s}")
    print(f"  {'─'*16}  {'─'*6}  {'─'*5}  {'─'*8}")
    for env_id, rewards in results.items():
        print(f"  {env_id:<16s}  {np.mean(rewards):6.2f}  {max(rewards):5.1f}  {len(rewards):>8d}")
    print(f"\n  A trained agent should beat these scores consistently.")
    print(f"  Random clicking has ~0% chance of hitting the right target.\n")


if __name__ == "__main__":
    main()
