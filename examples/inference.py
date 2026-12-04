"""
Run a trained agent on web tasks.

Loads a policy and runs it on fixture or live environments,
printing observations and actions step by step.

Usage:
    cd /path/to/webgyms
    python examples/inference.py
    python examples/inference.py --env WebLive-v0 --site Google
    python examples/inference.py --env WebClick-v0 --render
"""

import argparse
import sys

sys.path.insert(0, ".")

import numpy as np
import webgyms


# ─────────────────────────────────────────────────
# Policy: replace with your trained model
# ─────────────────────────────────────────────────

class RandomPolicy:
    """Baseline random policy. Replace with your trained model."""

    def act(self, obs, info, env) -> dict:
        return env.action_space.sample()


class RuleBasedPolicy:
    """
    Simple rule-based policy that reads the text observation
    and picks the action matching the task instruction.
    Shows what a trained LLM should learn to do.
    """

    def act(self, obs, info, env) -> dict:
        text = obs.get("text", "")
        task = info.get("task", "").lower()
        actions = env.unwrapped.actions
        W, H = env.unwrapped.viewport

        # Parse elements from observation: "[x,y] [type] label"
        import re
        elements = []
        for line in text.split("\n"):
            m = re.match(r"\[(\d+),(\d+)\]\s+\[(\w+)\]\s+(.*)", line)
            if m:
                elements.append({
                    "x": int(m.group(1)), "y": int(m.group(2)),
                    "type": m.group(3), "label": m.group(4).strip().lower(),
                })
            # Also match input fields
            m2 = re.match(r"\[(\d+),(\d+)\]\s+<(input|textarea).*?>", line)
            if m2:
                elements.append({
                    "x": int(m2.group(1)), "y": int(m2.group(2)),
                    "type": "input", "label": line.lower(),
                })

        # Strategy: find an element that matches keywords in the task
        keywords = [w for w in re.findall(r"\w+", task) if len(w) > 2]

        for el in elements:
            if any(kw in el["label"] for kw in keywords):
                if el["type"] in ("button", "link"):
                    return {"type": actions["click"].id, "x": el["x"], "y": el["y"], "text": ""}
                elif el["type"] == "input":
                    # Extract text to type from task (after "type" or quotes)
                    quoted = re.findall(r"'([^']+)'", info.get("task", ""))
                    type_text = quoted[0] if quoted else "hello"
                    return {"type": actions["click"].id, "x": el["x"], "y": el["y"], "text": ""}

        # Fallback: random
        return env.action_space.sample()


# ─────────────────────────────────────────────────
# Inference loop
# ─────────────────────────────────────────────────

def run(args):
    env_kwargs = {"obs_mode": "text"}
    if args.render:
        env_kwargs["render_mode"] = "human"
    if args.env == "WebLive-v0":
        if args.site:
            env_kwargs["site"] = args.site

    env = webgyms.make(args.env, **env_kwargs)
    policy = RuleBasedPolicy() if args.policy == "rule" else RandomPolicy()

    print(f"Environment: {args.env}")
    print(f"Policy:      {args.policy}")
    print(f"Actions:     {env.unwrapped.actions.names}")
    print()

    for ep in range(args.episodes):
        obs, info = env.reset(seed=ep)
        print(f"{'─' * 60}")
        print(f"Episode {ep + 1}  Task: {info.get('task', '')}")
        print(f"URL: {obs.get('url', info.get('url', ''))}")
        print()

        # Show observation
        if args.show_obs:
            print("Observation:")
            for line in obs.get("text", "").split("\n")[:12]:
                print(f"  {line}")
            print("  ...")
            print()

        done = False
        step = 0
        total_reward = 0.0

        while not done:
            action = policy.act(obs, info, env)
            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            total_reward += reward
            step += 1

            aname = env.unwrapped.actions[action["type"]].name
            text_part = f' "{action["text"][:20]}"' if action.get("text") else ""
            m = "✓" if reward > 0 else "·"
            evidence = info.get("evidence", "")[:50]
            print(f"  {m} Step {step:2d}  {aname:<12s}({action['x']:4d},{action['y']:4d}{text_part})"
                  f"  r={reward:.1f}  {evidence}")

            if args.render:
                env.render()

        status = "PASS ✓" if total_reward > 0 else "FAIL"
        print(f"\n  → {status}  total_reward={total_reward:.1f}  steps={step}\n")

    env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run a web browsing agent")
    parser.add_argument("--env", default="WebClick-v0", help="Environment ID")
    parser.add_argument("--policy", default="random", choices=["random", "rule"], help="Policy type")
    parser.add_argument("--episodes", type=int, default=3, help="Number of episodes")
    parser.add_argument("--site", default=None, help="Site filter for WebLive-v0")
    parser.add_argument("--render", action="store_true", help="Render observations to stdout")
    parser.add_argument("--show-obs", action="store_true", help="Print observation at start")
    args = parser.parse_args()
    run(args)
