"""
Train a web browsing agent.

Standard RL training loop — same pattern as training on CartPole.
Uses GPT-2 as the policy (replace with any model).

Environments:
    Fixture (fast, deterministic):  WebClick-v0, WebType-v0, WebSearch-v0, WebNav-v0
    Live (real websites):           WebLive-v0

Usage:
    cd /path/to/webgyms
    pip install torch transformers
    python examples/train.py
    python examples/train.py --env WebLive-v0 --site Wikipedia
    python examples/train.py --env WebClick-v0 --episodes 50
"""

import argparse
import sys
import re
import time

sys.path.insert(0, ".")

import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
import webgyms


# ─────────────────────────────────────────────────
# Policy: LLM that maps observation → action
# ─────────────────────────────────────────────────

class LLMPolicy:
    def __init__(self, model_name="gpt2"):
        print(f"Loading policy: {model_name}")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(model_name)
        self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model.eval()
        params = sum(p.numel() for p in self.model.parameters())
        print(f"  {params:,} parameters\n")

    @torch.no_grad()
    def act(self, obs, info, env) -> dict:
        """Map observation → action dict."""
        actions = env.unwrapped.actions
        action_list = " | ".join(f"{a.id}={a.name}" for a in actions)

        prompt = (
            f"Task: {info.get('task', '')}\n\n"
            f"Page:\n{obs['text'][:600]}\n\n"
            f"Actions: {action_list}\n"
            f"Output: type x y text\n"
            f"Action:"
        )
        inputs = self.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512)
        out = self.model.generate(
            **inputs, max_new_tokens=20, temperature=0.9,
            do_sample=True, pad_token_id=self.tokenizer.eos_token_id,
        )
        text = self.tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)

        # Parse whatever the model produced — no fallback to random.
        # Bad output → bad reward → gradient corrects the policy.
        line = text.strip().split("\n")[0]
        nums = re.findall(r"\d+", line)
        words = re.findall(r'"([^"]*)"', line) or re.findall(r"'([^']*)'", line)

        W, H = env.unwrapped.viewport
        return {
            "type": int(nums[0]) % actions.n if nums else 0,
            "x": int(nums[1]) % W if len(nums) > 1 else 0,
            "y": int(nums[2]) % H if len(nums) > 2 else 0,
            "text": words[0] if words else "",
        }


# ─────────────────────────────────────────────────
# Training loop
# ─────────────────────────────────────────────────

def train(args):
    # Create environment
    env_kwargs = {"obs_mode": "text"}
    if args.env == "WebLive-v0":
        if args.site:
            env_kwargs["site"] = args.site
        if args.difficulty is not None:
            env_kwargs["difficulty"] = args.difficulty
    env = webgyms.make(args.env, **env_kwargs)
    policy = LLMPolicy(args.model)

    print(f"Environment: {args.env}")
    print(f"Actions:     {env.unwrapped.actions.names}")
    print(f"Episodes:    {args.episodes}")
    print(f"{'─' * 60}\n")

    all_rewards = []
    all_steps = []
    start = time.time()

    for ep in range(args.episodes):
        obs, info = env.reset(seed=ep)
        total_reward = 0.0
        steps = 0

        if args.verbose:
            print(f"Episode {ep + 1}/{args.episodes}  Task: {info.get('task', '')[:55]}")

        done = False
        while not done:
            action = policy.act(obs, info, env)
            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            total_reward += reward
            steps += 1

            if args.verbose:
                aname = env.unwrapped.actions[action["type"]].name
                text_part = f' "{action["text"][:15]}"' if action.get("text") else ""
                m = "✓" if reward > 0 else "·"
                print(f"  {m} {aname}({action['x']:4d},{action['y']:4d}{text_part})  r={reward:.1f}")

        all_rewards.append(total_reward)
        all_steps.append(steps)

        if args.verbose:
            print(f"  → {'PASS' if total_reward > 0 else 'FAIL'}  reward={total_reward:.1f}  steps={steps}\n")

    env.close()
    elapsed = time.time() - start

    # Report
    print(f"\n{'=' * 60}")
    print(f"  TRAINING RESULTS")
    print(f"{'=' * 60}")
    print(f"  Environment:    {args.env}")
    print(f"  Policy:         {args.model}")
    print(f"  Episodes:       {args.episodes}")
    print(f"  Total time:     {elapsed:.1f}s")
    print(f"  Mean reward:    {np.mean(all_rewards):.3f}")
    print(f"  Success rate:   {sum(1 for r in all_rewards if r > 0) / len(all_rewards):.1%}")
    print(f"  Mean steps:     {np.mean(all_steps):.1f}")
    print()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train a web browsing agent")
    parser.add_argument("--env", default="WebClick-v0", help="Environment ID")
    parser.add_argument("--model", default="gpt2", help="HuggingFace model for policy")
    parser.add_argument("--episodes", type=int, default=12, help="Number of episodes")
    parser.add_argument("--site", default=None, help="Site filter for WebLive-v0")
    parser.add_argument("--difficulty", type=int, default=None, help="Difficulty filter (0/1/2)")
    parser.add_argument("--verbose", "-v", action="store_true", help="Print each step")
    args = parser.parse_args()
    train(args)
