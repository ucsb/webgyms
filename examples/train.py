"""
Train a web browsing agent.

The model receives:
  1. Action schema (what format to output)
  2. Task instruction (what to do)
  3. Page observation (what's on screen)

The model outputs:
  {"thought": "...", "action": "click", "params": {"x": 640, "y": 400}}

env.step() parses the JSON and executes in the browser.
Bad format → noop → zero reward → gradient corrects the model.

Usage:
    python examples/train.py
    python examples/train.py --env WebLive-v0 --site Wikipedia -v
"""

import argparse
import sys
import time

sys.path.insert(0, ".")

import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
import webgyms
from webgyms.schema import SYSTEM_PROMPT


class LLMPolicy:
    """LLM policy. Outputs raw JSON string → env.step() handles the rest."""

    def __init__(self, model_name="gpt2"):
        print(f"Loading policy: {model_name}")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(model_name)
        self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model.eval()
        params = sum(p.numel() for p in self.model.parameters())
        print(f"  {params:,} parameters\n")

    @torch.no_grad()
    def act(self, obs, info) -> str:
        """
        Build prompt → generate → return raw JSON string.
        env.step() parses it. No action parsing here.

        Prompt structure (standardized for training):
            System: You are a browser agent...
            Schema: Output: {"thought":...} Actions: click{x,y} | type{text} | ...
            Task:   Click the Continue button
            Page:   [640,400] [button] Continue ...
        """
        prompt = (
            f"{SYSTEM_PROMPT}\n"
            f"{info['schema']}\n\n"
            f"Task: {info.get('task', '')}\n"
            f"Page:\n{obs['text'][:500]}\n"
        )

        inputs = self.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512)
        out = self.model.generate(
            **inputs, max_new_tokens=80, temperature=0.7,
            do_sample=True, pad_token_id=self.tokenizer.eos_token_id,
        )
        return self.tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)


def train(args):
    env_kwargs = {"obs_mode": "text"}
    if args.env == "WebLive-v0" and args.site:
        env_kwargs["site"] = args.site

    env = webgyms.make(args.env, **env_kwargs)
    policy = LLMPolicy(args.model)

    print(f"Environment: {args.env}")
    print(f"Actions:     {env.unwrapped.actions.names}")
    print(f"Episodes:    {args.episodes}")
    print(f"{'─' * 60}\n")

    all_rewards = []
    start = time.time()

    for ep in range(args.episodes):
        obs, info = env.reset(seed=ep)
        total_reward = 0.0
        steps = 0

        if args.verbose:
            print(f"Episode {ep + 1}/{args.episodes}  Task: {info.get('task', '')[:55]}")

        done = False
        while not done:
            # Policy outputs raw JSON → env.step() parses and executes
            raw_json = policy.act(obs, info)
            obs, reward, terminated, truncated, info = env.step(raw_json)
            done = terminated or truncated
            total_reward += reward
            steps += 1

            if args.verbose:
                action_name = info.get("action", "?")
                m = "✓" if reward > 0 else "·"
                print(f"  {m} {action_name:12s}  r={reward:.2f}  raw={raw_json.strip()[:60]}")

        all_rewards.append(total_reward)
        if args.verbose:
            print(f"  → {'PASS' if total_reward > 0 else 'FAIL'}  reward={total_reward:.2f}  steps={steps}\n")

    env.close()
    elapsed = time.time() - start

    print(f"\n{'=' * 60}")
    print(f"  RESULTS ({args.model})")
    print(f"{'=' * 60}")
    print(f"  Episodes:       {args.episodes}")
    print(f"  Mean reward:    {np.mean(all_rewards):.3f}")
    print(f"  Success rate:   {sum(1 for r in all_rewards if r > 0) / len(all_rewards):.1%}")
    print(f"  Time:           {elapsed:.1f}s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--env", default="WebClick-v0")
    parser.add_argument("--model", default="gpt2")
    parser.add_argument("--episodes", type=int, default=12)
    parser.add_argument("--site", default=None)
    parser.add_argument("-v", "--verbose", action="store_true")
    train(parser.parse_args())
