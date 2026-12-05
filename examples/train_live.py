"""
Train Qwen 0.5B on real websites (Google, Wikipedia).

The model sees real page observations and learns to click/type/navigate
from the reward signal. No fixtures — real Chromium on real sites.

Usage:
    cd /path/to/webgyms
    python examples/train_live.py
    python examples/train_live.py --site Wikipedia --episodes 20
"""

import argparse
import sys
import time
import json
import re

sys.path.insert(0, ".")

import torch
import torch.nn.functional as F
import numpy as np
from transformers import AutoTokenizer, AutoModelForCausalLM

import webgyms
from webgyms.schema import SYSTEM_PROMPT, action_schema_prompt, parse_action
from webgyms.actions import BASIC

DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"

SCHEMA = action_schema_prompt(BASIC)

def build_messages(obs, info):
    """Build chat messages for instruct models."""
    return [
        {"role": "system", "content": f"{SYSTEM_PROMPT}\n{SCHEMA}"},
        {"role": "user", "content": (
            f"Task: {info['task']}\n\n"
            f"Page:\n{obs['text'][:800]}"
        )},
    ]


def main(args):
    print(f"Device:   {DEVICE}")
    print(f"Model:    {args.model}")
    print(f"Site:     {args.site or 'all'}")
    print(f"Episodes: {args.episodes}")
    print(f"{'─' * 60}")

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, attn_implementation="eager").to(DEVICE)
    tokenizer.pad_token = tokenizer.eos_token
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    params = sum(p.numel() for p in model.parameters())
    print(f"Params:   {params:,}\n")

    env_kwargs = {"obs_mode": "text", "reward_mode": "rule"}
    if args.site:
        env_kwargs["site"] = args.site
    env = webgyms.make("WebLive-v0", **env_kwargs)

    rewards_history = []
    valid_json_count = 0
    start = time.time()

    for ep in range(args.episodes):
        obs, info = env.reset(seed=ep)
        task = info.get("task", "")
        site = info.get("site", "")
        before_url = obs["url"]

        # Show task
        print(f"ep={ep+1:3d}  [{site}] {task[:50]}")

        episode_reward = 0.0
        steps = 0
        done = False

        while not done and steps < args.max_steps:
            steps += 1
            messages = build_messages(obs, info)
            prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=768).to(DEVICE)
            input_len = inputs["input_ids"].shape[1]

            model.train()
            with torch.no_grad():
                outputs = model.generate(
                    **inputs, max_new_tokens=80, temperature=0.8,
                    do_sample=True, pad_token_id=tokenizer.eos_token_id,
                )

            generated_ids = outputs[0, input_len:]
            raw = tokenizer.decode(generated_ids, skip_special_tokens=True).strip()

            # Check if model produced valid JSON
            action = parse_action(raw, env.unwrapped.actions, env.unwrapped.viewport)
            action_name = env.unwrapped.actions[action["type"]].name
            is_valid = raw.startswith("{") and '"action"' in raw

            if is_valid:
                valid_json_count += 1

            # Execute
            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            episode_reward += reward

            # REINFORCE
            baseline = np.mean(rewards_history[-10:]) if rewards_history else 0.0
            advantage = reward - baseline

            if advantage != 0:
                logits = model(outputs).logits[0, input_len - 1:-1]
                log_probs = F.log_softmax(logits, dim=-1)
                token_log_probs = log_probs.gather(1, generated_ids.unsqueeze(1)).squeeze()
                loss = -advantage * token_log_probs.sum()
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            else:
                loss = torch.tensor(0.0)

            m = "✓" if reward > 0 else "·"
            json_tag = "JSON" if is_valid else "    "
            print(f"  {m} step={steps} {action_name:8s}({action['x']:4d},{action['y']:4d}) "
                  f"r={reward:.1f} {json_tag} {raw[:55]}")

        rewards_history.append(episode_reward)
        result = "PASS ✓" if episode_reward > 0 else "FAIL"
        print(f"  → {result}  reward={episode_reward:.2f}  url={obs['url'][:60]}\n")

    env.close()
    elapsed = time.time() - start

    total = len(rewards_history)
    successes = sum(1 for r in rewards_history if r > 0)

    print(f"{'=' * 60}")
    print(f"  RESULTS")
    print(f"{'=' * 60}")
    print(f"  Episodes:       {total}")
    print(f"  Success rate:   {successes}/{total} ({successes/total:.0%})")
    print(f"  Valid JSON:     {valid_json_count} outputs")
    print(f"  Mean reward:    {np.mean(rewards_history):.3f}")
    print(f"  Time:           {elapsed:.0f}s ({elapsed/total:.1f}s/ep)")
    print(f"  Device:         {DEVICE}")

    # Learning curve
    w = min(5, total)
    if total >= w:
        print(f"\n  Learning curve (window={w}):")
        for i in range(0, total - w + 1, w):
            chunk = rewards_history[i:i + w]
            rate = sum(1 for r in chunk if r > 0) / len(chunk)
            bar = "█" * int(rate * 20)
            print(f"    ep {i+1:3d}-{i+w:3d}: {rate:.0%} {bar}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    p.add_argument("--site", default=None)
    p.add_argument("--episodes", type=int, default=15)
    p.add_argument("--max-steps", type=int, default=5)
    p.add_argument("--lr", type=float, default=5e-5)
    main(p.parse_args())
