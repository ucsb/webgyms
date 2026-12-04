"""
Train a browser agent on Mac GPU (MPS).

End-to-end: GPT-2 learns to click buttons from reward signal.

The loop:
  1. env.reset() → page with a button at random position
  2. Model sees: "[640,400] [button] Submit" in the prompt
  3. Model outputs: {"action":"click","params":{"x":640,"y":400}}
  4. env.step() → clicks there → reward 1.0 if hit, 0.0 if miss
  5. REINFORCE gradient: good actions get reinforced

Usage:
    cd /path/to/webgyms
    python examples/train_local.py
"""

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


# ── Config ──
MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"  # small instruct model that outputs JSON
ENV_ID = "WebClick-v0"
EPISODES = 30
LR = 5e-5
MAX_GEN_TOKENS = 60
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"


FEW_SHOT = (
    'Task: Click the "Submit" button\n'
    'Page:\n[500,300] [button] Submit\n'
    '{"thought":"Submit button at 500,300","action":"click","params":{"x":500,"y":300}}\n\n'
    'Task: Type hello into the search box\n'
    'Page:\n[400,200] <input name="q" placeholder="Search">\n'
    '{"thought":"Search box at 400,200, click then type","action":"click","params":{"x":400,"y":200}}\n\n'
)


def build_prompt(obs, info):
    """Standard prompt: system + schema + few-shot + task + page."""
    return (
        f"{SYSTEM_PROMPT}\n"
        f"{info['schema']}\n\n"
        f"{FEW_SHOT}"
        f"Task: {info['task']}\n"
        f"Page:\n{obs['text'][:400]}\n"
    )


def main():
    print(f"Device: {DEVICE}")
    print(f"Model:  {MODEL_NAME}")
    print(f"Env:    {ENV_ID}")
    print(f"{'─' * 50}")

    # ── Load model ──
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, attn_implementation="eager").to(DEVICE)
    tokenizer.pad_token = tokenizer.eos_token
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
    params = sum(p.numel() for p in model.parameters())
    print(f"Parameters: {params:,}")

    # ── Environment ──
    env = webgyms.make(ENV_ID, obs_mode="text")

    rewards_history = []
    start = time.time()

    for ep in range(EPISODES):
        model.eval()
        obs, info = env.reset(seed=ep)
        prompt = build_prompt(obs, info)

        # ── Generate action (with grad tracking) ──
        inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512).to(DEVICE)
        input_len = inputs["input_ids"].shape[1]

        model.train()
        outputs = model.generate(
            **inputs,
            max_new_tokens=MAX_GEN_TOKENS,
            temperature=0.8,
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id,
            return_dict_in_generate=True,
            output_scores=True,
        )

        generated_ids = outputs.sequences[0, input_len:]
        raw_text = tokenizer.decode(generated_ids, skip_special_tokens=True)

        # ── Execute in environment ──
        action = parse_action(raw_text, env.unwrapped.actions, env.unwrapped.viewport)
        _, reward, _, _, step_info = env.step(action)
        action_name = step_info.get("action", "?")

        rewards_history.append(reward)

        # ── REINFORCE update ──
        # Compute log probability of the generated tokens
        with torch.no_grad():
            full_ids = outputs.sequences[0].unsqueeze(0)

        logits = model(full_ids).logits[0, input_len - 1:-1]  # logits for generated positions
        log_probs = F.log_softmax(logits, dim=-1)
        token_log_probs = log_probs.gather(1, generated_ids.unsqueeze(0).T).squeeze()

        # Advantage: reward - baseline (running mean)
        baseline = np.mean(rewards_history[-10:]) if len(rewards_history) > 1 else 0.0
        advantage = reward - baseline

        # Policy gradient loss: -advantage * sum(log_probs)
        loss = -advantage * token_log_probs.sum()

        if advantage != 0:
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        # ── Log ──
        recent_rate = np.mean([1 for r in rewards_history[-10:] if r > 0]) / min(len(rewards_history), 10)
        m = "✓" if reward > 0 else "·"
        print(
            f"  {m} ep={ep+1:3d}  {action_name:8s}({action.get('x',0):4d},{action.get('y',0):4d})"
            f"  r={reward:.0f}  adv={advantage:+.2f}  loss={loss.item():.3f}"
            f"  success_rate={recent_rate:.0%}"
            f"  raw={raw_text.strip()[:50]}"
        )

    env.close()
    elapsed = time.time() - start

    # ── Summary ──
    print(f"\n{'=' * 50}")
    print(f"  TRAINING COMPLETE")
    print(f"{'=' * 50}")
    print(f"  Episodes:        {EPISODES}")
    print(f"  Final success:   {np.mean([1 for r in rewards_history[-10:] if r > 0]) / min(len(rewards_history), 10):.0%}")
    print(f"  Overall success: {sum(1 for r in rewards_history if r > 0) / len(rewards_history):.1%}")
    print(f"  Time:            {elapsed:.0f}s ({elapsed/EPISODES:.1f}s/ep)")
    print(f"  Device:          {DEVICE}")

    # Show learning curve
    window = 5
    if len(rewards_history) >= window:
        print(f"\n  Learning curve (success rate, window={window}):")
        for i in range(0, len(rewards_history) - window + 1, window):
            chunk = rewards_history[i:i + window]
            rate = sum(1 for r in chunk if r > 0) / len(chunk)
            bar = "█" * int(rate * 20)
            print(f"    ep {i+1:3d}-{i+window:3d}: {rate:.0%} {bar}")


if __name__ == "__main__":
    main()
