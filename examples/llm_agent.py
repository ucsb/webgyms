"""
LLM-as-policy agent for WebGyms (text mode).

Standard Gymnasium API — identical to CartPole:

    env = gym.make("CartPole-v1")           # classic
    env = webgyms.make("WebClick-v0")       # web

    obs, info = env.reset()
    action = env.action_space.sample()
    obs, reward, done, trunc, info = env.step(action)

The action is a dict: {"type": int, "x": int, "y": int, "text": str}

Usage:
    cd /Users/naveenmysore/Documents/projects/openagent/webgyms
    pip install transformers torch
    python examples/llm_agent.py
"""

import sys
import re
import time
sys.path.insert(0, ".")

import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
import webgyms


# ─────────────────────────────────────────────────
# Policy: maps obs → action (like MLP in CartPole)
# ─────────────────────────────────────────────────

class GPT2Policy:
    """
    CartPole:  MLP(state: float[4])    → action: int
    WebGyms:   LLM(state: str)         → action: dict
    """

    def __init__(self, model_name="gpt2"):
        print(f"Loading policy: {model_name}...")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(model_name)
        self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model.eval()
        params = sum(p.numel() for p in self.model.parameters())
        print(f"Policy ready ({params:,} params)\n")

    @torch.no_grad()
    def act(self, obs, info, action_space) -> dict:
        prompt = (
            f"Task: {info.get('task', '')}\n\n"
            f"Page:\n{obs['text'][:600]}\n\n"
            f"Actions: 0=click(x,y) 1=type(x,y,text) 2=press(key) 3=scroll(x,y) 4=done\n"
            f"Output: type x y text\n"
            f"Action:"
        )
        inputs = self.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512)
        out = self.model.generate(
            **inputs, max_new_tokens=20, temperature=0.9,
            do_sample=True, pad_token_id=self.tokenizer.eos_token_id,
        )
        text = self.tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)

        # Parse LLM output → action dict
        line = text.strip().split('\n')[0]
        nums = re.findall(r'\d+', line)
        words = re.findall(r'"([^"]*)"', line) or re.findall(r"'([^']*)'", line)

        if len(nums) >= 3:
            return {
                "type": int(nums[0]) % 5,
                "x": int(nums[1]),
                "y": int(nums[2]),
                "text": words[0] if words else "",
            }
        return action_space.sample()


# ─────────────────────────────────────────────────
# Standard RL loop — identical to CartPole
# ─────────────────────────────────────────────────

def main():
    print("=" * 60)
    print("  WebGyms — Text Mode, GPT-2 Policy")
    print("=" * 60)

    policy = GPT2Policy("gpt2")
    envs = ["WebClick-v0", "WebType-v0", "WebSearch-v0", "WebNav-v0"]
    results = {}

    for env_id in envs:
        env = webgyms.make(env_id, obs_mode="text")
        rewards = []
        print(f"\n{'─'*60}\n  {env_id}\n{'─'*60}")

        for ep in range(3):
            obs, info = env.reset(seed=ep * 42)
            print(f"\n  Episode {ep+1}  Task: {info['task'][:55]}")

            # Show what the LLM sees
            if ep == 0:
                print(f"  ┌─ Obs (what the LLM policy receives):")
                for line in obs['text'].split('\n')[:6]:
                    print(f"  │ {line}")
                print(f"  └─ ...")

            total_reward = 0.0
            done = False
            step = 0
            while not done:
                action = policy.act(obs, info, env.action_space)
                obs, reward, terminated, truncated, info = env.step(action)
                done = terminated or truncated
                total_reward += reward
                step += 1

                aname = env.unwrapped.actions[action["type"]].name
                text_preview = f' "{action["text"][:15]}"' if action["text"] else ""
                m = "✓" if reward > 0 else "·"
                print(f"  {m} step {step:2d}  {aname}({action['x']:4d},{action['y']:4d}{text_preview})  r={reward:.0f}")

            rewards.append(total_reward)
            print(f"  → {'PASS ✓' if total_reward > 0 else 'FAIL'}  reward={total_reward:.1f}")

        results[env_id] = rewards
        env.close()

    # Summary
    print(f"\n{'=' * 60}")
    print(f"  BASELINE (untrained GPT-2)")
    print(f"{'=' * 60}")
    print(f"  {'Env':<16s} {'Mean':>6s} {'Success':>8s}")
    print(f"  {'─'*16} {'─'*6} {'─'*8}")
    for eid, rews in results.items():
        sr = sum(1 for r in rews if r > 0) / len(rews)
        print(f"  {eid:<16s} {np.mean(rews):6.2f} {sr:7.0%}")

    print(f"\n  The LLM sees: [640,400] [button] Continue")
    print(f"  It needs to output: click(640, 400)")
    print(f"  Fine-tuning closes this gap.\n")


if __name__ == "__main__":
    main()
