# 🌐 WebGyms

**Reinforcement learning environments for web browser tasks.**

Vision-first. Demonstration-driven. Built on Gymnasium + Playwright.

```python
import webgyms

env = webgyms.make("WebClick-v0")
obs, info = env.reset()

for step in range(10):
    action = agent.act(obs)
    obs, reward, done, _, info = env.step(action)
    if done:
        break
```

## Environment Groups

Like Gymnasium has Classic Control, MuJoCo, and Atari — WebGyms organizes environments by complexity:

### 🎯 Click Control — *Simple targeting tasks (like CartPole)*

| Environment | Task | Reward | Max Steps |
|---|---|---|---|
| `WebClick-v0` | Click a named button | +1 on hit | 5 |
| `WebType-v0` | Type text into form fields | +1 when all fields correct | 15 |

### 🧭 Navigation — *Multi-step browsing (like MuJoCo locomotion)*

| Environment | Task | Reward | Max Steps |
|---|---|---|---|
| `WebNav-v0` | Navigate a multi-page site | +1 at target page | 10 |
| `WebSearch-v0` | Search and find information | +1 when target found | 15 |

### 🌍 Open-Ended — *Live web, no built-in reward (like Montezuma's Revenge)*

| Environment | Task | Reward | Max Steps |
|---|---|---|---|
| `WebBrowse-v0` | Any URL, any task | User-defined | 50 |
| `WebDemo-v0` | Human demonstration recording | — | — |

### 🤖 TRL Integration — *Direct HuggingFace TRL training*

| Environment | Task | Interface |
|---|---|---|
| `WebBrowseTask` | Open-ended with tool calling | `environment_factory` |
| `WebSearchTask` | Search engine tasks | `environment_factory` |
| `WebFormTask` | Form filling tasks | `environment_factory` |

## Observation Space

Like Atari returns raw pixels and RAM, WebGyms returns **everything** — you decide what to use:

```python
env = webgyms.make("WebClick-v0", obs_mode="all")
obs, info = env.reset()

obs["screenshot"]   # np.array(H, W, 3) — raw pixels, like Atari
obs["html"]         # str — full page DOM source
obs["text"]         # str — parsed elements with coordinates
obs["url"]          # str — current page URL
obs["cursor"]       # np.array(2) — cursor position (normalized)
```

Pick what your model needs:

```python
obs_mode="all"      # everything — screenshot + HTML + text + URL
obs_mode="vision"   # screenshot only — for VLMs
obs_mode="html"     # full DOM source — for HTML-understanding models
obs_mode="text"     # parsed elements with pixel coordinates — compact
```

The `text` observation gives interactive elements with their screen coordinates:
```
Title: Wikipedia, the free encyclopedia
[468,33] <input name="search" type="search" placeholder="Search Wikipedia">
[705,33] [button] Search
[146,204] [link] Random article
---
Welcome to Wikipedia...
```

The `html` observation gives the raw page source — same as "View Page Source" in a browser.

## Action Space

```python
# Action is a dict — or a raw JSON string from your model
action = {
    "type": 0,              # action ID from registry
    "x": 450,               # pixel x
    "y": 320,               # pixel y
    "text": "hello world",  # for type/press/done
}

# Or pass raw model JSON output directly:
env.step('{"action":"click","params":{"x":450,"y":320}}')
```

No element IDs. No CSS selectors. Just pixels — like a human.

## Quick Start

```bash
pip install webgyms
playwright install chromium
```

```python
import webgyms

# Like CartPole — a simple task with clear reward
env = webgyms.make("WebClick-v0")
obs, info = env.reset()
print(f"Task: {info['task']}")  # "Click the Submit button."

obs, reward, done, _, _ = env.step({"type": 0, "x": 640, "y": 400})
print(f"Reward: {reward}")  # 1.0 if hit, 0.0 if miss
env.close()
```

## Render Modes

```python
# Headless — fastest, for training
env = webgyms.make("WebClick-v0")

# Watch the agent — opens a Chrome window
env = webgyms.make("WebClick-v0", render_mode="human")

# Get pixels — for video recording
env = webgyms.make("WebClick-v0", render_mode="rgb_array")
```

## Train with Stable-Baselines3

```python
from stable_baselines3 import PPO
import webgyms

env = webgyms.make("WebClick-v0")
model = PPO("MultiInputPolicy", env, verbose=1)
model.learn(total_timesteps=10_000)
```

## Train with TRL (GRPO)

```python
from trl import GRPOTrainer, GRPOConfig
from webgyms import WebBrowseTask

trainer = GRPOTrainer(
    model="Qwen/Qwen2.5-0.5B-Instruct",
    args=GRPOConfig(max_steps=1000, max_tool_calling_iterations=10),
    environment_factory=WebBrowseTask,
)
trainer.train()
```

## Record Demonstrations

```python
env = webgyms.make("WebDemo-v0")
env.reset(options={"task": "Search for cats"})
env.unwrapped.start_recording()

# ... demonstrate the task ...

env.unwrapped.save_demonstration("demos/search.jsonl")
env.unwrapped.save_trace("demos/search_trace.zip")  # Playwright trace
```

## Self-Hosted Fixtures

Task environments use deterministic HTML fixtures served on localhost — no internet dependency, fully reproducible, randomized on each `reset()`.

```python
from webgyms.tasks.generators import curriculum

tasks = curriculum(num_tasks=1000, seed=42)
# 250 click tasks + 250 type tasks + 250 search tasks + 250 nav tasks
# Mixed difficulty (easy/medium/hard)
```

## License

MIT
