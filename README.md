# 🌐 WebGyms

**Reinforcement learning environments for web browser tasks.**

Vision-first. Demonstration-driven. Built on Gymnasium + Playwright.

```python
import webgyms

env = webgyms.make("WebBrowse-v0")
obs, info = env.reset(task="Search Google for 'reinforcement learning'")

for step in range(20):
    action = agent.act(obs)          # your model decides from the screenshot
    obs, reward, done, _, info = env.step(action)
    if done:
        break
```

## Why WebGyms?

| Feature | WebGyms | BrowserGym | WebGym (MS) |
|---|---|---|---|
| **Observation** | Screenshot pixels only | DOM + AXTree + screenshot | DOM-heavy |
| **Actions** | Pixel coordinates | Element IDs (bid) | Element selectors |
| **Demonstrations** | Built-in recording | No | No |
| **Training loop** | Record → Clone → RL | Eval only | Eval only |
| **Browser** | Real Chromium (Playwright) | Playwright | Playwright |

## Core Idea

Agents should learn to use a browser **the way humans do** — by looking at the screen and clicking where things are. No DOM parsing, no CSS selectors, no accessibility trees.

1. **Record** — You demonstrate tasks, we capture `(screenshot, action, screenshot)` pairs
2. **Clone** — Behavioral cloning warm-starts your model from demonstrations
3. **Train** — RL fine-tunes on live browser interactions with visual reward

## Quick Start

```bash
pip install webgyms
playwright install chromium
```

## Environments

| Environment | Description |
|---|---|
| `WebBrowse-v0` | Open-ended browsing — any URL, any task |
| `WebSearch-v0` | Search engine tasks (Google, Bing, DuckDuckGo) |
| `WebForm-v0` | Form filling on real websites |
| `WebNavigate-v0` | Multi-page navigation and information gathering |
| `WebDemo-v0` | Human demonstration recording mode |

## Action Space

```python
{
    "type": "click",       # click | type | press | scroll | open | wait | done
    "x": 450,              # screenshot pixel x
    "y": 320,              # screenshot pixel y
    "text": "",            # for type/press actions
}
```

No element IDs. No CSS selectors. Just pixels — like a human.

## Observation Space

```python
{
    "screenshot": np.array(H, W, 3),  # RGB pixels — what the agent sees
    "cursor": (0.35, 0.25),           # normalized cursor position
    "url": "https://...",             # current page URL
}
```

No DOM. No accessibility tree. Just the screen — like a human.

## Record Demonstrations

```python
env = webgyms.make("WebDemo-v0")
env.reset()
env.start_recording()

# ... you browse manually, every action is captured ...

env.save_demonstration("my_task.jsonl")
```

## Train with TRL (GRPO)

Plug directly into HuggingFace TRL — the model calls browser tools and learns from rewards:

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

The model sees the browser as tools: `click(x, y)`, `type_text(text)`, `press_key(key)`, `scroll(x, y, delta_y)`, `open_url(url)`, `done(result)`. GRPO optimizes from task completion rewards.

Also compatible with:
- **Gymnasium** — `env = webgyms.make("WebBrowse-v0")` for stable-baselines3, CleanRL
- **Custom loops** — use `WebBrowseEnv` directly for any RL framework

## License

MIT
