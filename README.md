# WebGyms

**A browser simulator for training RL agents.**

WebGyms gives your agent a real Chromium browser — the same thing a human uses. The agent sees the screen, reads the page source, and interacts with mouse and keyboard. Nothing more, nothing less.

```python
import webgyms

env = webgyms.make("Web-v0")
obs, info = env.reset(options={"url": "https://www.google.com", "task": "Search for penguins"})

done = False
while not done:
    action = env.action_space.sample()
    obs, reward, terminated, truncated, info = env.step(action)
    done = terminated or truncated

env.close()
```

## Installation

```bash
pip install webgyms
playwright install chromium
```

## Observation

What a real browser shows you — nothing invented:

```python
obs["screenshot"]   # np.ndarray (H, W, 3) — the rendered screen
obs["html"]         # str — page source (View Page Source)
obs["url"]          # str — the address bar
```

## Actions

What a human can do in a browser — nothing invented:

```python
# Mouse
env.step({"type": 0, "x": 450, "y": 320, "text": ""})       # click
env.step({"type": 1, "x": 0,   "y": 0,   "text": "hello"})  # type
env.step({"type": 2, "x": 0,   "y": 0,   "text": "Enter"})  # press key
env.step({"type": 3, "x": 640, "y": 400, "text": "300"})     # scroll

# Browser chrome
env.step({"type": 4, "x": 0, "y": 0, "text": "https://en.wikipedia.org"})  # navigate
```

43 actions across mouse, keyboard, scroll, touch, and browser controls:

```python
webgyms.BASIC    # 6 — click, type, press, scroll, open_url, done
webgyms.DESKTOP  # 33 — + drag, copy, paste, hotkey, right-click, ...
webgyms.MOBILE   # 36 — + tap, swipe, pinch, long-press, ...
webgyms.ALL      # 43 — everything
```

## Environments

```python
# Real browser — any URL, any task
env = webgyms.make("Web-v0")
env.reset(options={"url": "https://...", "task": "..."})

# Fixture environments — deterministic, fast, for unit testing
env = webgyms.make("WebClick-v0")     # click a button
env = webgyms.make("WebType-v0")      # fill a form
env = webgyms.make("WebSearch-v0")    # search and click
env = webgyms.make("WebNav-v0")       # navigate pages
```

## Examples

```bash
python examples/quickstart.py      # open Google, see the observation
python examples/live_google.py     # random agent on Google
```

## Citation

```bibtex
@misc{webgyms,
  title={WebGyms: A Browser Simulator for Reinforcement Learning},
  author={Naveen Mysore},
  year={2026},
  url={https://github.com/ucsb/webgyms}
}
```

## License

MIT
