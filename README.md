# WebGyms

**A browser simulator for training RL agents.**

WebGyms gives your agent a real Chromium browser — the same thing a human uses. The agent sees the screen, reads the page source, and interacts with mouse, keyboard, and browser controls.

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

What a real browser shows you:

```python
obs["screenshot"]       # np.ndarray (H, W, 3) — the rendered screen
obs["html"]             # str — page source (View Page Source)
obs["url"]              # str — the address bar
obs["cursor"]           # np.ndarray [x, y] — cursor position in pixels
obs["viewport"]         # np.ndarray [width, height] — window dimensions
obs["cookies"]          # str (JSON) — browser cookies
obs["local_storage"]    # str (JSON) — localStorage
obs["session_storage"]  # str (JSON) — sessionStorage
obs["history"]          # str (JSON) — browsing history
```

## Actions

Two categories — same as how a human interacts:

**`page.*` — interact with the webpage:**

```python
env.step({"type": 0, "x": 450, "y": 320, "text": ""})          # page.click
env.step({"type": 5, "x": 0,   "y": 0,   "text": "hello"})     # page.type
env.step({"type": 6, "x": 0,   "y": 0,   "text": "Enter"})     # page.press
env.step({"type": 14, "x": 640, "y": 400, "text": "300"})       # page.scroll
```

**`browser.*` — interact with browser chrome:**

```python
env.step({"type": 27, "x": 0, "y": 0, "text": ""})                              # browser.back
env.step({"type": 30, "x": 0, "y": 0, "text": "https://en.wikipedia.org"})      # browser.goto
env.step({"type": 36, "x": 0, "y": 0, "text": "theme=dark"})                    # browser.set_cookie
```

51 actions total:

```python
import webgyms

print(webgyms.describe())       # list all actions

webgyms.BASIC    # 6 — page.click, page.type, page.press, page.scroll, browser.goto, done
webgyms.DESKTOP  # 45 — all page + browser + control actions
webgyms.ALL      # 51 — everything including touch
```

Models can also output raw JSON:

```python
env.step('{"action": "page.click", "params": {"x": 450, "y": 320}}')
```

## Environments

```python
# Real browser — any URL, any task
env = webgyms.make("Web-v0")
env.reset(options={"url": "https://...", "task": "..."})

# Fixture environments — deterministic, fast, for testing
env = webgyms.make("WebClick-v0")     # click a button
env = webgyms.make("WebType-v0")      # fill a form
env = webgyms.make("WebSearch-v0")    # search and click
env = webgyms.make("WebNav-v0")       # navigate pages
```

## Examples

```bash
python examples/quickstart.py      # see full observation from Google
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
