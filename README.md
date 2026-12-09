# WebGyms

**A browser simulator for training RL agents.**

WebGyms gives your agent a real Chromium browser — the same thing a human uses. The agent sees the screen, reads the page source, and interacts with mouse, keyboard, and browser controls.

```python
import webgyms

def reward_fn(obs, action, info):
    return 1.0 if "search" in obs["url"] else 0.0

env = webgyms.make("Web-v0", reward_fn=reward_fn)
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

Requires Python 3.10+.

## Observation

What a real browser shows you — nothing invented:

| Key | Type | Description |
|---|---|---|
| `screenshot` | `np.ndarray (H, W, 3)` | The rendered screen pixels |
| `html` | `str` | Full page source (View Page Source) |
| `url` | `str` | The address bar |
| `cursor` | `np.ndarray [x, y]` | Cursor position in pixels |
| `viewport` | `np.ndarray [w, h]` | Window dimensions in pixels |
| `cookies` | `str` (JSON) | Browser cookies |
| `local_storage` | `str` (JSON) | localStorage key-value pairs |
| `session_storage` | `str` (JSON) | sessionStorage key-value pairs |
| `history` | `str` (JSON) | Browsing history with timestamps |

## Actions

Two categories — the same way a human interacts with a browser.

Every action is called with: `env.step({"type": <id>, "x": <px>, "y": <px>, "text": "<str>"})`

### `page.*` — interact with the webpage

| ID | Action | Params | Description |
|---|---|---|---|
| 0 | `page.click` | `x, y` | Left click at pixel coordinates |
| 1 | `page.double_click` | `x, y` | Double-click |
| 2 | `page.right_click` | `x, y` | Right-click (context menu) |
| 3 | `page.hover` | `x, y` | Move cursor without clicking |
| 4 | `page.drag` | `x, y, to_x, to_y` | Drag from one point to another |
| 5 | `page.type` | `text` | Type text into focused element |
| 6 | `page.press` | `text` (key) | Press a key (Enter, Tab, Escape, Backspace, Delete, ArrowUp, ArrowDown, ArrowLeft, ArrowRight) |
| 7 | `page.hotkey` | `text` (combo) | Key combination (ControlOrMeta+c, etc.) |
| 8 | `page.select_all` | — | Select all text (Ctrl+A) |
| 9 | `page.copy` | — | Copy to clipboard |
| 10 | `page.paste` | — | Paste from clipboard |
| 11 | `page.cut` | — | Cut to clipboard |
| 12 | `page.undo` | — | Undo last action |
| 13 | `page.clear` | — | Clear the focused field |
| 14 | `page.scroll` | `x, y, delta_y` | Scroll vertically (positive = down) |
| 15 | `page.scroll_h` | `x, y, delta_x` | Scroll horizontally |
| 16 | `page.find` | `text` | Find text on page (Ctrl+F) |
| 17 | `page.tap` | `x, y` | Touch tap |
| 18 | `page.double_tap` | `x, y` | Touch double-tap |
| 19 | `page.long_press` | `x, y` | Touch long press |
| 20 | `page.swipe_up` | `x, y` | Swipe up |
| 21 | `page.swipe_down` | `x, y` | Swipe down |
| 22 | `page.swipe_left` | `x, y` | Swipe left |
| 23 | `page.swipe_right` | `x, y` | Swipe right |
| 24 | `page.pinch_in` | `x, y` | Pinch to zoom in |
| 25 | `page.pinch_out` | `x, y` | Pinch to zoom out |

### `browser.*` — interact with the browser chrome

| ID | Action | Params | Description |
|---|---|---|---|
| 26 | `browser.back` | — | Go back in history |
| 27 | `browser.forward` | — | Go forward in history |
| 28 | `browser.refresh` | — | Reload the page |
| 29 | `browser.goto` | `text` (URL) | Navigate to a URL |
| 30 | `browser.new_tab` | — | Open a new tab |
| 31 | `browser.close_tab` | — | Close the current tab |
| 32 | `browser.switch_tab` | `text` (index) | Switch to a tab |
| 33 | `browser.clear_history` | — | Clear all browsing history |
| 34 | `browser.delete_history` | `text` (URL) | Delete a URL from history |
| 35 | `browser.set_cookie` | `text` (name=value) | Set a cookie |
| 36 | `browser.delete_cookie` | `text` (name) | Delete a cookie |
| 37 | `browser.clear_cookies` | — | Clear all cookies |
| 38 | `browser.set_local_storage` | `text` (key=value) | Set a localStorage item |
| 39 | `browser.set_session_storage` | `text` (key=value) | Set a sessionStorage item |
| 40 | `browser.clear_storage` | — | Clear all web storage |
| 41 | `browser.bookmark` | — | Bookmark the current page |

### Control

| ID | Action | Params | Description |
|---|---|---|---|
| 42 | `wait` | — | Wait for page to update |
| 43 | `done` | `text` (result) | Signal task completion |
| 44 | `noop` | — | Do nothing |

### Action presets

```python
webgyms.BASIC    # 6 actions: page.click, page.type, page.press, page.scroll, browser.goto, done
webgyms.DESKTOP  # 45 actions: all page + browser + control
webgyms.ALL      # 45 actions: same (touch actions share page.* dispatch)
```

## Reward

You provide the reward function. The env just executes it.

```python
def reward_fn(obs, action, info):
    """Called after every step. You decide what success looks like."""
    if "wikipedia.org/wiki/Penguin" in obs["url"]:
        return 1.0
    if "search" in obs["url"]:
        return 0.5
    return 0.0

env = webgyms.make("Web-v0", reward_fn=reward_fn)
```

The reward function receives the full observation, the action taken, and step info. Use whatever signal makes sense for your task — URL checks, HTML content, screenshot analysis, or call an external model.

**Fixture environments** (`WebClick-v0`, etc.) have built-in reward from the task fixture — no reward function needed.

### LLM action format

Models can output a JSON string instead of a dict — the env parses it:

```python
env.step('{"action": "page.click", "params": {"x": 450, "y": 320}}')
env.step('{"action": "page.type", "params": {"text": "hello world"}}')
env.step('{"action": "browser.goto", "params": {"url": "https://wikipedia.org"}}')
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
