# WebGyms

**A Gymnasium-compatible browser environment for RL agents.**

WebGyms gives your agent a real browser — the same thing a human uses. The agent sees the screen, reads the page source, and interacts with mouse, keyboard, and browser controls.

```python
import webgyms

def reward_fn(obs, action, info):
    return 1.0 if "wikipedia.org/wiki/Penguin" in obs["url"] else 0.0

env = webgyms.make("Web-v0", reward_fn=reward_fn)
obs, info = env.reset(options={"url": "https://en.wikipedia.org", "task": "Find the Penguin article"})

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

Requires Python 3.10+. For best anti-bot stealth: `pip install camoufox`

## Browser Engines

The default Chrome engine uses the full Chrome for Testing binary installed by Playwright and a packaged training extension.

```python
env = webgyms.make("Web-v0", engine="chrome", reward_fn=fn)  # default training environment
env = webgyms.make("Web-v0", engine="chromium", reward_fn=fn)  # legacy Playwright engine
env = webgyms.make("Web-v0", engine="firefox",   reward_fn=fn)  # better stealth
env = webgyms.make("Web-v0", engine="camoufox",  reward_fn=fn)  # best stealth (C++ patched Firefox)
```

| Engine | Stealth | Speed | Sites that work |
|---|---|---|---|
| `chromium` | Basic | Fastest | Wikipedia, Hacker News, GitHub, httpbin, most sites |
| `firefox` | Good | Medium | + some sites that block Chromium |
| `camoufox` | Best | Slower | + sites with aggressive bot detection |

### Human Mode

Open a visible browser window — a human can solve CAPTCHAs, then the agent continues:

```python
env = webgyms.make("Web-v0", render_mode="human", reward_fn=fn)
```

### Site Setup

Some sites require human verification on first visit. Set up once, then run headless forever:

```bash
# Local — opens a browser window, solve CAPTCHAs, session saved
webgyms setup reddit.com amazon.com google.com

# Remote VM — streams browser over HTTP, solve from your laptop
# On the VM:
webgyms setup --remote --port 8765 reddit.com google.com
# On your Mac (SSH tunnel):
ssh root@<VM_IP> -p <SSH_PORT> -i ~/.ssh/id_ed25519 -L 8765:localhost:8765
# Then open: http://localhost:8765

# Check which sites work
webgyms check wikipedia.org google.com reddit.com
webgyms check --engine camoufox google.com amazon.com
```

Then use the saved profile in your code:

```python
env = webgyms.make("Web-v0",
    engine="camoufox",
    profile_dir="~/.webgyms/profile",   # loads saved cookies
    reward_fn=fn,
)
```

## Observation

What a real browser shows you — nothing invented:

| Key | Type | Description |
|---|---|---|
| `screenshot` | `np.ndarray (H, W, 3)` | The rendered screen |
| `html` | `str` | Full page source (View Page Source) |
| `url` | `str` | The address bar |
| `cursor` | `np.ndarray [x, y]` | Cursor position in pixels |
| `viewport` | `np.ndarray [w, h]` | Window dimensions |
| `cookies` | `str` (JSON) | Browser cookies |
| `local_storage` | `str` (JSON) | localStorage |
| `session_storage` | `str` (JSON) | sessionStorage |
| `history` | `str` (JSON) | Browsing history with timestamps |
| `loading` | `bool` | Is the page still loading? (tab spinner) |

## Actions

Two categories — the same way a human interacts with a browser.

Every action: `env.step({"type": <id>, "x": <px>, "y": <px>, "text": "<str>"})`

### Discovering Actions

```python
import webgyms

# Human-readable summary
print(webgyms.describe())

# Structured info for agents — returns list of dicts with id, name,
# category, description, params, and usage examples
actions = webgyms.get_action_info()
for a in actions:
    print(f"{a['name']}: {a['description']}")
    print(f"  Usage: {a['usage']}")
```

### `page.*` — interact with the webpage

| ID | Action | Params | Description |
|---|---|---|---|
| 0 | `page.click` | `x, y` | Left click at pixel coordinates |
| 1 | `page.double_click` | `x, y` | Double-click |
| 2 | `page.right_click` | `x, y` | Right-click (context menu) |
| 3 | `page.hover` | `x, y` | Move cursor without clicking |
| 4 | `page.drag` | `x, y, to_x, to_y` | Drag from one point to another |
| 5 | `page.type` | `text` | Type text into focused element |
| 6 | `page.press` | `key` | Press a key (Enter, Tab, Escape, Backspace, Delete, ArrowUp, ArrowDown, ArrowLeft, ArrowRight) |
| 7 | `page.hotkey` | `keys` | Key combination (ControlOrMeta+c, etc.) |
| 8 | `page.select_all` | — | Select all (Ctrl+A) |
| 9 | `page.copy` | — | Copy to clipboard |
| 10 | `page.paste` | — | Paste from clipboard |
| 11 | `page.cut` | — | Cut to clipboard |
| 12 | `page.undo` | — | Undo last action |
| 13 | `page.clear` | — | Clear the focused field |
| 14 | `page.scroll` | `x, y, delta` | Scroll vertically (positive = down) |
| 15 | `page.scroll_h` | `x, y, delta` | Scroll horizontally |
| 16 | `page.find` | `text` | Find text on page (Ctrl+F) |
| 17–25 | `page.tap` ... `page.pinch_out` | `x, y` | Touch actions (tap, swipe, pinch) |

### `browser.*` — interact with the browser chrome

| ID | Action | Params | Description |
|---|---|---|---|
| 26 | `browser.back` | — | Go back in history |
| 27 | `browser.forward` | — | Go forward in history |
| 28 | `browser.refresh` | — | Reload the page |
| 29 | `browser.goto` | `url` | Navigate to a URL |
| 30 | `browser.new_tab` | — | Open a new tab |
| 31 | `browser.close_tab` | — | Close the current tab |
| 32 | `browser.switch_tab` | `tab` (index) | Switch to a tab by index |
| 33 | `browser.clear_history` | — | Clear browsing history |
| 34 | `browser.delete_history` | `url` | Delete a URL from history |
| 35 | `browser.set_cookie` | `value` (name=value) | Set a cookie |
| 36 | `browser.delete_cookie` | `name` | Delete a cookie |
| 37 | `browser.clear_cookies` | — | Clear all cookies |
| 38 | `browser.set_local_storage` | `value` (key=value) | Set a localStorage item |
| 39 | `browser.set_session_storage` | `value` (key=value) | Set a sessionStorage item |
| 40 | `browser.clear_storage` | — | Clear all web storage |
| 41 | `browser.bookmark` | — | Bookmark the current page |

### Control

| ID | Action | Params | Description |
|---|---|---|---|
| 42 | `wait` | `duration` (ms) | Wait for given milliseconds (default 500) |
| 43 | `done` | `result` | Signal task completion |
| 44 | `noop` | — | Do nothing |

### Action Presets

```python
webgyms.BASIC    # 6: page.click, page.type, page.press, page.scroll, browser.goto, done
webgyms.DESKTOP  # 45: all page + browser + control
webgyms.CHROME   # office and research actions available in the Chrome profile
webgyms.ALL      # full registry, including legacy engines
webgyms.get_action_info(webgyms.CHROME)  # names, local IDs, parameter types and examples
```

### Chrome office and research tasks

`Web-v0` defaults to the Chrome action preset. A fresh profile is created for each reset unless you supply `profile_dir`. Fixture tasks also use Chrome and retain their basic preset by default. A training run can request `action_set="chrome"` explicitly.

```python
import json
import webgyms

env = webgyms.make("Web-v0", reward_fn=my_reward, viewport=(900, 680))
try:
    obs, _ = env.reset(options={"url": "https://en.wikipedia.org"})
    state = json.loads(obs["browser_state"])
    original_tab = state["tab"]
    obs, *_ = env.step('{"action":"browser.new_window","params":{}}')
    obs, *_ = env.step(json.dumps({
        "action": "browser.activate_tab", "params": {"tab_id": original_tab}
    }))
finally:
    env.close()
```

The observation includes Chrome tab and window IDs, tab groups, titles, URLs, zoom and the latest native action result. Use the tab index for legacy `browser.switch_tab` and the stable tab ID for `browser.activate_tab`. Use these IDs for cross-window selection, grouping and moving tabs. Bookmark searches return IDs for opening, filing, renaming or removing entries. Downloads expose start, status, pause, resume, cancellation and history removal. Configure `download_dir` to retain downloaded fixtures after the episode. To exercise a file upload, pass an `upload_dir` of fixtures, click the file picker and call `page.upload` with a listed filename. Model JSON accepts named parameters. Fixed-shape Gymnasium action dictionaries can encode native action parameters as a JSON object in the `text` slot. Window bounds and the Gym screenshot viewport are separate settings. Choose the screenshot viewport when constructing each environment.

### LLM Action Format

Models can output a JSON string — the env parses and executes it:

```python
env.step('{"action": "page.click", "params": {"x": 450, "y": 320}}')
env.step('{"action": "page.type", "params": {"text": "hello world"}}')
env.step('{"action": "browser.goto", "params": {"url": "https://wikipedia.org"}}')
env.step('{"action": "page.press", "params": {"key": "Enter"}}')
env.step('{"action": "wait", "params": {"duration": 2000}}')
```

## Reward

You provide the reward function. The env just executes it.

```python
def reward_fn(obs, action, info):
    """Called after every step. You decide what success looks like."""
    if "wikipedia.org/wiki/Penguin" in obs["url"]:
        return 1.0
    return 0.0

env = webgyms.make("Web-v0", reward_fn=reward_fn)
```

The reward function receives the full observation, the action taken, and step info.

**Fixture environments** (`WebClick-v0`, etc.) have built-in reward — no reward function needed.

## Environments

```python
# Real browser — any URL, any task
env = webgyms.make("Web-v0", reward_fn=my_reward)
env.reset(options={"url": "https://...", "task": "..."})

# Fixture environments — deterministic, fast, built-in reward
env = webgyms.make("WebClick-v0")     # click a button
env = webgyms.make("WebType-v0")      # fill a form
env = webgyms.make("WebSearch-v0")    # search and click
env = webgyms.make("WebNav-v0")       # navigate pages
```

### Lifecycle State Machine

The environment enforces a strict lifecycle via state machine:

```
created → ready → (stepping) → episode_done → closed
           ↑         |              |
           └─────────┘              |
           └────────────────────────┘  (reset)
```

- `step()` before `reset()` raises an error
- `step()` after `close()` raises an error
- `close()` is idempotent (safe to call multiple times)

## Tab Management

The browser supports full tab management:

```python
env = webgyms.make("Web-v0", reward_fn=fn, action_set="desktop")
obs, info = env.reset(options={"url": "https://en.wikipedia.org", "task": "open tabs"})

# Open a new tab
env.step({"type": 30, "x": 0, "y": 0, "text": ""})         # browser.new_tab

# Switch to first tab
env.step({"type": 32, "x": 0, "y": 0, "text": "0"})        # browser.switch_tab

# Close current tab
env.step({"type": 31, "x": 0, "y": 0, "text": ""})         # browser.close_tab
```

## Parallel Environments

Run N browsers simultaneously:

```python
from webgyms import make_vec

envs = make_vec("Web-v0", num_envs=8, reward_fn=my_reward)
results = envs.reset(options={"url": "https://en.wikipedia.org", "task": "search"})

for step in range(100):
    actions = [envs.action_space.sample() for _ in range(8)]
    results = envs.step(actions)  # all 8 browsers act simultaneously

envs.close()
```

## Architecture

```
webgyms/
  actions/              # Action definitions, registry, presets
    defs.py             # ParamDef, ActionDef dataclasses
    registry.py         # action registrations, get_action_info()
    space.py            # ActionSpace class, ALL/DESKTOP/MOBILE/BASIC
  envs/                 # Gymnasium environments
    web_env.py          # Web-v0 — real browser, custom reward
    task_env.py         # WebClick/Type/Search/Nav-v0 — fixture envs
  tasks/                # Task generators and fixtures
  browser.py            # Playwright browser with tab management
  executor.py           # Centralized action dispatch
  states.py             # Lifecycle state machines (BrowserState, EnvironmentState)
  schema.py             # LLM action parsing
  spaces.py             # Gymnasium action space
  cli.py                # CLI tools (setup, check)
  vec.py                # Parallel environments
```

## Testing

```bash
pytest tests/unit/ -v              # 79 tests, no browser needed, <1s
pytest tests/integration/ -v       # 55 tests, needs playwright, ~45s
pytest tests/e2e/ -v -s            # 10 tests, real sites + visible browser
pytest tests/ -v -m "not e2e"      # skip network-dependent tests
```

## Examples

```bash
python examples/quickstart.py      # see full observation from Google
python examples/live_google.py     # random agent on Google
```

## Contributing

We welcome contributions! See [CONTRIBUTING.md](CONTRIBUTING.md) for the full guide.

**Quick start:**

```bash
git clone https://github.com/ucsb/webgyms.git
cd webgyms
python -m venv venv && source venv/bin/activate
pip install -e ".[dev]"
playwright install chromium
pytest tests/unit/ tests/integration/ -v
```

**Ways to contribute:**
- Report bugs or suggest features via [Issues](https://github.com/ucsb/webgyms/issues)
- Submit pull requests — add tests for new functionality
- Improve documentation or add examples
- Add new browser actions or environment types

See the [project website](https://ucsb.github.io/webgyms/) for full documentation.

## Citation

```bibtex
@misc{webgyms,
  title={WebGyms: A Browser Environment for Reinforcement Learning},
  author={Naveen Mysore},
  year={2026},
  url={https://github.com/ucsb/webgyms}
}
```

## License

MIT — see [LICENSE](LICENSE) for details.
