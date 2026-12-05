# WebGyms

**An open-source toolkit for developing and comparing reinforcement learning algorithms on web browser tasks.**

WebGyms follows the [Gymnasium](https://github.com/Farama-Foundation/Gymnasium) API. If you've used `CartPole-v1`, you already know how to use WebGyms.

```python
import webgyms

env = webgyms.make("WebClick-v0")
obs, info = env.reset()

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

## Environments

### Fixture Environments

Deterministic HTML pages served locally. Fast, reproducible, no internet required.

| Environment | Task | Difficulty |
|---|---|---|
| `WebClick-v0` | Click a named button | Easy |
| `WebType-v0` | Fill in form fields | Easy–Hard |
| `WebSearch-v0` | Search and find a result | Easy–Hard |
| `WebNav-v0` | Navigate a multi-page site | Easy–Hard |

### Live Environments

Real websites via Playwright Chromium. Tasks from a growing task catalog.

| Environment | Sites | Tasks |
|---|---|---|
| `WebLive-v0` | Google, Wikipedia, Hacker News, GitHub, DuckDuckGo, + more | 30 task templates |

```python
env = webgyms.make("WebLive-v0", site="Google", difficulty=0)
```

### Open-Ended Environments

| Environment | Description |
|---|---|
| `WebBrowse-v0` | Any URL, any task. You define the reward. |
| `WebDemo-v0` | Record human demonstrations for imitation learning. |

## Observations

The environment returns the full browser state. Use what your model needs.

```python
obs, info = env.reset()

obs["screenshot"]   # np.ndarray (H, W, 3) — raw pixels
obs["html"]         # str — full page DOM source
obs["text"]         # str — interactive elements with pixel coordinates
obs["url"]          # str — current page URL
obs["cursor"]       # np.ndarray (2,) — cursor position
```

Select observation mode:

```python
env = webgyms.make("WebClick-v0", obs_mode="all")       # everything
env = webgyms.make("WebClick-v0", obs_mode="vision")    # screenshot only
env = webgyms.make("WebClick-v0", obs_mode="html")      # DOM source only
env = webgyms.make("WebClick-v0", obs_mode="text")      # parsed elements
```

The `text` observation provides interactive elements with their pixel coordinates:

```
Title: Google
[568,352] <textarea name="q" type="textarea"> [FOCUSED]
[705,33]  [button] Search
[1047,29] [link] Gmail
```

## Actions

Actions are a dictionary with `type`, `x`, `y`, and `text` fields:

```python
# Click at coordinates
env.step({"type": 0, "x": 568, "y": 352, "text": ""})

# Type text
env.step({"type": 1, "x": 0, "y": 0, "text": "hello world"})

# Press a key
env.step({"type": 2, "x": 0, "y": 0, "text": "Enter"})
```

Or pass a raw JSON string — the environment parses and executes it:

```python
env.step('{"action": "click", "params": {"x": 568, "y": 352}}')
```

43 actions across 6 input devices:

```python
import webgyms

print(webgyms.describe())  # list all actions

webgyms.BASIC    # 6 actions: click, type, press, scroll, open_url, done
webgyms.DESKTOP  # 33 actions: + drag, copy, paste, hotkey, ...
webgyms.MOBILE   # 36 actions: + tap, swipe, pinch, long_press, ...
webgyms.ALL      # 43 actions: everything
```

## Rewards

Fixture environments compute reward from task completion (URL check, field value, text presence).

Live environments support multiple reward modes:

```python
env = webgyms.make("WebLive-v0", reward_mode="rule")        # URL/text checks
env = webgyms.make("WebLive-v0", reward_mode="embedding")   # cosine similarity to goal
env = webgyms.make("WebLive-v0", reward_mode="both")        # combined
```

## Tasks

Tasks are defined in `webgyms/tasks/live_tasks.json`. Add new sites and tasks by editing the JSON:

```json
{
  "url": "https://example.com",
  "name": "Example",
  "tasks": [
    {
      "instruction": "Click the '{word}' link",
      "verify": {"type": "url_changed"},
      "difficulty": 0
    }
  ]
}
```

Placeholders like `{word}`, `{query}`, `{name}` are substituted at runtime from a vocabulary list.

Generate a training curriculum:

```python
from webgyms.tasks.live import LiveTaskLoader

loader = LiveTaskLoader()
tasks = loader.curriculum(n=1000, seed=42)
```

## Render

```python
env = webgyms.make("WebClick-v0", render_mode="human")     # print to stdout
env = webgyms.make("WebClick-v0", render_mode="rgb_array")  # return pixels
```

## Examples

```bash
python examples/quickstart.py      # random agent on fixture env
python examples/live_google.py     # see real Google observations
```

## Citation

```bibtex
@misc{webgyms,
  title={WebGyms: Reinforcement Learning Environments for Web Browser Tasks},
  author={Naveen Mysore},
  year={2026},
  url={https://github.com/naveenmysore/webgyms}
}
```

## License

MIT
