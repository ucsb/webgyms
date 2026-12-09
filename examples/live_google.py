"""Run a random agent on Google with a custom reward."""

import webgyms


def reward_fn(obs, action, info):
    """Reward based on whether we navigated somewhere useful."""
    url = obs["url"]
    if "search" in url:
        return 1.0
    if url != "about:blank" and url != "https://www.google.com/":
        return 0.5
    return 0.0


env = webgyms.make("Web-v0", reward_fn=reward_fn)
obs, info = env.reset(options={
    "url": "https://www.google.com",
    "task": "Search for penguins",
})

print(f"Task: {info['task']}")
print(f"URL:  {obs['url']}")
print(f"HTML: {obs['html'][:200]}...")

done = False
step = 0
while not done and step < 5:
    action = env.action_space.sample()
    obs, reward, terminated, truncated, info = env.step(action)
    done = terminated or truncated
    step += 1

    aname = env.unwrapped.actions[action["type"]].name
    print(f"Step {step}: {aname:20s} reward={reward:.1f} url={obs['url'][:50]}")

env.close()
