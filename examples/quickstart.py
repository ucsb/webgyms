"""Quickstart — search Google with a custom reward function."""

import webgyms


# You define the reward — the env just executes it
def reward_fn(obs, action, info):
    if "search" in obs["url"].lower():
        return 1.0  # reached search results
    return 0.0


env = webgyms.make("Web-v0", reward_fn=reward_fn)
obs, info = env.reset(options={"url": "https://www.google.com", "task": "Search for penguins"})

print(f"Task:       {info['task']}")
print(f"URL:        {obs['url']}")
print(f"Screenshot: {obs['screenshot'].shape}")
print(f"HTML:       {len(obs['html'])} chars")
print(f"Cursor:     {obs['cursor']}")
print(f"Viewport:   {obs['viewport']}")
print(f"Loading:    {obs['loading']}")

env.close()
