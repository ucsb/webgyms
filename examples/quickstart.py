"""Quickstart — open Google in a real browser."""

import webgyms

env = webgyms.make("Web-v0")
obs, info = env.reset(options={"url": "https://www.google.com", "task": "Search for penguins"})

print(f"Task:       {info['task']}")
print(f"URL:        {obs['url']}")
print(f"Screenshot: {obs['screenshot'].shape}")
print(f"HTML:       {len(obs['html'])} chars")

env.close()
