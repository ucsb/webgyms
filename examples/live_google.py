"""Run an agent on real Google."""

import webgyms

env = webgyms.make("WebLive-v0")
obs, info = env.reset(options={
    "url": "https://www.google.com",
    "task": "Search for penguins",
})

print(f"Task: {info['task']}")
print(f"URL:  {obs['url']}")
print(f"Screenshot: {obs['screenshot'].shape}")
print(f"HTML: {len(obs['html'])} chars")
print(f"Elements:\n{obs['text'][:300]}")

env.close()
