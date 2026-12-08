"""Quickstart — open Google in a real browser."""

import webgyms

env = webgyms.make("Web-v0")
obs, info = env.reset(options={"url": "https://www.google.com", "task": "Search for penguins"})

print(f"Task:            {info['task']}")
print(f"URL:             {obs['url']}")
print(f"Screenshot:      {obs['screenshot'].shape}")
print(f"HTML:            {len(obs['html'])} chars")
print(f"Cursor:          {obs['cursor']}")
print(f"Viewport:        {obs['viewport']}")
print(f"Cookies:         {obs['cookies'][:80]}...")
print(f"Local storage:   {obs['local_storage'][:80]}")
print(f"Session storage: {obs['session_storage'][:80]}")
print(f"History:         {obs['history'][:80]}...")

env.close()
