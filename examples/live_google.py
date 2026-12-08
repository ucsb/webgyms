"""Run a random agent on real Google."""

import webgyms

env = webgyms.make("Web-v0")
obs, info = env.reset(options={
    "url": "https://www.google.com",
    "task": "Search for penguins",
})

print(f"Task:       {info['task']}")
print(f"URL:        {obs['url']}")
print(f"Screenshot: {obs['screenshot'].shape}")
print(f"HTML:       {len(obs['html'])} chars")
print(f"HTML[:200]: {obs['html'][:200]}")

# Random agent loop
done = False
step = 0
while not done and step < 5:
    action = env.action_space.sample()
    obs, reward, terminated, truncated, info = env.step(action)
    done = terminated or truncated
    step += 1

    aname = env.unwrapped.actions[action["type"]].name
    print(f"Step {step}: {aname:10s} reward={reward:.3f} url={obs['url'][:60]}")

env.close()
