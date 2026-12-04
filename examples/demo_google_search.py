"""Example: Record a human demonstration of a Google search."""

import webgyms

env = webgyms.make("WebDemo-v0", headless=False)
obs, info = env.reset(options={"task": "Search Google for 'reinforcement learning'"})
env.start_recording()

# Step 1: Open Google
obs, _, _, _, _ = env.step({"type": 4, "text": "https://www.google.com"})
print(f"Step 1: Opened Google — {env.num_recorded} transitions")

# Step 2: Click the search box (approximate center coordinates)
obs, _, _, _, _ = env.step({"type": 0, "x": 640, "y": 340})
print(f"Step 2: Clicked search box — {env.num_recorded} transitions")

# Step 3: Type the query
obs, _, _, _, _ = env.step({"type": 1, "text": "reinforcement learning"})
print(f"Step 3: Typed query — {env.num_recorded} transitions")

# Step 4: Press Enter
obs, _, _, _, _ = env.step({"type": 2, "text": "Enter"})
print(f"Step 4: Pressed Enter — {env.num_recorded} transitions")

# Step 5: Wait for results
obs, _, _, _, _ = env.step({"type": 5})
print(f"Step 5: Waited — {env.num_recorded} transitions")

# Step 6: Done
obs, _, done, _, info = env.step({"type": 6, "text": "Search results page loaded"})
print(f"Step 6: Done — {env.num_recorded} transitions, URL: {info['url']}")

# Save demonstration
n = env.save_demonstration("demos/google_search.jsonl")
print(f"\nSaved {n} transitions to demos/google_search.jsonl")

# Also save Playwright trace for detailed replay
env.save_trace("demos/google_search_trace.zip")
print("Saved Playwright trace to demos/google_search_trace.zip")
print("View with: playwright show-trace demos/google_search_trace.zip")

env.close()
