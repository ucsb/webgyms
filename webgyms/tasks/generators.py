"""
Task generators — produce randomized instances for each environment.

Like CartPole randomizes pole angle and cart position on reset,
each web task randomizes layout, content, and targets.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Optional

from webgyms.tasks.fixtures import CLICK_TARGET, TYPE_FIELD, SEARCH_PAGE, NAV_PAGE


# -- Task dataclass --

@dataclass
class Task:
    """A single task instance with its HTML fixture and success criteria."""
    env_id: str
    html: str                      # self-hosted HTML page
    instruction: str               # natural language task description
    success_fn: str                # JS expression that returns true on success
    difficulty: int = 0            # 0=easy, 1=medium, 2=hard
    metadata: dict = field(default_factory=dict)


# -- Click tasks (WebClick-v0) --

COLORS = ["#4285f4", "#ea4335", "#fbbc05", "#34a853", "#ff6d01", "#46bdc6", "#7b1fa2"]
BUTTON_TEXTS = ["Submit", "Sign Up", "Continue", "Next", "Search", "Login", "Subscribe",
                "Download", "Buy Now", "Learn More", "Get Started", "Apply"]


def click_task(seed: Optional[int] = None, difficulty: int = 0) -> Task:
    rng = random.Random(seed)
    text = rng.choice(BUTTON_TEXTS)
    color = rng.choice(COLORS)

    if difficulty == 0:
        # Easy: button near center
        x, y = rng.randint(400, 800), rng.randint(300, 500)
    elif difficulty == 1:
        # Medium: button anywhere
        x, y = rng.randint(100, 1100), rng.randint(100, 700)
    else:
        # Hard: small button, random position
        x, y = rng.randint(50, 1200), rng.randint(50, 750)

    html = (CLICK_TARGET
            .replace("BUTTON_COLOR", color)
            .replace("BUTTON_X", str(x))
            .replace("BUTTON_Y", str(y))
            .replace("TARGET_TEXT", text)
            .replace("TARGET_X", str(x))
            .replace("TARGET_Y", str(y)))

    return Task(
        env_id="WebClick-v0",
        html=html,
        instruction=f'Click the "{text}" button.',
        success_fn="JSON.parse(window.__webgyms_check()).clicked === true",
        difficulty=difficulty,
        metadata={"target_text": text, "target_x": x, "target_y": y, "color": color},
    )


# -- Type tasks (WebType-v0) --

FIELD_CONFIGS = [
    {"label": "Name", "name": "name", "values": ["Alice Smith", "Bob Johnson", "Charlie Brown", "Diana Prince"]},
    {"label": "Email", "name": "email", "values": ["alice@example.com", "bob@test.org", "user@mail.com"]},
    {"label": "City", "name": "city", "values": ["San Francisco", "New York", "London", "Tokyo", "Berlin"]},
    {"label": "Phone", "name": "phone", "values": ["555-0123", "555-9876", "555-4567"]},
    {"label": "Company", "name": "company", "values": ["Acme Corp", "TechStart", "DataFlow", "OpenAgent"]},
    {"label": "Message", "name": "message", "values": ["Hello world", "Testing 123", "Please contact me"]},
]


def type_task(seed: Optional[int] = None, difficulty: int = 0) -> Task:
    rng = random.Random(seed)

    if difficulty == 0:
        num_fields = 1
    elif difficulty == 1:
        num_fields = rng.randint(2, 3)
    else:
        num_fields = rng.randint(3, 5)

    selected = rng.sample(FIELD_CONFIGS, min(num_fields, len(FIELD_CONFIGS)))
    fields_html = ""
    expected = {}
    instructions = []

    for fc in selected:
        value = rng.choice(fc["values"])
        expected[fc["name"]] = value
        fields_html += (
            f'<div><label for="{fc["name"]}">{fc["label"]}</label>'
            f'<input name="{fc["name"]}" id="{fc["name"]}" data-expected="{value}" '
            f'placeholder="Enter {fc["label"].lower()}"></div>\n'
        )
        instructions.append(f'{fc["label"]}: {value}')

    html = (TYPE_FIELD
            .replace("FORM_TITLE", "Contact Form")
            .replace("FIELD_HTML", fields_html))

    instruction = "Fill in the form:\n" + "\n".join(f"  - {i}" for i in instructions)

    return Task(
        env_id="WebType-v0",
        html=html,
        instruction=instruction,
        success_fn="JSON.parse(window.__webgyms_check()).all_correct === true",
        difficulty=difficulty,
        metadata={"expected": expected, "num_fields": num_fields},
    )


# -- Search tasks (WebSearch-v0) --

SEARCH_TOPICS = [
    {"id": "rl", "title": "Reinforcement Learning - Wikipedia", "url": "en.wikipedia.org",
     "snippet": "Reinforcement learning is an area of machine learning concerned with how agents take actions.",
     "keywords": ["reinforcement learning", "rl", "reinforcement"]},
    {"id": "python", "title": "Python (programming language)", "url": "en.wikipedia.org",
     "snippet": "Python is a high-level, general-purpose programming language known for its readability.",
     "keywords": ["python", "programming"]},
    {"id": "penguin", "title": "Penguin - Wikipedia", "url": "en.wikipedia.org",
     "snippet": "Penguins are flightless seabirds found almost exclusively in the Southern Hemisphere.",
     "keywords": ["penguin", "penguins"]},
    {"id": "mars", "title": "Mars - NASA", "url": "nasa.gov",
     "snippet": "Mars is the fourth planet from the Sun and the second-smallest planet in the Solar System.",
     "keywords": ["mars", "planet"]},
    {"id": "coffee", "title": "Coffee - History and Production", "url": "en.wikipedia.org",
     "snippet": "Coffee is a brewed drink prepared from roasted coffee beans, the seeds of berries from Coffea species.",
     "keywords": ["coffee"]},
    {"id": "jazz", "title": "Jazz Music - Origins and Evolution", "url": "britannica.com",
     "snippet": "Jazz is a music genre that originated in the African-American communities of New Orleans.",
     "keywords": ["jazz", "music"]},
]


def search_task(seed: Optional[int] = None, difficulty: int = 0) -> Task:
    rng = random.Random(seed)

    if difficulty == 0:
        # Easy: search and see results
        topic = rng.choice(SEARCH_TOPICS)
        query = topic["keywords"][0]
        db = [topic]
        instruction = f'Search for "{query}" and find the result.'
        success_fn = "JSON.parse(window.__webgyms_check()).results_visible === true"
    elif difficulty == 1:
        # Medium: search and click a specific result
        topic = rng.choice(SEARCH_TOPICS)
        query = topic["keywords"][0]
        db = rng.sample(SEARCH_TOPICS, min(4, len(SEARCH_TOPICS)))
        if topic not in db:
            db[0] = topic
        rng.shuffle(db)
        instruction = f'Search for "{query}" and click on "{topic["title"]}".'
        success_fn = f'JSON.parse(window.__webgyms_check()).visited === "{topic["id"]}"'
    else:
        # Hard: search, click, and report information
        topic = rng.choice(SEARCH_TOPICS)
        query = topic["keywords"][0]
        db = SEARCH_TOPICS.copy()
        rng.shuffle(db)
        instruction = f'Search for "{query}", click the top result, and report what you find.'
        success_fn = f'JSON.parse(window.__webgyms_check()).visited === "{topic["id"]}"'

    import json
    html = SEARCH_PAGE.replace("SEARCH_DB", json.dumps(db))

    return Task(
        env_id="WebSearch-v0",
        html=html,
        instruction=instruction,
        success_fn=success_fn,
        difficulty=difficulty,
        metadata={"query": query, "target_id": topic["id"]},
    )


# -- Navigation tasks (WebNav-v0) --

PAGES = {
    "home": {"title": "Home", "content": "<p>Welcome to the demo site.</p>"},
    "about": {"title": "About Us", "content": "<div class='section'><h2>Our Story</h2><p>Founded in 2024.</p></div>"},
    "products": {"title": "Products", "content": "<div class='section'><h2>Our Products</h2><p>We make great things.</p></div>"},
    "contact": {"title": "Contact", "content": "<div class='section'><h2>Get in Touch</h2><p>Email: hello@example.com</p></div>"},
    "blog": {"title": "Blog", "content": "<div class='section'><h2>Latest Posts</h2><p>How to train an RL agent...</p></div>" * 5},
    "pricing": {"title": "Pricing", "content": "<div class='section'><h2>Plans</h2><p>Free / Pro / Enterprise</p></div>"},
}


def nav_task(seed: Optional[int] = None, difficulty: int = 0) -> Task:
    rng = random.Random(seed)
    pages = list(PAGES.keys())
    start = rng.choice(pages)
    target = rng.choice([p for p in pages if p != start])

    nav_links = " ".join(f'<a href="#" onclick="document.title=\'{PAGES[p]["title"]}\'">{PAGES[p]["title"]}</a>' for p in pages)

    html = (NAV_PAGE
            .replace("PAGE_TITLE", PAGES[start]["title"])
            .replace("NAV_LINKS", nav_links)
            .replace("PAGE_CONTENT", PAGES[start]["content"]))

    if difficulty == 0:
        instruction = f'Click the "{PAGES[target]["title"]}" link in the navigation bar.'
    elif difficulty == 1:
        instruction = f'Navigate to the {PAGES[target]["title"]} page and scroll down to read the content.'
    else:
        instruction = f'Find the {PAGES[target]["title"]} section. What information is on that page?'

    return Task(
        env_id="WebNav-v0",
        html=html,
        instruction=instruction,
        success_fn=f'document.title === "{PAGES[target]["title"]}"',
        difficulty=difficulty,
        metadata={"start": start, "target": target},
    )


# -- Curriculum: generate a full training set --

def curriculum(num_tasks: int = 100, seed: int = 42, difficulty: int = -1) -> list[Task]:
    """
    Generate a balanced curriculum of tasks across all environments.

    Args:
        num_tasks: Total number of tasks to generate.
        seed: Random seed for reproducibility.
        difficulty: -1 for mixed, 0/1/2 for specific difficulty.

    Returns:
        List of Task instances.
    """
    rng = random.Random(seed)
    generators = [click_task, type_task, search_task, nav_task]
    tasks = []

    for i in range(num_tasks):
        gen = generators[i % len(generators)]
        d = difficulty if difficulty >= 0 else rng.randint(0, 2)
        tasks.append(gen(seed=seed + i, difficulty=d))

    rng.shuffle(tasks)
    return tasks
