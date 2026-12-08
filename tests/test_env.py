"""Environment smoke tests."""

import json
import numpy as np
import sys
sys.path.insert(0, ".")
import webgyms


def test_web_env():
    env = webgyms.make("Web-v0")
    obs, info = env.reset(options={"url": "about:blank", "task": "test"})

    assert obs["screenshot"].shape == (800, 1280, 3)
    assert obs["screenshot"].dtype == np.uint8
    assert isinstance(obs["html"], str)
    assert isinstance(obs["url"], str)
    assert obs["cursor"].shape == (2,)
    assert obs["viewport"].shape == (2,)
    assert isinstance(obs["cookies"], str)
    assert isinstance(obs["local_storage"], str)
    assert isinstance(obs["session_storage"], str)
    assert isinstance(obs["history"], str)
    assert "task" in info

    action = env.action_space.sample()
    obs, reward, done, trunc, info = env.step(action)
    assert isinstance(reward, float)

    env.close()


def test_fixture_env():
    env = webgyms.make("WebClick-v0")
    obs, info = env.reset(seed=42)

    assert obs["screenshot"].shape == (800, 1280, 3)
    assert isinstance(obs["html"], str)
    assert len(obs["html"]) > 0
    assert obs["url"].startswith("http")
    assert obs["cursor"].shape == (2,)
    assert obs["viewport"][0] == 1280
    assert obs["viewport"][1] == 800
    assert "task" in info

    env.close()


def test_step_accepts_json():
    env = webgyms.make("WebClick-v0")
    env.reset(seed=0)

    obs, reward, done, trunc, info = env.step('{"action":"page.click","params":{"x":640,"y":400}}')
    assert isinstance(reward, float)
    assert info["action"] == "page.click"

    env.close()


def test_actions_registry():
    assert len(webgyms.ALL) >= 45
    assert len(webgyms.BASIC) == 6
    assert "page.click" in webgyms.BASIC
    assert webgyms.BASIC[0].name == "page.click"
    assert webgyms.BASIC["page.type"].category == "page"
    assert "browser.goto" in webgyms.BASIC
    assert len(webgyms.ALL.page) > 0
    assert len(webgyms.ALL.browser) > 0


if __name__ == "__main__":
    test_web_env()
    print("✓ web_env")
    test_fixture_env()
    print("✓ fixture_env")
    test_step_accepts_json()
    print("✓ step_accepts_json")
    test_actions_registry()
    print("✓ actions_registry")
    print("\nAll tests passed.")
