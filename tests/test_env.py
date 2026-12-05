"""Environment smoke tests."""

import numpy as np
import sys
sys.path.insert(0, ".")
import webgyms


def test_fixture_click():
    env = webgyms.make("WebClick-v0", obs_mode="text")
    obs, info = env.reset(seed=42)

    assert "text" in obs
    assert "url" in obs
    assert "cursor" in obs
    assert "task" in info
    assert "schema" in info

    action = env.action_space.sample()
    obs, reward, done, trunc, info = env.step(action)
    assert isinstance(reward, float)

    env.close()


def test_fixture_all_obs():
    env = webgyms.make("WebClick-v0", obs_mode="all")
    obs, info = env.reset(seed=0)

    assert obs["screenshot"].shape == (800, 1280, 3)
    assert obs["screenshot"].dtype == np.uint8
    assert len(obs["html"]) > 0
    assert len(obs["text"]) > 0
    assert obs["url"].startswith("http")

    env.close()


def test_action_space_sample():
    env = webgyms.make("WebClick-v0")
    obs, _ = env.reset()

    for _ in range(5):
        action = env.action_space.sample()
        assert "type" in action
        assert "x" in action
        assert "y" in action
        assert "text" in action
        assert isinstance(action["text"], str)

    env.close()


def test_step_accepts_json_string():
    env = webgyms.make("WebClick-v0", obs_mode="text")
    env.reset(seed=0)

    obs, reward, done, trunc, info = env.step('{"action":"click","params":{"x":640,"y":400}}')
    assert isinstance(reward, float)
    assert info["action"] == "click"

    env.close()


def test_max_steps_truncation():
    env = webgyms.make("WebNav-v0")  # max_steps=10
    env.reset()

    for i in range(10):
        _, _, done, trunc, _ = env.step(env.action_space.sample())
        if done or trunc:
            break

    assert done or trunc
    env.close()


def test_actions_registry():
    assert len(webgyms.ALL) == 43
    assert len(webgyms.BASIC) == 6
    assert "click" in webgyms.BASIC
    assert webgyms.BASIC[0].name == "click"
    assert webgyms.BASIC["type"].device == "keyboard"


if __name__ == "__main__":
    test_fixture_click()
    print("✓ fixture_click")
    test_fixture_all_obs()
    print("✓ fixture_all_obs")
    test_action_space_sample()
    print("✓ action_space_sample")
    test_step_accepts_json_string()
    print("✓ step_accepts_json_string")
    test_max_steps_truncation()
    print("✓ max_steps_truncation")
    test_actions_registry()
    print("✓ actions_registry")
    print("\nAll tests passed.")
