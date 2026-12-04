"""Basic environment smoke tests."""

import numpy as np
import webgyms


def test_make_browse():
    env = webgyms.make("WebBrowse-v0", headless=True)
    obs, info = env.reset(options={"url": "about:blank"})

    assert "screenshot" in obs
    assert obs["screenshot"].shape == (800, 1280, 3)
    assert obs["screenshot"].dtype == np.uint8
    assert "cursor" in obs
    assert "url" in obs

    # Click
    obs, reward, done, trunc, info = env.step({"type": 0, "x": 100, "y": 100})
    assert not done
    assert info["action"] == "click"

    # Type
    obs, reward, done, trunc, info = env.step({"type": 1, "text": "hello"})
    assert info["action"] == "type"

    # Done
    obs, reward, done, trunc, info = env.step({"type": 6, "text": "finished"})
    assert done
    assert info["result"] == "finished"

    env.close()


def test_make_demo():
    env = webgyms.make("WebDemo-v0", headless=True)
    obs, info = env.reset(options={"task": "test task", "url": "about:blank"})

    env.unwrapped.start_recording()
    env.step({"type": 0, "x": 50, "y": 50})
    env.step({"type": 1, "text": "test"})
    assert env.unwrapped.num_recorded == 2

    env.unwrapped.stop_recording()
    env.step({"type": 0, "x": 100, "y": 100})
    assert env.unwrapped.num_recorded == 2  # stopped, no new recording

    env.close()


def test_max_steps_truncation():
    env = webgyms.make("WebBrowse-v0", headless=True, max_steps=3)
    env.reset(options={"url": "about:blank"})

    for i in range(3):
        obs, _, done, trunc, _ = env.step({"type": 5})  # wait

    assert trunc  # should be truncated after max_steps
    env.close()


if __name__ == "__main__":
    test_make_browse()
    print("✓ WebBrowse-v0")
    test_make_demo()
    print("✓ WebDemo-v0")
    test_max_steps_truncation()
    print("✓ Truncation")
    print("\nAll tests passed.")
