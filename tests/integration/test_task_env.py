"""Integration tests for WebTaskEnv fixture environments."""

import webgyms


class TestWebClickEnv:
    def test_reset_and_step(self, click_env):
        obs, info = click_env.reset(seed=42)
        assert obs["screenshot"].shape == (800, 1280, 3)
        assert obs["url"].startswith("http://127.0.0.1")
        assert "task" in info
        assert "difficulty" in info

        obs, reward, term, trunc, info = click_env.step(
            {"type": 0, "x": 640, "y": 400, "text": ""}
        )
        assert isinstance(reward, float)

    def test_json_string_input(self, click_env):
        click_env.reset(seed=0)
        obs, reward, term, trunc, info = click_env.step(
            '{"action":"page.click","params":{"x":640,"y":400}}'
        )
        assert info["action"] == "page.click"

    def test_multi_episode_reset(self, click_env):
        for ep in range(3):
            obs, info = click_env.reset(seed=ep)
            assert obs["screenshot"].shape == (800, 1280, 3)
            click_env.step(click_env.action_space.sample())

    def test_truncation_at_max_steps(self, click_env):
        click_env.reset(seed=0)
        for step in range(10):
            obs, reward, term, trunc, info = click_env.step(
                {"type": 0, "x": 0, "y": 0, "text": ""}
            )
            if term or trunc:
                break
        assert trunc is True  # WebClick-v0 max_steps=5


class TestAllFixtureEnvs:
    def test_web_type(self):
        env = webgyms.make("WebType-v0")
        obs, info = env.reset(seed=42)
        assert obs["screenshot"].shape == (800, 1280, 3)
        assert "Fill in" in info["task"]
        env.close()

    def test_web_search(self):
        env = webgyms.make("WebSearch-v0")
        obs, info = env.reset(seed=42)
        assert "SearchGyms" in obs["html"]
        env.close()

    def test_web_nav(self):
        env = webgyms.make("WebNav-v0")
        obs, info = env.reset(seed=42)
        assert "<nav>" in obs["html"]
        env.close()
