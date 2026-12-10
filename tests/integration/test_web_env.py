"""Integration tests for WebEnv (Web-v0)."""

import json

import numpy as np
import pytest

import webgyms


class TestWebEnvLifecycle:
    def test_reset_and_step(self, web_env):
        obs, info = web_env.reset(options={"url": "about:blank", "task": "test"})
        assert obs["screenshot"].shape == (800, 1280, 3)
        assert isinstance(obs["html"], str)
        assert isinstance(obs["url"], str)
        assert obs["cursor"].shape == (2,)
        assert obs["viewport"].shape == (2,)
        assert "task" in info

        action = web_env.action_space.sample()
        obs, reward, term, trunc, info = web_env.step(action)
        assert isinstance(reward, float)

    def test_no_reward_raises(self):
        env = webgyms.make("Web-v0")
        env.reset(options={"url": "about:blank"})
        with pytest.raises(ValueError, match="No reward function"):
            env.step(env.action_space.sample())
        env.close()

    def test_done_terminates(self, web_env):
        web_env.reset(options={"url": "about:blank", "task": "test"})
        actions = web_env.unwrapped.actions
        obs, reward, term, trunc, info = web_env.step(
            {"type": actions["done"].id, "x": 0, "y": 0, "text": "done"}
        )
        assert term is True

    def test_truncation(self):
        env = webgyms.make("Web-v0", reward_fn=lambda o, a, i: 0.0, max_steps=3)
        env.reset(options={"url": "about:blank", "task": "test"})
        # Use page.click (not random sample) to avoid hitting "done" action
        click_id = env.unwrapped.actions["page.click"].id
        for _ in range(3):
            obs, reward, term, trunc, info = env.step(
                {"type": click_id, "x": 640, "y": 400, "text": ""}
            )
        assert trunc is True
        env.close()

    def test_double_close_is_safe(self, web_env):
        web_env.reset(options={"url": "about:blank", "task": "test"})
        web_env.close()
        web_env.close()  # should not raise


class TestWebEnvObservation:
    def test_json_fields_parse(self, web_env):
        obs, _ = web_env.reset(options={"url": "about:blank", "task": "test"})
        json.loads(obs["cookies"])
        json.loads(obs["local_storage"])
        json.loads(obs["session_storage"])
        json.loads(obs["history"])

    def test_llm_string_input(self, web_env):
        web_env.reset(options={"url": "about:blank", "task": "test"})
        obs, reward, term, trunc, info = web_env.step(
            '{"action": "page.click", "params": {"x": 100, "y": 100}}'
        )
        assert info["action"] == "page.click"


class TestWebEnvActionSet:
    def test_desktop_action_set(self):
        env = webgyms.make("Web-v0", reward_fn=lambda o, a, i: 0.0, action_set="desktop")
        env.reset(options={"url": "about:blank", "task": "test"})
        assert len(env.unwrapped.actions) == len(webgyms.DESKTOP)
        env.close()

    def test_custom_action_space(self):
        from webgyms.actions import ActionSpace
        custom = ActionSpace(names=["page.click", "page.type", "done"])
        env = webgyms.make("Web-v0", reward_fn=lambda o, a, i: 0.0, action_set=custom)
        env.reset(options={"url": "about:blank", "task": "test"})
        assert len(env.unwrapped.actions) == 3
        env.close()
