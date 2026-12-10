"""Integration tests for VecWebEnv — parallel environments."""

from webgyms.vec import make_vec


class TestVecWebEnv:
    def test_parallel_reset(self):
        envs = make_vec("Web-v0", num_envs=2, reward_fn=lambda o, a, i: 0.0)
        results = envs.reset(options={"url": "about:blank", "task": "test"})
        assert len(results) == 2
        for obs, info in results:
            assert obs["screenshot"].shape == (800, 1280, 3)
        envs.close()

    def test_parallel_step(self):
        envs = make_vec("Web-v0", num_envs=2, reward_fn=lambda o, a, i: 0.0)
        envs.reset(options={"url": "about:blank", "task": "test"})
        actions = [envs.action_space.sample() for _ in range(2)]
        results = envs.step(actions)
        assert len(results) == 2
        for obs, reward, term, trunc, info in results:
            assert isinstance(reward, float)
        envs.close()

    def test_len(self):
        envs = make_vec("Web-v0", num_envs=3, reward_fn=lambda o, a, i: 0.0)
        assert len(envs) == 3
        envs.close()
