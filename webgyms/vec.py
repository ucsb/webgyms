"""
Parallel browser environments using threads.

Gymnasium's AsyncVectorEnv uses shared memory which can't handle
raw HTML strings. We use threads instead — each thread runs its
own browser, no serialization needed.

    from webgyms.vec import make_vec

    envs = make_vec("Web-v0", num_envs=4, reward_fn=my_reward)
    obs_list = envs.reset(options={"url": "https://en.wikipedia.org", "task": "test"})

    for step in range(10):
        actions = [envs.action_space.sample() for _ in range(num_envs)]
        results = envs.step(actions)

    envs.close()
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from typing import Optional

import webgyms


class VecWebEnv:
    """
    N parallel browser environments running in threads.

    Each env is a full browser instance. Actions execute in parallel.
    """

    def __init__(self, env_id: str, num_envs: int = 4, **env_kwargs):
        self.num_envs = num_envs
        self._envs = [webgyms.make(env_id, **env_kwargs) for _ in range(num_envs)]
        self._pool = ThreadPoolExecutor(max_workers=num_envs)
        self.action_space = self._envs[0].action_space

    def reset(self, **kwargs) -> list[tuple[dict, dict]]:
        """Reset all environments in parallel."""
        def _reset(env):
            return env.reset(**kwargs)
        return list(self._pool.map(_reset, self._envs))

    def step(self, actions: list[dict]) -> list[tuple[dict, float, bool, bool, dict]]:
        """Execute actions in all environments in parallel."""
        def _step(args):
            env, action = args
            return env.step(action)
        return list(self._pool.map(_step, zip(self._envs, actions)))

    def close(self):
        """Close all environments."""
        for env in self._envs:
            env.close()
        self._pool.shutdown(wait=False)

    def __len__(self):
        return self.num_envs


def make_vec(env_id: str, num_envs: int = 4, **env_kwargs) -> VecWebEnv:
    """
    Create N parallel browser environments.

        envs = make_vec("Web-v0", num_envs=8, reward_fn=my_reward)
        results = envs.reset(options={"url": "https://google.com", "task": "search"})
        results = envs.step([env.action_space.sample() for _ in range(8)])
        envs.close()
    """
    return VecWebEnv(env_id, num_envs, **env_kwargs)
