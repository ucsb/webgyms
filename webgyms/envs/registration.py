"""Environment registry — webgyms.make("WebClick-v0")."""

import gymnasium

_REGISTERED = False


def _register_all():
    global _REGISTERED
    if _REGISTERED:
        return

    # Task environments (self-hosted fixtures, deterministic reward)
    gymnasium.register(id="WebClick-v0", entry_point="webgyms.envs.task_env:WebClickEnv")
    gymnasium.register(id="WebType-v0", entry_point="webgyms.envs.task_env:WebTypeEnv")
    gymnasium.register(id="WebSearch-v0", entry_point="webgyms.envs.task_env:WebSearchEnv")
    gymnasium.register(id="WebNav-v0", entry_point="webgyms.envs.task_env:WebNavEnv")

    # Live web environments (real websites, verification-based reward)
    gymnasium.register(id="WebLive-v0", entry_point="webgyms.envs.live_env:WebLiveEnv")

    # Open-ended environments (any URL, user-defined reward)
    gymnasium.register(id="WebBrowse-v0", entry_point="webgyms.envs.browse:WebBrowseEnv")
    gymnasium.register(id="WebDemo-v0", entry_point="webgyms.envs.demo:WebDemoEnv")

    _REGISTERED = True


def make(env_id: str, **kwargs):
    """Create a WebGyms environment by ID."""
    _register_all()
    return gymnasium.make(env_id, **kwargs)
