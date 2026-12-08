"""Environment registry."""

import gymnasium

_REGISTERED = False


def _register_all():
    global _REGISTERED
    if _REGISTERED:
        return

    # Real browser — any URL, any task
    gymnasium.register(id="Web-v0", entry_point="webgyms.envs.web_env:WebEnv")

    # Fixture environments — deterministic HTML, fast, reproducible
    gymnasium.register(id="WebClick-v0", entry_point="webgyms.envs.task_env:WebClickEnv")
    gymnasium.register(id="WebType-v0", entry_point="webgyms.envs.task_env:WebTypeEnv")
    gymnasium.register(id="WebSearch-v0", entry_point="webgyms.envs.task_env:WebSearchEnv")
    gymnasium.register(id="WebNav-v0", entry_point="webgyms.envs.task_env:WebNavEnv")

    _REGISTERED = True


def make(env_id: str, **kwargs):
    """Create a WebGyms environment."""
    _register_all()
    return gymnasium.make(env_id, **kwargs)
