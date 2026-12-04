"""Environment registry — webgyms.make("WebBrowse-v0")."""

import gymnasium

_REGISTERED = False


def _register_all():
    global _REGISTERED
    if _REGISTERED:
        return
    gymnasium.register(id="WebBrowse-v0", entry_point="webgyms.envs.browse:WebBrowseEnv")
    gymnasium.register(id="WebSearch-v0", entry_point="webgyms.envs.browse:WebBrowseEnv",
                       kwargs={"default_url": "https://www.google.com"})
    gymnasium.register(id="WebForm-v0", entry_point="webgyms.envs.browse:WebBrowseEnv",
                       kwargs={"default_url": "https://httpbin.org/forms/post"})
    gymnasium.register(id="WebNavigate-v0", entry_point="webgyms.envs.browse:WebBrowseEnv",
                       kwargs={"default_url": "https://en.wikipedia.org"})
    gymnasium.register(id="WebDemo-v0", entry_point="webgyms.envs.demo:WebDemoEnv")
    _REGISTERED = True


def make(env_id: str, **kwargs):
    """Create a WebGyms environment by ID."""
    _register_all()
    return gymnasium.make(env_id, **kwargs)
