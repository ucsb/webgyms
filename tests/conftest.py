"""Shared pytest fixtures for webgyms tests."""

import asyncio
import warnings

import pytest

import webgyms
from webgyms.browser import Browser
from webgyms.tasks.server import FixtureServer

# Suppress statemachine deprecation warnings globally
warnings.filterwarnings("ignore", category=DeprecationWarning, module="statemachine")


# ── Async helpers ─────────────────────────────────

@pytest.fixture
def event_loop():
    """Provide an asyncio event loop, closed after test."""
    loop = asyncio.new_event_loop()
    yield loop
    loop.close()


# ── Browser ───────────────────────────────────────

@pytest.fixture
def browser(event_loop):
    """Launch a headless Chromium browser, close after test."""
    b = Browser(engine="chromium", headless=True, viewport=(1280, 800))
    event_loop.run_until_complete(b.launch())
    yield b
    event_loop.run_until_complete(b.close())


# ── Fixture server ────────────────────────────────

@pytest.fixture
def fixture_server():
    """Start a local fixture server, close after test."""
    server = FixtureServer()
    yield server
    server.close()


# ── Environments ──────────────────────────────────

@pytest.fixture
def web_env():
    """Create a Web-v0 env with no-op reward, close after test."""
    env = webgyms.make("Web-v0", reward_fn=lambda obs, action, info: 0.0)
    yield env
    env.close()


@pytest.fixture
def click_env():
    """Create a WebClick-v0 env, close after test."""
    env = webgyms.make("WebClick-v0")
    yield env
    env.close()
