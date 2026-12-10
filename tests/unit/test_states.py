"""Unit tests for states.py — lifecycle state machines."""

import pytest
from statemachine.exceptions import TransitionNotAllowed

from webgyms.states import BrowserState, EnvironmentState


class TestBrowserState:
    def test_initial_state(self):
        bs = BrowserState()
        assert BrowserState.idle in bs.configuration

    def test_launch(self):
        bs = BrowserState()
        bs.send("launch")
        assert BrowserState.launched in bs.configuration

    def test_close_from_launched(self):
        bs = BrowserState()
        bs.send("launch")
        bs.send("close")
        assert BrowserState.closed in bs.configuration

    def test_close_from_idle(self):
        bs = BrowserState()
        bs.send("close")
        assert BrowserState.closed in bs.configuration

    def test_double_launch_raises(self):
        bs = BrowserState()
        bs.send("launch")
        with pytest.raises(TransitionNotAllowed):
            bs.send("launch")

    def test_launch_after_close_raises(self):
        bs = BrowserState()
        bs.send("launch")
        bs.send("close")
        with pytest.raises(TransitionNotAllowed):
            bs.send("launch")


class TestEnvironmentState:
    def test_initial_state(self):
        es = EnvironmentState()
        assert EnvironmentState.created in es.configuration

    def test_reset_from_created(self):
        es = EnvironmentState()
        es.send("reset")
        assert EnvironmentState.ready in es.configuration

    def test_step_from_ready(self):
        es = EnvironmentState()
        es.send("reset")
        es.send("step")
        assert EnvironmentState.ready in es.configuration

    def test_end_episode(self):
        es = EnvironmentState()
        es.send("reset")
        es.send("step")
        es.send("end_episode")
        assert EnvironmentState.episode_done in es.configuration

    def test_reset_from_episode_done(self):
        es = EnvironmentState()
        es.send("reset")
        es.send("end_episode")
        es.send("reset")
        assert EnvironmentState.ready in es.configuration

    def test_mid_episode_reset(self):
        es = EnvironmentState()
        es.send("reset")
        es.send("step")
        es.send("reset")  # re-reset mid-episode
        assert EnvironmentState.ready in es.configuration

    def test_close_from_ready(self):
        es = EnvironmentState()
        es.send("reset")
        es.send("close")
        assert EnvironmentState.closed in es.configuration

    def test_close_from_created(self):
        es = EnvironmentState()
        es.send("close")
        assert EnvironmentState.closed in es.configuration

    def test_close_from_episode_done(self):
        es = EnvironmentState()
        es.send("reset")
        es.send("end_episode")
        es.send("close")
        assert EnvironmentState.closed in es.configuration

    # -- Invalid transitions --

    def test_step_before_reset_raises(self):
        es = EnvironmentState()
        with pytest.raises(TransitionNotAllowed):
            es.send("step")

    def test_step_after_episode_done_raises(self):
        es = EnvironmentState()
        es.send("reset")
        es.send("end_episode")
        with pytest.raises(TransitionNotAllowed):
            es.send("step")

    def test_step_after_close_raises(self):
        es = EnvironmentState()
        es.send("close")
        with pytest.raises(TransitionNotAllowed):
            es.send("step")

    def test_reset_after_close_raises(self):
        es = EnvironmentState()
        es.send("close")
        with pytest.raises(TransitionNotAllowed):
            es.send("reset")
