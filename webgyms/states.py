"""
Lifecycle state machines for Browser and Environment.

These use the guardian pattern — they validate transitions and raise on
illegal ones, but do NOT drive side effects (browser launch, page navigation).
The actual work stays in Browser and Env methods.

    from webgyms.states import BrowserState, EnvironmentState

    # Browser: idle → launched → closed
    bs = BrowserState()
    bs.send("launch")
    bs.configuration  # → {launched}

    # Environment: created → ready ⇄ episode_done → closed
    es = EnvironmentState()
    es.send("reset")     # created → ready
    es.send("step")      # ready → ready
    es.send("end_episode")  # ready → episode_done
    es.send("reset")     # episode_done → ready
    es.send("close")     # → closed
"""

from statemachine import StateMachine, State


class BrowserState(StateMachine):
    """Tracks browser lifecycle: idle → launched → closed."""

    idle = State(initial=True)
    launched = State()
    closed = State(final=True)

    launch = idle.to(launched)
    close = launched.to(closed) | idle.to(closed)


class EnvironmentState(StateMachine):
    """Tracks environment episode lifecycle.

    Prevents:
        - step() before reset()
        - step() after close()
        - reset() after close()
    """

    created = State(initial=True)
    ready = State()
    episode_done = State()
    closed = State(final=True)

    # Events
    reset = created.to(ready) | ready.to(ready) | episode_done.to(ready)
    step = ready.to(ready)
    end_episode = ready.to(episode_done)
    close = created.to(closed) | ready.to(closed) | episode_done.to(closed)
