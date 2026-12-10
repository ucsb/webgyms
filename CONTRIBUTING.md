# Contributing to WebGyms

Thanks for your interest in contributing! WebGyms is an open-source project and we welcome contributions of all kinds.

## Getting Started

### 1. Fork and clone

```bash
git clone https://github.com/<your-username>/webgyms.git
cd webgyms
```

### 2. Set up development environment

```bash
python -m venv venv
source venv/bin/activate    # or venv\Scripts\activate on Windows
pip install -e ".[dev]"
playwright install chromium
```

### 3. Run the tests

```bash
pytest tests/unit/ -v              # fast, no browser (~0.05s)
pytest tests/integration/ -v       # needs playwright (~45s)
pytest tests/e2e/ -v -s            # real browser + network (~60s)
pytest tests/ -v -m "not e2e"      # skip network-dependent tests
```

## How to Contribute

### Reporting Bugs

Open an [issue](https://github.com/ucsb/webgyms/issues) with:
- What you expected to happen
- What actually happened
- Steps to reproduce
- Your environment (Python version, OS, browser engine)

### Suggesting Features

Open an [issue](https://github.com/ucsb/webgyms/issues) with the `enhancement` label. Describe the use case and why it would be useful.

### Submitting Pull Requests

1. Create a branch from `main`:
   ```bash
   git checkout -b feature/your-feature
   ```

2. Make your changes. Follow the existing code style.

3. Add tests for new functionality:
   - **Unit tests** in `tests/unit/` for pure logic (no browser)
   - **Integration tests** in `tests/integration/` for browser interactions
   - **E2E tests** in `tests/e2e/` for full workflows

4. Run the full test suite:
   ```bash
   pytest tests/unit/ tests/integration/ -v
   ```

5. Commit with a clear message:
   ```bash
   git commit -m "Add support for <feature>"
   ```

6. Push and open a PR against `main`.

## Project Structure

```
webgyms/
  actions/              # Action definitions, registry, presets
    defs.py             # ParamDef, ActionDef dataclasses (leaf — zero deps)
    registry.py         # 45 action registrations, helpers
    space.py            # ActionSpace class, presets
  envs/                 # Gymnasium environments
    web_env.py          # Web-v0 — real browser, custom reward
    task_env.py         # Fixture environments (WebClick, WebType, etc.)
  tasks/                # Task generators and HTML fixtures
  browser.py            # Playwright browser with tab management
  executor.py           # Centralized action dispatch
  states.py             # Lifecycle state machines
  schema.py             # LLM action parsing
  spaces.py             # Gymnasium action space
  cli.py                # CLI tools
  vec.py                # Parallel environments
tests/
  unit/                 # No browser, no network
  integration/          # Browser + localhost
  e2e/                  # Real sites + visible browser
  conftest.py           # Shared fixtures
```

### Dependency Layers

Changes should respect the dependency hierarchy:

```
Layer 0 (leaf):   actions/defs.py, states.py         (zero internal imports)
Layer 1:          actions/registry.py                  (imports defs)
Layer 2:          actions/space.py, executor.py        (imports defs + registry, Browser)
Layer 3:          schema.py, spaces.py                 (imports actions)
Layer 4:          browser.py, envs/*                   (imports everything above)
```

Avoid circular imports. Lower layers should never import from higher layers.

## Code Style

- Python 3.10+, type hints encouraged
- Use `from __future__ import annotations` for forward references
- Dataclasses for data, classes for behavior
- Async for browser operations, sync Gymnasium API wraps with `_run()`
- Tests use pytest with class-based grouping and fixtures from `conftest.py`

## Adding a New Action

1. Register in `webgyms/actions/registry.py` using `_reg()`:
   ```python
   _reg("page.my_action", "page", (_P("x", "int"), _P("y", "int")), "Description")
   ```

2. Implement in `webgyms/executor.py`:
   ```python
   elif name == "page.my_action":
       await browser.my_method(x, y)
       return (x, y)  # return cursor for mouse actions, None otherwise
   ```

3. If the action needs a new Browser method, add it to `webgyms/browser.py`.

4. Add tests in `tests/unit/test_actions.py` and `tests/integration/test_executor.py`.

## Adding a New Environment

1. Create the env class in `webgyms/envs/`.
2. Register in `webgyms/envs/registration.py`.
3. Add tests in `tests/integration/`.

## License

By contributing, you agree that your contributions will be licensed under the MIT License.
