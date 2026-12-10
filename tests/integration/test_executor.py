"""Integration tests for executor.py — execute_action with real browser."""

from webgyms.executor import execute_action


class TestExecuteMouseActions:
    def test_click_returns_cursor(self, browser, event_loop, fixture_server):
        fixture_server.set_page("<html><body>Click</body></html>")
        event_loop.run_until_complete(browser.goto(fixture_server.url))
        pos = event_loop.run_until_complete(execute_action(browser, "page.click", x=640, y=400))
        assert pos == (640, 400)

    def test_hover_returns_cursor(self, browser, event_loop, fixture_server):
        fixture_server.set_page("<html><body>Hover</body></html>")
        event_loop.run_until_complete(browser.goto(fixture_server.url))
        pos = event_loop.run_until_complete(execute_action(browser, "page.hover", x=100, y=200))
        assert pos == (100, 200)

    def test_drag_returns_destination(self, browser, event_loop, fixture_server):
        fixture_server.set_page("<html><body>Drag</body></html>")
        event_loop.run_until_complete(browser.goto(fixture_server.url))
        pos = event_loop.run_until_complete(
            execute_action(browser, "page.drag", x=100, y=100, extra={"to_x": 500, "to_y": 500})
        )
        assert pos == (500, 500)


class TestExecuteKeyboardActions:
    def test_type(self, browser, event_loop, fixture_server):
        fixture_server.set_page('<html><body><input id="i" autofocus></body></html>')
        event_loop.run_until_complete(browser.goto(fixture_server.url))
        result = event_loop.run_until_complete(execute_action(browser, "page.type", text="hello"))
        assert result is None  # keyboard actions don't return cursor

    def test_press(self, browser, event_loop, fixture_server):
        fixture_server.set_page('<html><body><input autofocus></body></html>')
        event_loop.run_until_complete(browser.goto(fixture_server.url))
        result = event_loop.run_until_complete(execute_action(browser, "page.press", text="Enter"))
        assert result is None


class TestExecuteNavigationActions:
    def test_goto(self, browser, event_loop, fixture_server):
        fixture_server.set_page("<html><body>Target</body></html>")
        event_loop.run_until_complete(
            execute_action(browser, "browser.goto", text=fixture_server.url)
        )
        html = event_loop.run_until_complete(browser.content())
        assert "Target" in html

    def test_back_forward(self, browser, event_loop, fixture_server):
        fixture_server.set_page("<html><body>A</body></html>")
        event_loop.run_until_complete(browser.goto(fixture_server.url))
        fixture_server.set_page("<html><body>B</body></html>")
        event_loop.run_until_complete(browser.goto(fixture_server.url))
        event_loop.run_until_complete(execute_action(browser, "browser.back"))
        event_loop.run_until_complete(execute_action(browser, "browser.forward"))


class TestExecuteTabActions:
    def test_new_tab(self, browser, event_loop):
        assert browser.tab_count == 1
        event_loop.run_until_complete(execute_action(browser, "browser.new_tab"))
        assert browser.tab_count == 2

    def test_switch_tab(self, browser, event_loop):
        event_loop.run_until_complete(execute_action(browser, "browser.new_tab"))
        event_loop.run_until_complete(execute_action(browser, "browser.switch_tab", text="0"))
        assert browser.active_tab == 0

    def test_close_tab(self, browser, event_loop):
        event_loop.run_until_complete(execute_action(browser, "browser.new_tab"))
        event_loop.run_until_complete(execute_action(browser, "browser.close_tab"))
        assert browser.tab_count == 1

    def test_close_last_tab_is_safe(self, browser, event_loop):
        """Closing the last tab via executor is a no-op, not an error."""
        event_loop.run_until_complete(execute_action(browser, "browser.close_tab"))
        assert browser.tab_count == 1


class TestExecuteControlActions:
    def test_wait_returns_none(self, browser, event_loop):
        result = event_loop.run_until_complete(execute_action(browser, "wait"))
        assert result is None

    def test_done_returns_none(self, browser, event_loop):
        result = event_loop.run_until_complete(execute_action(browser, "done", text="finished"))
        assert result is None

    def test_noop_returns_none(self, browser, event_loop):
        result = event_loop.run_until_complete(execute_action(browser, "noop"))
        assert result is None
