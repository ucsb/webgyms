"""Integration tests for Browser — requires Playwright."""

import asyncio

import numpy as np


class TestBrowserLifecycle:
    def test_launch_and_close(self, browser, event_loop):
        assert browser.is_launched
        assert browser.tab_count == 1

    def test_screenshot(self, browser, event_loop, fixture_server):
        fixture_server.set_page("<html><body>Test</body></html>")
        event_loop.run_until_complete(browser.goto(fixture_server.url))
        img = event_loop.run_until_complete(browser.screenshot())
        assert img.shape == (800, 1280, 3)
        assert img.dtype == np.uint8


class TestBrowserActions:
    def test_click(self, browser, event_loop, fixture_server):
        fixture_server.set_page("<html><body>Test</body></html>")
        event_loop.run_until_complete(browser.goto(fixture_server.url))
        event_loop.run_until_complete(browser.click(640, 400))

    def test_double_click(self, browser, event_loop, fixture_server):
        fixture_server.set_page("<html><body>Test</body></html>")
        event_loop.run_until_complete(browser.goto(fixture_server.url))
        event_loop.run_until_complete(browser.double_click(640, 400))

    def test_right_click(self, browser, event_loop, fixture_server):
        fixture_server.set_page("<html><body>Test</body></html>")
        event_loop.run_until_complete(browser.goto(fixture_server.url))
        event_loop.run_until_complete(browser.right_click(640, 400))

    def test_hover(self, browser, event_loop, fixture_server):
        fixture_server.set_page("<html><body>Test</body></html>")
        event_loop.run_until_complete(browser.goto(fixture_server.url))
        event_loop.run_until_complete(browser.hover(100, 100))

    def test_drag(self, browser, event_loop, fixture_server):
        fixture_server.set_page("<html><body>Test</body></html>")
        event_loop.run_until_complete(browser.goto(fixture_server.url))
        event_loop.run_until_complete(browser.drag(100, 100, 500, 500))

    def test_type_and_press(self, browser, event_loop, fixture_server):
        fixture_server.set_page('<html><body><input id="i" autofocus></body></html>')
        event_loop.run_until_complete(browser.goto(fixture_server.url))
        event_loop.run_until_complete(browser.type_text("hello"))
        event_loop.run_until_complete(browser.press_key("Enter"))

    def test_scroll(self, browser, event_loop, fixture_server):
        fixture_server.set_page("<html><body style='height:5000px'>Tall</body></html>")
        event_loop.run_until_complete(browser.goto(fixture_server.url))
        event_loop.run_until_complete(browser.scroll(640, 400, 300))

    def test_scroll_horizontal(self, browser, event_loop, fixture_server):
        fixture_server.set_page("<html><body style='width:5000px'>Wide</body></html>")
        event_loop.run_until_complete(browser.goto(fixture_server.url))
        event_loop.run_until_complete(browser.scroll_horizontal(640, 400, 300))


class TestBrowserObservation:
    def test_content(self, browser, event_loop, fixture_server):
        fixture_server.set_page("<html><body>Hello World</body></html>")
        event_loop.run_until_complete(browser.goto(fixture_server.url))
        html = event_loop.run_until_complete(browser.content())
        assert "Hello World" in html

    def test_is_loading(self, browser, event_loop, fixture_server):
        fixture_server.set_page("<html><body>Done</body></html>")
        event_loop.run_until_complete(browser.goto(fixture_server.url))
        loading = event_loop.run_until_complete(browser.is_loading())
        assert loading is False

    def test_evaluate(self, browser, event_loop, fixture_server):
        fixture_server.set_page("<html><body>Test</body></html>")
        event_loop.run_until_complete(browser.goto(fixture_server.url))
        result = event_loop.run_until_complete(browser.evaluate("() => 1 + 1"))
        assert result == 2


class TestBrowserTabs:
    def test_new_tab(self, browser, event_loop):
        idx = event_loop.run_until_complete(browser.new_tab())
        assert idx == 1
        assert browser.tab_count == 2
        assert browser.active_tab == 1

    def test_switch_tab(self, browser, event_loop, fixture_server):
        fixture_server.set_page("<html><body>Page 1</body></html>")
        event_loop.run_until_complete(browser.goto(fixture_server.url))

        event_loop.run_until_complete(browser.new_tab())
        fixture_server.set_page("<html><body>Page 2</body></html>")
        event_loop.run_until_complete(browser.goto(fixture_server.url))

        event_loop.run_until_complete(browser.switch_tab(0))
        html = event_loop.run_until_complete(browser.content())
        assert "Page 1" in html

        event_loop.run_until_complete(browser.switch_tab(1))
        html = event_loop.run_until_complete(browser.content())
        assert "Page 2" in html

    def test_close_tab(self, browser, event_loop):
        event_loop.run_until_complete(browser.new_tab())
        assert browser.tab_count == 2
        event_loop.run_until_complete(browser.close_tab())
        assert browser.tab_count == 1

    def test_cannot_close_last_tab(self, browser, event_loop):
        import pytest
        with pytest.raises(RuntimeError, match="Cannot close the last tab"):
            event_loop.run_until_complete(browser.close_tab())


class TestBrowserNavigation:
    def test_go_back_forward(self, browser, event_loop, fixture_server):
        fixture_server.set_page("<html><body>Page A</body></html>")
        event_loop.run_until_complete(browser.goto(fixture_server.url))
        url_a = browser.url

        fixture_server.set_page("<html><body>Page B</body></html>")
        event_loop.run_until_complete(browser.goto(fixture_server.url))

        event_loop.run_until_complete(browser.go_back())
        event_loop.run_until_complete(browser.go_forward())

    def test_reload(self, browser, event_loop, fixture_server):
        fixture_server.set_page("<html><body>Reload Me</body></html>")
        event_loop.run_until_complete(browser.goto(fixture_server.url))
        event_loop.run_until_complete(browser.reload())
        html = event_loop.run_until_complete(browser.content())
        assert "Reload Me" in html


class TestBrowserStorage:
    def test_local_storage(self):
        """Self-contained test — localStorage needs a stable page context."""
        from webgyms.browser import Browser
        from webgyms.tasks.server import FixtureServer

        loop = asyncio.new_event_loop()
        server = FixtureServer()
        server.set_page("<html><body>Storage</body></html>")
        b = Browser(engine="chromium", headless=True, viewport=(1280, 800))
        loop.run_until_complete(b.launch())
        loop.run_until_complete(b.goto(server.url))
        loop.run_until_complete(asyncio.sleep(0.5))

        # Set + verify via single evaluate to avoid timing issues
        result = loop.run_until_complete(b.page.evaluate("""() => {
            localStorage.setItem('key', 'value');
            return localStorage.getItem('key');
        }"""))
        assert result == "value"

        # Verify clear
        loop.run_until_complete(b.clear_storage())
        ls = loop.run_until_complete(b.get_local_storage())
        assert "key" not in ls

        loop.run_until_complete(b.close())
        server.close()
        loop.close()

    def test_cookies(self, browser, event_loop, fixture_server):
        fixture_server.set_page("<html><body>Cookies</body></html>")
        event_loop.run_until_complete(browser.goto(fixture_server.url))
        event_loop.run_until_complete(browser.set_cookie("test", "val"))
        cookies = event_loop.run_until_complete(browser.get_cookies())
        assert any(c["name"] == "test" for c in cookies)
        event_loop.run_until_complete(browser.delete_cookies())
        cookies = event_loop.run_until_complete(browser.get_cookies())
        assert not any(c["name"] == "test" for c in cookies)


class TestBrowserHistory:
    def test_record_and_clear(self, browser, event_loop, fixture_server):
        fixture_server.set_page("<html><body>History</body></html>")
        event_loop.run_until_complete(browser.goto(fixture_server.url))
        assert len(browser.get_history()) >= 1
        browser.clear_history()
        assert len(browser.get_history()) == 0
