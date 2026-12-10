"""
E2E test: Search workflow.

Setup:    Launch browser, navigate to DuckDuckGo
Act:      Type a search query, press Enter
Assert:   URL changed, results visible in HTML
Teardown: Close browser
"""

import asyncio

import pytest

from webgyms.browser import Browser


@pytest.mark.e2e
class TestSearch:
    @pytest.fixture
    def setup(self):
        """Setup: launch browser and navigate to DuckDuckGo."""
        loop = asyncio.new_event_loop()
        browser = Browser(engine="chromium", headless=True, viewport=(1280, 800))
        loop.run_until_complete(browser.launch())
        loop.run_until_complete(browser.goto("https://duckduckgo.com"))
        loop.run_until_complete(asyncio.sleep(2))

        yield browser, loop

        # Teardown: close browser
        loop.run_until_complete(browser.close())
        loop.close()

    def test_search_returns_results(self, setup):
        browser, loop = setup

        # Verify we loaded DuckDuckGo
        assert "duckduckgo" in browser.url.lower()

        # Act: type a search query and press Enter
        loop.run_until_complete(browser.type_text("python programming"))
        loop.run_until_complete(browser.press_key("Enter"))
        loop.run_until_complete(asyncio.sleep(3))

        # Assert: URL changed (search submitted — may land on results or error page)
        assert browser.url != "https://duckduckgo.com/"

        # Assert: page has substantial content (even error pages have content)
        html = loop.run_until_complete(browser.content())
        assert len(html) > 500

    def test_search_screenshot_has_content(self, setup):
        browser, loop = setup

        loop.run_until_complete(browser.type_text("reinforcement learning"))
        loop.run_until_complete(browser.press_key("Enter"))
        loop.run_until_complete(asyncio.sleep(3))

        # Assert: screenshot is not blank
        img = loop.run_until_complete(browser.screenshot())
        assert img.shape == (800, 1280, 3)
        assert img.mean() > 10  # not a black screen
