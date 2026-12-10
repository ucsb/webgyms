"""
E2E test: Navigation workflow.

Setup:    Launch browser, navigate to Wikipedia
Act:      Click links, use back/forward
Assert:   URL changes, page content updates
Teardown: Close browser
"""

import asyncio

import pytest

from webgyms.browser import Browser


@pytest.mark.e2e
class TestNavigate:
    @pytest.fixture
    def setup(self):
        """Setup: launch browser and navigate to Wikipedia."""
        loop = asyncio.new_event_loop()
        browser = Browser(engine="chromium", headless=True, viewport=(1280, 800))
        loop.run_until_complete(browser.launch())
        loop.run_until_complete(browser.goto("https://en.wikipedia.org/wiki/Main_Page"))
        loop.run_until_complete(asyncio.sleep(2))

        yield browser, loop

        # Teardown
        loop.run_until_complete(browser.close())
        loop.close()

    def test_navigate_via_goto(self, setup):
        browser, loop = setup

        # Verify we're on Wikipedia main page
        assert "wikipedia.org" in browser.url

        # Act: navigate to a known article
        loop.run_until_complete(browser.goto("https://en.wikipedia.org/wiki/Python_(programming_language)"))
        loop.run_until_complete(asyncio.sleep(2))

        # Assert: URL and content updated
        assert "Python" in browser.url
        html = loop.run_until_complete(browser.content())
        assert "programming language" in html.lower()

    def test_back_and_forward(self, setup):
        browser, loop = setup
        first_url = browser.url

        # Navigate away
        loop.run_until_complete(browser.goto("https://en.wikipedia.org/wiki/Penguin"))
        loop.run_until_complete(asyncio.sleep(2))
        assert "Penguin" in browser.url

        # Go back
        loop.run_until_complete(browser.go_back())
        loop.run_until_complete(asyncio.sleep(2))
        assert "Main_Page" in browser.url or browser.url == first_url

        # Go forward
        loop.run_until_complete(browser.go_forward())
        loop.run_until_complete(asyncio.sleep(2))
        assert "Penguin" in browser.url

    def test_page_title_updates(self, setup):
        browser, loop = setup

        loop.run_until_complete(browser.goto("https://en.wikipedia.org/wiki/Mars"))
        loop.run_until_complete(asyncio.sleep(2))

        html = loop.run_until_complete(browser.content())
        assert "Mars" in html
