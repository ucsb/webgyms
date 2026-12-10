"""
E2E test: Human mode — visible browser window.

Setup:    Launch browser in visible mode (headless=False)
Act:      Navigate to Google, move cursor, type in search bar
Assert:   Page loads, search works
Teardown: Close browser

Run with: pytest tests/e2e/test_human_mode.py -v -s
The -s flag shows print output so you can follow along.
"""

import asyncio
import time

import pytest

from webgyms.browser import Browser


@pytest.mark.e2e
class TestHumanMode:
    @pytest.fixture
    def setup(self):
        """Setup: launch VISIBLE browser."""
        loop = asyncio.new_event_loop()
        browser = Browser(engine="chromium", headless=False, viewport=(1280, 800))
        loop.run_until_complete(browser.launch())

        yield browser, loop

        # Teardown
        print("\n  Closing browser...")
        loop.run_until_complete(browser.close())
        loop.close()

    def test_visible_google_search(self, setup):
        """Watch the browser: open Google, move cursor, type, see results."""
        browser, loop = setup

        # Navigate to Google
        print("\n  Opening Google...")
        loop.run_until_complete(browser.goto("https://www.google.com"))
        loop.run_until_complete(asyncio.sleep(2))
        assert "google" in browser.url.lower()

        # Move cursor around the page visibly
        print("  Moving cursor...")
        for x in range(200, 800, 100):
            loop.run_until_complete(browser.hover(x, 400))
            loop.run_until_complete(asyncio.sleep(0.1))

        # Click the search box (approximate coordinates)
        print("  Clicking search box...")
        loop.run_until_complete(browser.click(640, 340))
        loop.run_until_complete(asyncio.sleep(1))

        # Type a search query
        print("  Typing search query...")
        loop.run_until_complete(browser.type_text("webgyms reinforcement learning"))
        loop.run_until_complete(asyncio.sleep(1))

        # Press Enter to search
        print("  Pressing Enter...")
        loop.run_until_complete(browser.press_key("Enter"))
        loop.run_until_complete(asyncio.sleep(3))

        # Verify results page loaded
        html = loop.run_until_complete(browser.content())
        assert len(html) > 1000
        print(f"  Results page loaded: {browser.url[:80]}")

        # Take a screenshot
        img = loop.run_until_complete(browser.screenshot())
        assert img.shape == (800, 1280, 3)
        print(f"  Screenshot: {img.shape}")

    def test_visible_tab_management(self, setup):
        """Watch the browser: open tabs, switch between them."""
        browser, loop = setup

        # Open Wikipedia
        print("\n  Opening Wikipedia...")
        loop.run_until_complete(browser.goto("https://en.wikipedia.org"))
        loop.run_until_complete(asyncio.sleep(2))
        assert browser.tab_count == 1

        # Open a new tab
        print("  Opening new tab...")
        loop.run_until_complete(browser.new_tab())
        loop.run_until_complete(asyncio.sleep(1))
        assert browser.tab_count == 2

        # Navigate second tab to DuckDuckGo
        print("  Navigating to DuckDuckGo in tab 2...")
        loop.run_until_complete(browser.goto("https://duckduckgo.com"))
        loop.run_until_complete(asyncio.sleep(2))

        # Switch back to first tab (Wikipedia)
        print("  Switching to tab 1 (Wikipedia)...")
        loop.run_until_complete(browser.switch_tab(0))
        loop.run_until_complete(asyncio.sleep(1))
        assert "wikipedia" in browser.url.lower()

        # Switch to second tab (DuckDuckGo)
        print("  Switching to tab 2 (DuckDuckGo)...")
        loop.run_until_complete(browser.switch_tab(1))
        loop.run_until_complete(asyncio.sleep(1))
        assert "duckduckgo" in browser.url.lower()

        # Close second tab
        print("  Closing tab 2...")
        loop.run_until_complete(browser.close_tab())
        loop.run_until_complete(asyncio.sleep(1))
        assert browser.tab_count == 1
        assert "wikipedia" in browser.url.lower()

        print("  Tab management complete.")
