"""
E2E test: Form interaction workflow.

Setup:    Launch browser, serve a fixture form page
Act:      Click input field, type text
Assert:   Field value matches via JS evaluation
Teardown: Close browser and server
"""

import asyncio

import pytest

from webgyms.browser import Browser
from webgyms.tasks.server import FixtureServer


FORM_HTML = """<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>Test Form</title></head>
<body>
<form>
  <label for="name">Name</label>
  <input id="name" name="name" type="text" style="padding:10px; font-size:16px; margin:20px;">
  <label for="email">Email</label>
  <input id="email" name="email" type="email" style="padding:10px; font-size:16px; margin:20px;">
  <button type="submit" id="submit">Submit</button>
</form>
<script>
window.__webgyms_check = () => JSON.stringify({
  name: document.getElementById('name').value,
  email: document.getElementById('email').value,
});
</script>
</body></html>"""


class TestForm:
    @pytest.fixture
    def setup(self):
        """Setup: launch browser + fixture server with form page."""
        loop = asyncio.new_event_loop()
        server = FixtureServer()
        server.set_page(FORM_HTML)
        browser = Browser(engine="chromium", headless=True, viewport=(1280, 800))
        loop.run_until_complete(browser.launch())
        loop.run_until_complete(browser.goto(server.url))
        loop.run_until_complete(asyncio.sleep(1))

        yield browser, loop, server

        # Teardown
        loop.run_until_complete(browser.close())
        server.close()
        loop.close()

    def test_type_into_field(self, setup):
        browser, loop, server = setup

        # Act: click the name input and type
        loop.run_until_complete(browser.click(200, 50))
        loop.run_until_complete(asyncio.sleep(0.3))
        loop.run_until_complete(browser.type_text("Alice Smith"))
        loop.run_until_complete(asyncio.sleep(0.3))

        # Assert: field value via JS
        import json
        result = loop.run_until_complete(browser.evaluate("window.__webgyms_check()"))
        state = json.loads(result)
        assert state["name"] == "Alice Smith"

    def test_fill_multiple_fields(self, setup):
        browser, loop, server = setup

        # Act: fill name field
        loop.run_until_complete(browser.click(200, 50))
        loop.run_until_complete(asyncio.sleep(0.3))
        loop.run_until_complete(browser.type_text("Bob"))

        # Act: press Tab to move to email, type
        loop.run_until_complete(browser.press_key("Tab"))
        loop.run_until_complete(asyncio.sleep(0.3))
        loop.run_until_complete(browser.type_text("bob@test.com"))
        loop.run_until_complete(asyncio.sleep(0.3))

        # Assert: both fields filled
        import json
        result = loop.run_until_complete(browser.evaluate("window.__webgyms_check()"))
        state = json.loads(result)
        assert state["name"] == "Bob"
        assert state["email"] == "bob@test.com"

    def test_clear_and_retype(self, setup):
        browser, loop, server = setup

        # Type initial value
        loop.run_until_complete(browser.click(200, 50))
        loop.run_until_complete(asyncio.sleep(0.3))
        loop.run_until_complete(browser.type_text("Wrong"))

        # Clear and retype
        loop.run_until_complete(browser.select_all_and_replace("Correct"))
        loop.run_until_complete(asyncio.sleep(0.3))

        # Assert
        import json
        result = loop.run_until_complete(browser.evaluate("window.__webgyms_check()"))
        state = json.loads(result)
        assert state["name"] == "Correct"
