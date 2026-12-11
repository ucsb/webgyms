"""End-to-end tests through the public JSON action interface using an isolated Chrome profile."""
import json
import time

import pytest

import webgyms


@pytest.fixture
def chrome_env(tmp_path, fixture_server):
    upload = tmp_path / "inputs"
    upload.mkdir()
    (upload / "invoice.txt").write_text("Invoice 42")
    fixture_server.set_page('<title>Invoice</title><input id="ref" autofocus>'
                            '<input type="file" id="attachment"><p>Invoice details for the office</p>')
    env = webgyms.make("Web-v0", viewport=(700, 500), upload_dir=upload,
                       download_dir=tmp_path / "downloads", reward_fn=lambda *_: 0)
    try:
        obs, _ = env.reset(options={"url": fixture_server.url})
        assert env.unwrapped._browser.engine == "chrome"
        assert obs["screenshot"].shape == (500, 700, 3)
        assert env.observation_space.contains(obs)
        yield env, obs, fixture_server.url
    finally:
        env.close()


def step(env, action, **params):
    obs, _, _, _, info = env.step(json.dumps({"action": action, "params": params}))
    assert "action_error" not in info, info
    return json.loads(obs["browser_state"])


def test_tabs_windows_groups(chrome_env):
    env, obs, url = chrome_env
    initial = json.loads(obs["browser_state"])
    first, window = initial["tab"], initial["window"]
    duplicate = step(env, "browser.duplicate_tab")
    other = duplicate["tab"]
    assert other != first and len(duplicate["tabs"]) == 2
    def current(s):
        return next(t for t in s["tabs"] if t["id"] == s["tab"])
    assert current(step(env, "browser.pin_tab"))["pinned"]
    assert not current(step(env, "browser.unpin_tab"))["pinned"]
    assert current(step(env, "browser.mute_tab"))["muted"]
    assert not current(step(env, "browser.unmute_tab"))["muted"]
    assert current(step(env, "browser.move_tab", index=0))["position"] == 0
    assert step(env, "browser.set_zoom", percent=125)["zoom"] == pytest.approx(1.25)
    group = step(env, "browser.group_tab", title="Research")["last_result"]
    step(env, "browser.activate_tab", tab_id=str(first))
    assert current(step(env, "browser.add_tab_to_group", group=str(group)))["group"] == group
    assert step(env, "browser.rename_group", group=str(group), title="Sources")["groups"][0]["title"] == "Sources"
    step(env, "browser.collapse_group", group=str(group))
    assert not step(env, "browser.expand_group", group=str(group))["groups"][0]["collapsed"]
    assert current(step(env, "browser.ungroup_tab"))["group"] == -1
    new = step(env, "browser.new_window")
    second = new["window"]
    assert second != window and len(new["windows"]) == 2
    assert step(env, "browser.switch_window", window=str(window))["window"] == window
    assert step(env, "browser.move_tab_to_window", window=str(second))["window"] == second
    step(env, "browser.set_window_state", state="normal")
    step(env, "browser.resize_window", width=920, height=700)
    after = step(env, "browser.close_window")
    assert after["window"] == window and len(after["windows"]) == 1


def test_bookmarks_downloads_and_input(chrome_env, tmp_path):
    env, _, url = chrome_env
    page = env.unwrapped._browser.page
    run = env.unwrapped._run
    step(env, "page.type", text="revised reference")
    assert run(page.locator("#ref").input_value()) == "revised reference"
    step(env, "page.clear")
    assert run(page.locator("#ref").input_value()) == ""
    run(page.locator("#attachment").focus())
    step(env, "page.upload", file="invoice.txt")
    assert run(page.locator("#attachment").evaluate("e=>e.files[0].name")) == "invoice.txt"
    folder = step(env, "browser.new_bookmark_folder", title="Office")["last_result"]["id"]
    bookmark = step(env, "browser.bookmark")["last_result"]["id"]
    marked = step(env, "browser.rename_bookmark", bookmark=bookmark, title="Invoice draft")["last_result"]
    assert marked["title"] == "Invoice draft"
    assert step(env, "browser.move_bookmark", bookmark=bookmark, folder=folder)["last_result"]["parent"] == folder
    assert step(env, "browser.search_bookmarks", query="Invoice draft")["last_result"][0]["id"] == bookmark
    step(env, "browser.open_bookmark", bookmark=bookmark)
    for item in (bookmark, folder):
        step(env, "browser.remove_bookmark", bookmark=item)
    assert step(env, "browser.search_history", query="Invoice")["last_result"]
    dl = step(env, "browser.download", url=url)["last_result"]
    for _ in range(30):
        downloads = step(env, "browser.list_downloads")["last_result"]
        if any(d["id"] == dl and d["state"] == "complete" for d in downloads):
            break
        time.sleep(.1)
    else:
        pytest.fail(str(downloads))
    assert any(f.is_file() for f in (tmp_path / "downloads").iterdir())
    assert step(env, "browser.forget_download", download=str(dl))["last_result"] == [dl]


def test_transfer_controls(chrome_env):
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    from threading import Thread

    env, _, _ = chrome_env

    class Stream(BaseHTTPRequestHandler):
        def do_GET(self):
            size = 1024 * 1024 * 8
            offset = int(self.headers.get("Range", "bytes=0-")[6:].split("-")[0])
            self.send_response(206 if offset else 200)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Content-Disposition", 'attachment; filename="training.bin"')
            self.send_header("Accept-Ranges", "bytes")
            if offset:
                self.send_header("Content-Range", f"bytes {offset}-{size-1}/{size}")
            self.send_header("Content-Length", str(size-offset))
            self.end_headers()
            try:
                for _ in range(offset, size, 65536):
                    self.wfile.write(bytes(65536))
                    time.sleep(.06)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def log_message(self, *args):
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), Stream) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            url = f"http://127.0.0.1:{server.server_port}/training.bin"
            ident = step(env, "browser.download", url=url)["last_result"]
            def record():
                return next(d for d in step(env, "browser.list_downloads")["last_result"] if d["id"] == ident)
            step(env, "browser.pause_download", download=ident)
            assert record()["paused"]
            step(env, "browser.resume_download", download=ident)
            assert not record()["paused"]
            step(env, "browser.cancel_download", download=ident)
            assert record()["state"] == "interrupted"
        finally:
            server.shutdown()
            thread.join()


def test_reset_isolates_profile_and_failed_action_is_visible(chrome_env):
    env, _, url = chrome_env
    step(env, "browser.new_window")
    step(env, "browser.new_bookmark_folder", title="Previous episode")
    obs, _ = env.reset(options={"url": url})
    assert len(json.loads(obs["browser_state"])["windows"]) == 1
    assert step(env, "browser.search_bookmarks", query="Previous episode")["last_result"] == []
    obs, _, _, _, info = env.step('{"action":"browser.close_window","params":{}}')
    assert "last training window" in info["action_error"]
    assert json.loads(obs["browser_state"])["last_result"]["error"]
