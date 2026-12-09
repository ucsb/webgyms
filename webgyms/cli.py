"""
WebGyms CLI — setup browser profiles for sites that require human verification.

    webgyms setup reddit.com amazon.com google.com
    webgyms setup --engine camoufox reddit.com
    webgyms setup --profile ~/.webgyms/myprofile reddit.com
"""

import argparse
import asyncio
import sys
from pathlib import Path

from webgyms.browser import Browser

DEFAULT_PROFILE = Path.home() / ".webgyms" / "profile"


def setup(args):
    """Open a browser so the user can solve CAPTCHAs. Cookies persist."""
    profile = Path(args.profile)
    profile.mkdir(parents=True, exist_ok=True)
    engine = args.engine
    sites = args.sites

    if args.remote:
        setup_remote(args)
        return

    print(f"Engine:  {engine}")
    print(f"Profile: {profile}")
    print(f"Sites:   {', '.join(sites)}")
    print()
    print("A browser window will open. Solve any CAPTCHAs or login prompts.")
    print("When done with each site, press Enter here to continue.")
    print("Your session will be saved for future headless runs.")
    print()

    loop = asyncio.new_event_loop()
    browser = Browser(engine=engine, headless=False, profile_dir=str(profile))
    loop.run_until_complete(browser.launch())

    for site in sites:
        url = site if site.startswith("http") else f"https://{site}"
        print(f"→ Opening {url} ...")
        loop.run_until_complete(browser.goto(url))
        input(f"  Solve any challenges on {site}, then press Enter: ")
        print(f"  ✓ {site} — session saved")
        print()

    loop.run_until_complete(browser.close())
    loop.close()

    print(f"Done. Profile saved to: {profile}")
    print(f"Use it in your code:")
    print(f'  env = webgyms.make("Web-v0", engine="{engine}", profile_dir="{profile}", reward_fn=fn)')


def setup_remote(args):
    """
    Remote setup — runs on a headless VM.
    Streams the browser screenshot over HTTP so the user can
    view it from their local machine and solve CAPTCHAs.
    """
    import io
    import socket
    from http.server import HTTPServer, BaseHTTPRequestHandler

    profile = Path(args.profile)
    profile.mkdir(parents=True, exist_ok=True)
    engine = args.engine
    sites = args.sites
    port = args.port

    loop = asyncio.new_event_loop()
    browser = Browser(engine=engine, headless=True, profile_dir=str(profile))
    loop.run_until_complete(browser.launch())

    # Load first site
    site_idx = [0]
    url = sites[0] if sites[0].startswith("http") else f"https://{sites[0]}"
    loop.run_until_complete(browser.goto(url))
    loop.run_until_complete(asyncio.sleep(2))

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path == "/screenshot":
                # Serve current browser screenshot as PNG
                raw = loop.run_until_complete(browser.page.screenshot(type="png"))
                self.send_response(200)
                self.send_header("Content-Type", "image/png")
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()
                self.wfile.write(raw)
            elif self.path == "/next":
                # Advance to next site
                site_idx[0] += 1
                if site_idx[0] < len(sites):
                    next_url = sites[site_idx[0]] if sites[site_idx[0]].startswith("http") else f"https://{sites[site_idx[0]]}"
                    loop.run_until_complete(browser.goto(next_url))
                    loop.run_until_complete(asyncio.sleep(2))
                    self.send_response(200)
                    self.send_header("Content-Type", "text/plain")
                    self.end_headers()
                    self.wfile.write(f"Loaded {sites[site_idx[0]]}".encode())
                else:
                    self.send_response(200)
                    self.send_header("Content-Type", "text/plain")
                    self.end_headers()
                    self.wfile.write(b"done")
            elif self.path.startswith("/click"):
                # Handle clicks from the remote viewer
                from urllib.parse import parse_qs, urlsplit
                params = parse_qs(urlsplit(self.path).query)
                x = int(params.get("x", [640])[0])
                y = int(params.get("y", [400])[0])
                loop.run_until_complete(browser.click(x, y))
                loop.run_until_complete(asyncio.sleep(0.5))
                self.send_response(200)
                self.send_header("Content-Type", "text/plain")
                self.end_headers()
                self.wfile.write(f"clicked {x},{y}".encode())
            elif self.path.startswith("/type"):
                from urllib.parse import parse_qs, urlsplit
                params = parse_qs(urlsplit(self.path).query)
                text = params.get("text", [""])[0]
                loop.run_until_complete(browser.type_text(text))
                self.send_response(200)
                self.send_header("Content-Type", "text/plain")
                self.end_headers()
                self.wfile.write(f"typed {text}".encode())
            elif self.path.startswith("/press"):
                from urllib.parse import parse_qs, urlsplit
                params = parse_qs(urlsplit(self.path).query)
                key = params.get("key", ["Enter"])[0]
                loop.run_until_complete(browser.press_key(key))
                self.send_response(200)
                self.send_header("Content-Type", "text/plain")
                self.end_headers()
                self.wfile.write(f"pressed {key}".encode())
            else:
                # Serve the viewer page
                self.send_response(200)
                self.send_header("Content-Type", "text/html")
                self.end_headers()
                self.wfile.write(VIEWER_HTML.format(
                    sites=", ".join(sites),
                    current=sites[min(site_idx[0], len(sites)-1)],
                ).encode())

        def log_message(self, *a):
            pass

    # Detect IP
    hostname = socket.gethostname()
    try:
        ip = socket.gethostbyname(hostname)
    except Exception:
        ip = "0.0.0.0"

    server = HTTPServer(("0.0.0.0", port), Handler)
    print(f"Engine:  {engine}")
    print(f"Profile: {profile}")
    print(f"Sites:   {', '.join(sites)}")
    print()
    print(f"Server running on port {port}")
    print()
    print(f"On your local machine, run SSH with port forwarding:")
    print(f"  ssh <user>@<vm-ip> -p <ssh-port> -i ~/.ssh/id_ed25519 -L {port}:localhost:{port}")
    print()
    print(f"Then open in your browser:")
    print(f"  → http://localhost:{port}")
    print()
    print(f"Click on the page to solve CAPTCHAs. Press Ctrl+C when done.")
    print()

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass

    server.shutdown()
    loop.run_until_complete(browser.close())
    loop.close()
    print(f"\nProfile saved to: {profile}")


VIEWER_HTML = """<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>WebGyms Setup</title>
<style>
body {{ margin:0; background:#111; color:#eee; font-family:sans-serif; display:flex; flex-direction:column; align-items:center; height:100vh; }}
.bar {{ padding:8px 16px; background:#222; width:100%; box-sizing:border-box; display:flex; gap:10px; align-items:center; flex-wrap:wrap; }}
.bar strong {{ color:#4a9; }}
button {{ padding:6px 14px; background:#4a9; color:#fff; border:none; border-radius:4px; cursor:pointer; font-size:13px; }}
button:hover {{ background:#3b8; }}
input {{ padding:6px; width:180px; background:#333; color:#eee; border:1px solid #555; border-radius:4px; }}
#status {{ color:#8f8; font-size:12px; }}
#viewport {{ flex:1; width:100%; display:flex; justify-content:center; align-items:center; overflow:hidden; background:#000; }}
#screen {{ cursor:crosshair; max-width:100%; max-height:100%; object-fit:contain; }}
.hint {{ color:#666; font-size:11px; padding:4px 16px; }}
</style></head>
<body>
<div class="bar">
  <strong>WebGyms</strong>
  <span>Sites: {sites}</span>
  <span>Current: <strong id="current">{current}</strong></span>
  <input id="text" placeholder="Type text..." onkeydown="if(event.key==='Enter')sendType()">
  <button onclick="sendType()">Send</button>
  <button onclick="sendKey('Enter')">Enter</button>
  <button onclick="sendKey('Tab')">Tab</button>
  <button onclick="sendKey('Backspace')">⌫</button>
  <button onclick="sendKey('Escape')">Esc</button>
  <button onclick="nextSite()" style="background:#47a">Next Site →</button>
  <span id="status">Connecting...</span>
</div>
<div id="viewport">
  <img id="screen" onclick="handleClick(event)">
</div>
<div class="hint">Click on the page to interact. Use SSH tunnel: ssh ... -L {port}:localhost:{port}</div>
<script>
const img = document.getElementById('screen');
const status = document.getElementById('status');
let loading = false;

function refresh() {{
  if (loading) return;
  loading = true;
  const next = new Image();
  next.onload = function() {{
    img.src = next.src;
    loading = false;
    status.textContent = 'Live';
    status.style.color = '#8f8';
  }};
  next.onerror = function() {{
    loading = false;
    status.textContent = 'Reconnecting...';
    status.style.color = '#f88';
  }};
  next.src = '/screenshot?t=' + Date.now();
}}

setInterval(refresh, 2000);
refresh();

function handleClick(e) {{
  const rect = img.getBoundingClientRect();
  if (!img.naturalWidth) return;
  const scaleX = img.naturalWidth / rect.width;
  const scaleY = img.naturalHeight / rect.height;
  const x = Math.round((e.clientX - rect.left) * scaleX);
  const y = Math.round((e.clientY - rect.top) * scaleY);
  status.textContent = 'Clicking ' + x + ',' + y + '...';
  fetch('/click?x='+x+'&y='+y).then(r=>r.text()).then(t=>{{
    status.textContent = t;
    setTimeout(refresh, 500);
  }}).catch(()=>{{ status.textContent='Click failed'; }});
}}

function sendType() {{
  const input = document.getElementById('text');
  const text = input.value;
  if (!text) return;
  status.textContent = 'Typing...';
  fetch('/type?text='+encodeURIComponent(text)).then(r=>r.text()).then(t=>{{
    status.textContent = t;
    input.value = '';
    setTimeout(refresh, 500);
  }});
}}

function sendKey(key) {{
  status.textContent = 'Pressing ' + key + '...';
  fetch('/press?key='+key).then(r=>r.text()).then(t=>{{
    status.textContent = t;
    setTimeout(refresh, 500);
  }});
}}

function nextSite() {{
  status.textContent = 'Loading next site...';
  fetch('/next').then(r=>r.text()).then(t=>{{
    status.textContent = t;
    if (t === 'done') {{ alert('All sites set up! You can close this page.'); }}
    setTimeout(refresh, 1500);
  }});
}}
</script>
</body></html>"""


def check(args):
    """Test if a site is accessible with the given engine."""
    profile = Path(args.profile) if args.profile else None
    engine = args.engine
    sites = args.sites

    loop = asyncio.new_event_loop()
    browser = Browser(engine=engine, headless=True,
                      profile_dir=str(profile) if profile else None)
    loop.run_until_complete(browser.launch())

    print(f"Engine: {engine}" + (f"  Profile: {profile}" if profile else ""))
    print()

    for site in sites:
        url = site if site.startswith("http") else f"https://{site}"
        try:
            loop.run_until_complete(browser.goto(url))
            loop.run_until_complete(asyncio.sleep(2))
            page_url = browser.url
            html = loop.run_until_complete(browser.page.content())
            blocked = any(w in html.lower() for w in
                         ["captcha", "challenge-platform", "verify you are human",
                          "prove you're not a robot", "access denied",
                          "please verify", "security check"])
            if "sorry" in page_url.lower() or "challenge" in page_url.lower():
                blocked = True
            status = "BLOCKED" if blocked else "OK"
            symbol = "✗" if blocked else "✓"
            print(f"  {symbol} {site:30s} {status:10s} {page_url[:50]}")
        except Exception as e:
            print(f"  ✗ {site:30s} ERROR      {str(e)[:50]}")

    loop.run_until_complete(browser.close())
    loop.close()


def main():
    parser = argparse.ArgumentParser(prog="webgyms", description="WebGyms CLI")
    sub = parser.add_subparsers(dest="command")

    # setup
    p_setup = sub.add_parser("setup", help="Open browser for human verification, save session")
    p_setup.add_argument("sites", nargs="+", help="Sites to set up (e.g. reddit.com google.com)")
    p_setup.add_argument("--engine", default="camoufox", choices=Browser.ENGINES)
    p_setup.add_argument("--profile", default=str(DEFAULT_PROFILE))
    p_setup.add_argument("--remote", action="store_true", help="Remote mode — serve browser over HTTP for headless VMs")
    p_setup.add_argument("--port", type=int, default=8765, help="Port for remote setup (default: 8765)")

    # check
    p_check = sub.add_parser("check", help="Test if sites are accessible")
    p_check.add_argument("sites", nargs="+", help="Sites to check")
    p_check.add_argument("--engine", default="chromium", choices=Browser.ENGINES)
    p_check.add_argument("--profile", default=None)

    args = parser.parse_args()
    if args.command == "setup":
        setup(args)
    elif args.command == "check":
        check(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
