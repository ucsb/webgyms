"""
Local fixture server — serves task HTML pages on localhost.

Like Gymnasium's MuJoCo simulator runs locally, our fixture server
runs locally so tasks are deterministic and don't depend on the internet.
"""

from __future__ import annotations

import asyncio
import threading
from typing import Optional
from http.server import HTTPServer, BaseHTTPRequestHandler


class _Handler(BaseHTTPRequestHandler):
    html: str = "<html><body>No task loaded</body></html>"

    def do_GET(self):
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        self.wfile.write(self.html.encode())

    def log_message(self, *args):
        pass  # silence request logs


class FixtureServer:
    """Serves a single HTML page on localhost for the browser to load."""

    def __init__(self, port: int = 0):
        self._handler_class = type("H", (_Handler,), {"html": ""})
        self._server = HTTPServer(("127.0.0.1", port), self._handler_class)
        self.port = self._server.server_address[1]
        self.url = f"http://127.0.0.1:{self.port}"
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()

    def set_page(self, html: str):
        """Update the served HTML content (atomic swap)."""
        self._handler_class.html = html

    def close(self):
        self._server.shutdown()
        self._thread.join(timeout=2)
