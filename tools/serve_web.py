#!/usr/bin/env python3
"""Development server for the web build that enables threads.

    python tools/serve_web.py [folder=zig-out/web] [--port 8000]

Shared WebAssembly memory (SharedArrayBuffer) is only available on cross-origin isolated pages, which needs two
response headers: Cross-Origin-Opener-Policy: same-origin and Cross-Origin-Embedder-Policy: require-corp.
`python -m http.server` does not send them, so the page falls back to the single-threaded build there.
"""
import argparse
import functools
import http.server
import os


class IsolatedHandler(http.server.SimpleHTTPRequestHandler):
    extensions_map = {**http.server.SimpleHTTPRequestHandler.extensions_map, ".wasm": "application/wasm", ".js": "text/javascript"}

    def end_headers(self):
        self.send_header("Cross-Origin-Opener-Policy", "same-origin")
        self.send_header("Cross-Origin-Embedder-Policy", "require-corp")
        self.send_header("Cache-Control", "no-cache")
        super().end_headers()


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    default = here if os.path.exists(os.path.join(here, "index.html")) else os.path.join(here, "..", "zig-out", "web")
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", nargs="?", default=default)
    ap.add_argument("--port", type=int, default=8000)
    a = ap.parse_args()
    handler = functools.partial(IsolatedHandler, directory=os.path.abspath(a.folder))
    with http.server.ThreadingHTTPServer(("", a.port), handler) as server:
        print(f"serving {os.path.abspath(a.folder)} on http://localhost:{a.port} (cross-origin isolated: threads enabled)")
        server.serve_forever()


if __name__ == "__main__":
    main()
