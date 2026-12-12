"""Serve the generated site for both local development and preview."""
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

SITE = Path(__file__).resolve().parents[1] / '.cache' / 'pages'
ADDRESS = ('127.0.0.1', 8765)


class PreviewHandler(SimpleHTTPRequestHandler):
    def end_headers(self):
        self.send_header('Cache-Control', 'no-store')
        super().end_headers()

    def send_head(self):
        # Serve the current bytes even for clients revalidating a previous build.
        del self.headers['If-Modified-Since']
        return super().send_head()


if __name__ == '__main__':
    if not (SITE / 'index.html').is_file():
        raise SystemExit('Build the site with scripts/build_pages.py first.')
    with ThreadingHTTPServer(ADDRESS, partial(PreviewHandler, directory=str(SITE))) as server:
        print(f'Serving {SITE} at http://{ADDRESS[0]}:{ADDRESS[1]}/', flush=True)
        server.serve_forever()
