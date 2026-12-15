"""Serve the generated site for both local development and preview."""
import argparse
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

SITE = Path(__file__).resolve().parents[1] / '.cache' / 'pages'
ADDRESS = ('127.0.0.1', 8765)


class PreviewServer(ThreadingHTTPServer):
    # The reader requests fonts, scripts and multiple figures in parallel.
    request_queue_size = 64


class PreviewHandler(SimpleHTTPRequestHandler):
    def end_headers(self):
        self.send_header('Cache-Control', 'no-store')
        super().end_headers()

    def send_head(self):
        # Serve the current bytes even for clients revalidating a previous build.
        del self.headers['If-Modified-Since']
        return super().send_head()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dir', type=Path, default=SITE, help='Directory to serve (default: .cache/pages)')
    parser.add_argument('--port', type=int, default=ADDRESS[1], help='Loopback port to listen on (default: 8765)')
    args = parser.parse_args()
    site_dir = args.dir.resolve()
    if not (site_dir / 'index.html').is_file():
        raise SystemExit(f'Build the site first: missing {site_dir / "index.html"}')
    address = (ADDRESS[0], args.port)
    with PreviewServer(address, partial(PreviewHandler, directory=str(site_dir))) as server:
        print(f'Serving {site_dir} at http://{address[0]}:{address[1]}/', flush=True)
        server.serve_forever()


if __name__ == '__main__':
    main()
