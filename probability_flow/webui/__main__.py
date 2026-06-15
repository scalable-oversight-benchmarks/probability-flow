"""`python -m probability_flow.webui` — start the local web UI server."""
import argparse

from .server import main

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="probability-flow web UI")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--no-browser", action="store_true", help="don't open a browser")
    args = ap.parse_args()
    main(host=args.host, port=args.port, open_browser=not args.no_browser)
