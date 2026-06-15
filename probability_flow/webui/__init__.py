"""Web UI for building and exploring argument networks.

`python -m probability_flow.webui` starts a local FastAPI server (an optional
extra) that serves an SVG canvas for adding nodes, conditioning, editing
likelihood ratios, and watching the layout settle Obsidian-style. See
`server.py`.
"""
from .server import create_app, main

__all__ = ["create_app", "main"]
