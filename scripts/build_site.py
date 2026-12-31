"""Render the seven pages to static files for GitHub Pages.

The pages were Flask templates, but only the landing page still uses Jinja for anything: it
hides trAIde behind HIDE_TRAIDE_PAGE and versions its scripts. Everything else they show comes from fetch() calls to the data paths, which the
Cloudflare Worker answers on the same origin. So the build renders each template once and
copies static/ next to them, plus robots.txt.

GitHub Pages serves `/tomorrownews` from `tomorrownews.html`, so every page keeps its URL.

    python scripts/build_site.py [OUT_DIR]      # default _site
"""
from __future__ import annotations

import hashlib
import os
import shutil
import sys

from flask import Flask, render_template

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


# Everything may be crawled. The private page (trAIde) says noindex in its own head
# instead: a Disallow here would stop a crawler from ever reading that noindex. The sitemap
# itself is built by the Worker (worker/src/seo.ts) from what is published.
ROBOTS = """User-agent: *
Allow: /

Sitemap: https://sandboxes.live/sitemap.xml
"""


def _flag(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


def home_version() -> str:
    """Changes whenever the home page's scripts do, so a browser never mixes an old one with a new page."""
    digest = hashlib.sha1()
    for name in ("toy.js", "box.js"):
        with open(os.path.join(ROOT, "static", "home", name), "rb") as fh:
            digest.update(fh.read())
    return digest.hexdigest()[:8]


def pages() -> dict[str, tuple[str, dict]]:
    """Output file -> (template, context). Mirrors the page routes in main.py."""
    return {
        "index.html": ("index.html", {"hide_traide": _flag("HIDE_TRAIDE_PAGE", True), "home_version": home_version()}),
        "tomorrownews.html": ("tomorrownews.html", {}),
        "comicbook.html": ("comicbook.html", {}),
        "aiblog.html": ("aiblog.html", {}),
        "genbox.html": ("tv.html", {}),
        "traide.html": ("traide.html", {}),
        "ai-open-problem-solver.html": ("aiopenproblemsolver.html", {}),
    }


def build(out_dir: str) -> None:
    app = Flask(__name__, template_folder=os.path.join(ROOT, "templates"))
    if os.path.isdir(out_dir):
        shutil.rmtree(out_dir)
    os.makedirs(out_dir)
    with app.app_context():
        for name, (template, context) in pages().items():
            with open(os.path.join(out_dir, name), "w", encoding="utf-8") as fh:
                fh.write(render_template(template, **context))
            print(f"[build_site] {name} <- {template}")
    shutil.copytree(os.path.join(ROOT, "static"), os.path.join(out_dir, "static"))
    with open(os.path.join(out_dir, "robots.txt"), "w", encoding="utf-8") as fh:
        fh.write(ROBOTS)
    print(f"[build_site] done: {out_dir}")


if __name__ == "__main__":
    target = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "_site")
    if len(sys.argv) > 2 or target.startswith("-"):
        sys.exit("usage: build_site.py [OUT_DIR]   (`--out x` once made a folder called --out)")
    build(target)
