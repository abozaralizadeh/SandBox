"""Panel image links are built by code. The model never writes one.

The Cartoonist used to copy each panel's blob URL out of generate_panel_image's result into the
panels_json it hands to assemble_layout. Those names are long (date, time and a UUID), and twice
the model retyped one and made up its tail: panel 6 of 2026-10-07 (`...1e7bf1bf-a08d-4b...?`)
and panel 1 of 2026-10-19 (`...ce43af5d-8f63-45dd-...` for `...ce43af5d-8f63-45f5-...`). Both
pages pointed at blobs that never existed, the reader got a broken image, and the WebP copy
was never made because the publisher follows the page's links.

So the tools now hand the model a short id (`img_1`, `img_2`, ...) and keep the real URL in the
run's state. assemble_layout maps the ids back. Anything the model still writes as a URL is
only a hint, matched to a URL the run really issued. Before an episode is stored, and again when
it is published, every panel image is checked to exist.

Everything here is pure apart from `url_exists`, so it is unit-tested without Azure.
"""
from __future__ import annotations

import re
from concurrent.futures import ThreadPoolExecutor
from difflib import SequenceMatcher
from typing import Callable, Iterable

ID_PREFIX = "img_"

# A garbled name keeps its head (date, time, the first UUID groups) and loses its tail, and still
# scores ~0.7-0.9 against the real one. Two different panels drawn in the same minute share only
# the `YYYYMMDD_HHMM_` head and score ~0.3-0.5. 0.6 sits between the two.
MIN_SIMILARITY = 0.6

_IMG_SRC_RE = re.compile(r'<img\s+src="([^"]*)"', re.IGNORECASE)


def blob_name(url: str) -> str:
    """The last path segment of a URL, without query or fragment."""
    return (url or "").split("?", 1)[0].split("#", 1)[0].rstrip("/").rsplit("/", 1)[-1]


def register_image(images: dict[str, str], url: str) -> str:
    """Give `url` a short id the model can pass around instead of the URL. Same URL, same id."""
    for key, known in images.items():
        if known == url:
            return key
    key = f"{ID_PREFIX}{len(images) + 1}"
    images[key] = url
    return key


def closest(candidate: str, choices: Iterable[str], taken: Iterable[str] = ()) -> str | None:
    """The choice whose blob name is most like `candidate`'s, or None if none is close enough.

    Choices not in `taken` are tried first, so two broken links never collapse onto one image
    while a better unused match exists."""
    name = blob_name(candidate)
    if not name:
        return None
    choices = list(dict.fromkeys(c for c in choices if c))
    taken = set(taken)
    for pool in ([c for c in choices if c not in taken], choices):
        scored = [(SequenceMatcher(None, name, blob_name(c)).ratio(), c) for c in pool]
        scored = [s for s in scored if s[0] >= MIN_SIMILARITY]
        if scored:
            return max(scored, key=lambda s: s[0])[1]
    return None


def resolve_panel_images(panels: list[dict], images: dict[str, str]) -> list[str]:
    """Set every panel's `image_url` from the images this run issued. Returns a note per repair.

    In order of trust: the panel's `image_id`; an `image_url` that is exactly one we issued; the
    issued image whose name is closest to whatever the model wrote; the next issued image not
    yet on the page (panels are drawn one at a time, in order). A panel left with no image gets
    an empty `image_url`, which the existence check then reports."""
    issued = list(images.values())
    taken: set[str] = set()
    notes: list[str] = []
    for index, panel in enumerate(panels):
        number = panel.get("number", index + 1)
        key = str(panel.get("image_id") or "").strip()
        hint = str(panel.get("image_url") or "").strip()
        url = images.get(key) or (hint if hint in issued else "")
        if not url and (hint or key):
            url = closest(hint or key, issued, taken) or ""
            if url:
                notes.append(f"panel {number}: {hint or key!r} matched to {blob_name(url)}")
        if not url:
            url = next((u for u in issued if u not in taken), "")
            notes.append(f"panel {number}: no usable image reference ({key or hint or 'none'!r}), "
                         + (f"took the next unused image {blob_name(url)}" if url else "no image left"))
        panel["image_url"] = url
        # Lettering starts from base_image_url, so a model-written one must not survive either.
        for field in ("image_id", "base_image_url", "lettered"):
            panel.pop(field, None)
        if url:
            taken.add(url)
    return notes


def page_image_urls(html: str) -> list[str]:
    """Every <img src> on a page, in order, without repeats."""
    return list(dict.fromkeys(_IMG_SRC_RE.findall(html or "")))


def url_exists(url: str, timeout: float = 20.0) -> bool:
    """HEAD the URL. The comic container is public, so a 200 means a reader will see it too."""
    import requests

    try:
        resp = requests.head(url, timeout=timeout, allow_redirects=True)
        return resp.status_code == 200
    except Exception:
        return False


def missing_images(urls: Iterable[str], exists: Callable[[str], bool] = url_exists) -> list[str]:
    """The URLs that do not answer. Empty ones count as missing; inline data: images never do."""
    urls = list(dict.fromkeys(urls))
    to_check = [u for u in urls if u and not u.startswith("data:")]
    with ThreadPoolExecutor(max_workers=8) as pool:
        found = dict(zip(to_check, pool.map(exists, to_check)))
    return [u for u in urls if (not u) or (u in found and not found[u])]


def plan_repairs(missing: Iterable[str], candidates: Iterable[str],
                 in_use: Iterable[str] = ()) -> dict[str, str]:
    """For each missing URL, the closest candidate (an image that does exist). Missing URLs
    with no close candidate are left out of the result."""
    candidates = list(candidates)
    taken = set(in_use)
    plan: dict[str, str] = {}
    for bad in missing:
        good = closest(bad, candidates, taken)
        if good:
            plan[bad] = good
            taken.add(good)
    return plan


def repair_html(html: str, plan: dict[str, str]) -> str:
    """Swap each broken <img src> in `plan` for its repair. Only src attributes are touched."""
    for bad, good in plan.items():
        html = html.replace(f'src="{bad}"', f'src="{good}"')
    return html


def verify_pages(pages: dict[str, str], candidates: Callable[[list[str]], Iterable[str]],
                 exists: Callable[[str], bool] = url_exists):
    """Check every image on every page exists, and repair what can be repaired.

    `pages` is {lang: html}. `candidates(missing)` returns URLs of images that might be the
    intended ones (the run's issued images, the blobs written that day). Returns the pages
    (repaired), the repairs made as {bad: good}, and the URLs still missing."""
    urls = [u for html in pages.values() for u in page_image_urls(html)]
    missing = missing_images(urls, exists)
    if not missing:
        return pages, {}, []
    pool = [c for c in candidates(missing) if c and c not in missing]
    plan = plan_repairs(missing, pool, in_use=[u for u in urls if u not in missing])
    plan = {bad: good for bad, good in plan.items() if exists(good)}
    fixed = {lang: repair_html(html, plan) for lang, html in pages.items()}
    return fixed, plan, [u for u in missing if u not in plan]
