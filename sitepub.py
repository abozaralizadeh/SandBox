"""Publish what the pages read as plain files in a public blob container.

The site is static now (GitHub Pages) and has no Python behind it at request time. The
Cloudflare Worker in `worker/` answers the old data URLs (`/tomorrownewscontent`,
`/aiblogindex`, `/ai-open-problem-solver/history`, ...) by reading the files written here,
so every page keeps calling exactly the URLs it always called.

Tables stay the source of truth. This module only READS them with the same helpers the
Flask routes used and writes a copy that the Worker can serve without credentials:

    sandbox-site/
      tomorrownews/index.json                 {"editions": {lang: [iso]}, "latest": {lang: iso}}
      tomorrownews/{YYYYMMDD_HH}_{lang}.html  one edition (HH is 00 from 2025-01-25 on)
      aiblog/index.json                       {"editions": [iso], "latest": iso}
      aiblog/{YYYYMMDD}.html
      aiblog/pages.json                       {"YYYYMMDD": {title, description, image, updated, ...}}
      comicbook/index.json                    {"episodes": [...], "arcs": [...]}
      comicbook/{YYYYMMDD}_{lang}.html        panel <img> already pointed at /cbimg
      comicbook/pages.json                    {"YYYYMMDD_lang": {title, number, recap, image, updated, ...}}
      genbox/channels.json                    {"dates": [iso], "live": iso, "interval_days": n}
      genbox/text/{YYYYMMDD}.txt              what /get-string returned for that date
      genbox/status/{YYYYMMDD}.json           what /genbox-video-status returned
      aiops/problems.json                     {"problems": [...]}
      aiops/{sha1}/details.json               what /problem-details returned
      aiops/{sha1}/keys.json                  every iteration RowKey, newest first
      aiops/{sha1}/e/{RowKey}.json            one formatted iteration
      aiops/overview.json                     the first page: scores, changes, current line
      aiops/{sha1}/scores.json                one short row per day, for the graphs
      aiops/{sha1}/results.json               what each day proved, checked or ruled out
      home/{project}.json                     that project's part of the home page (home.py)

The two `pages.json` files are what the Worker needs to build the per-day pages, the archive,
the feeds and the sitemap (`/comicbook/2026-12-10`, `/aiblog/archive`, `/sitemap.xml`, ...)
from one read each, instead of opening hundreds of pages per request. `updated` is when that
page's content last really changed: a republish that writes the same bytes keeps it.

Unlike the Flask indexes, nothing here adds "today" before today exists. Today used to be
listed because the first visit generated it; now a scheduled job does, and lists it once
it is really there.

Usage:
    python sitepub.py all [--full]      # --full rewrites every past file too (backfill)
    python sitepub.py tomorrownews|aiblog|comicbook|genbox|aiops [--full]
    python sitepub.py ... --out DIR     # dry run: write to a local folder, touch no storage
    python sitepub.py comicbook --dates 20261007,20261019   # just those days

Every ComicBook panel image is checked to exist while publishing. A missing one does not stop
the page, but the run fails, so a broken picture shows up red in Actions.
"""

from __future__ import annotations

import argparse
import hashlib
import html as htmllib
import io
import json
import os
import re
import sys
from urllib.parse import parse_qs, urlparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone

from dotenv import load_dotenv

load_dotenv()

from azure.core import MatchConditions  # noqa: E402
from azure.core.exceptions import (  # noqa: E402
    HttpResponseError,
    ResourceExistsError,
    ResourceModifiedError,
    ResourceNotFoundError,
)
from azure.storage.blob import BlobServiceClient, ContentSettings, PublicAccess  # noqa: E402
from flask import Flask  # noqa: E402

import home  # noqa: E402
from utils import get_flat_date, parse_flat_date_hour  # noqa: E402

SITE_CONTAINER = os.getenv("site_blob_name", "sandbox-site")
# How many recent days an incremental run re-publishes. Two covers a run that crossed
# midnight UTC; older files never change once written.
RECENT_DAYS = int(os.getenv("SITEPUB_RECENT_DAYS", "2"))

# The Flask routes answered through `jsonify`; serialise the same way (datetimes become
# HTTP dates, keys sorted) so the Worker hands the pages the bytes they always got.
_json = Flask(__name__).json


def _dumps(obj) -> bytes:
    return _json.dumps(obj).encode("utf-8")


class _DropRowDumps(io.TextIOBase):
    """The storage helpers print every row they read, HTML included ("Row retrieved
    successfully: {...}"). In a backfill that is megabytes of log, and in a public Actions log
    it is noise, so those lines are dropped while a publish runs. A stream filter rather than
    `redirect_stdout`, because the reads happen on worker threads and swapping sys.stdout
    from several threads at once leaks lines."""

    def __init__(self, inner):
        self.inner = inner
        self._dropping = False

    def write(self, text):
        if text.startswith(("Row retrieved successfully", "Error retrieving row")):
            self._dropping = True
            return len(text)
        if self._dropping and text == "\n":
            self._dropping = False
            return len(text)
        self._dropping = False
        return self.inner.write(text)

    def flush(self):
        self.inner.flush()


class Sink:
    """Where published files go: the public container, or a local folder for a dry run."""

    def __init__(self, out_dir: str | None = None):
        self.out_dir = out_dir
        self.written = 0
        self.skipped = 0
        self._existing: set[str] | None = None
        if out_dir:
            self.container = None
            return
        service = BlobServiceClient.from_connection_string(os.environ["connection_string"])
        self.container = service.get_container_client(SITE_CONTAINER)
        try:
            self.container.create_container(public_access=PublicAccess.BLOB)
            print(f"[sitepub] created container {SITE_CONTAINER}")
        except ResourceExistsError:
            pass

    def existing(self, prefix: str) -> set[str]:
        """Names already published under `prefix` (one listing call, used to skip re-uploads
        of files that never change, like an old AIOPS iteration)."""
        if self.out_dir:
            root = os.path.join(self.out_dir, prefix)
            found = set()
            for base, _, files in os.walk(root):
                for f in files:
                    found.add(os.path.relpath(os.path.join(base, f), self.out_dir))
            return found
        return {b.name for b in self.container.list_blobs(name_starts_with=prefix)}

    def listing(self, prefix: str) -> dict[str, str]:
        """Name -> last-modified time (UTC, ISO 8601) of every file under `prefix`."""
        if self.out_dir:
            found = {}
            for name in self.existing(prefix):
                ts = os.path.getmtime(os.path.join(self.out_dir, name))
                found[name] = _iso_utc(datetime.fromtimestamp(ts, timezone.utc))
            return found
        return {b.name: _iso_utc(b.last_modified)
                for b in self.container.list_blobs(name_starts_with=prefix)}

    def read(self, name: str) -> str | None:
        if self.out_dir:
            path = os.path.join(self.out_dir, name)
            if not os.path.exists(path):
                return None
            with open(path, encoding="utf-8") as fh:
                return fh.read()
        try:
            return self.container.download_blob(name).readall().decode("utf-8")
        except ResourceNotFoundError:
            return None

    def put(self, name: str, data: bytes | str, content_type: str, max_age: int = 60):
        if isinstance(data, str):
            data = data.encode("utf-8")
        if self.out_dir:
            path = os.path.join(self.out_dir, name)
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "wb") as fh:
                fh.write(data)
        else:
            self.container.upload_blob(
                name,
                data,
                overwrite=True,
                content_settings=ContentSettings(
                    content_type=content_type,
                    cache_control=f"public, max-age={max_age}",
                ),
            )
        self.written += 1

    def swap(self, name: str, decide, tries: int = 6) -> bool:
        """Read, decide, write, but only if nobody else wrote in between; otherwise look again.
        `decide(current text or None)` returns the new text, or None to leave the file alone."""
        if self.out_dir:
            new = decide(self.read(name))
            if new is not None:
                self.put(name, new, JSON)
            return new is not None
        client = self.container.get_blob_client(name)
        for _ in range(tries):
            try:
                got = client.download_blob()
                current, guard = got.readall().decode("utf-8"), {
                    "etag": got.properties.etag, "match_condition": MatchConditions.IfNotModified}
            except ResourceNotFoundError:
                current, guard = None, {}   # overwrite=False below: only if still missing
            new = decide(current)
            if new is None:
                return False
            try:
                client.upload_blob(new.encode("utf-8"), overwrite=current is not None, **guard,
                                   content_settings=ContentSettings(
                                       content_type=JSON, cache_control="public, max-age=60"))
            except (ResourceModifiedError, ResourceExistsError):
                continue                    # another run was faster: read what it wrote
            except HttpResponseError as exc:
                if exc.status_code in (409, 412):
                    continue
                raise
            self.written += 1
            return True
        raise RuntimeError(f"{name}: could not write, other runs kept changing it")


HTML = "text/html; charset=utf-8"
JSON = "application/json"
TEXT = "text/plain; charset=utf-8"


def _iso_utc(when: datetime) -> str:
    return when.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _recent_flat_dates(days: int = RECENT_DAYS) -> set[str]:
    today = datetime.now(timezone.utc).date()
    return {(today - timedelta(days=i)).strftime("%Y%m%d") for i in range(days)}


def _parallel(fn, items, workers: int = 8):
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(fn, items))


# ---------------------------------------------------------------------------
# Lighter copies of the news and blog photos
# ---------------------------------------------------------------------------
# The originals are 2.7 MB PNGs. The Worker (worker/src/media.ts) shows `{name}_w1200_q82.webp`,
# about 20 times lighter, and falls back to the PNG when the copy is missing. Originals stay.

PHOTO_WIDTH, PHOTO_QUALITY = 1200, 82
_PHOTO_RE = re.compile(r"/(tomorrownewsphotos|aiblogphotos)/([\w-]+)\.png")
# Older photos without a copy, newest first: {container: [name without .png]}. Each daily run
# takes a few, so the download from Azure stays small and free.
PHOTO_BACKLOG = "media/backlog.json"
BACKLOG_PER_RUN = int(os.getenv("SITEPUB_BACKLOG_PER_RUN", "150"))


def make_photo_copy(container, stem: str, width: int = PHOTO_WIDTH, quality: int = PHOTO_QUALITY) -> bool:
    """Make the WebP copy of one photo. True when it exists afterwards."""
    from io import BytesIO

    from PIL import Image

    copy = container.get_blob_client(f"{stem}_w{width}_q{quality}.webp")
    if copy.exists():
        return True
    try:
        data = container.get_blob_client(f"{stem}.png").download_blob().readall()
    except ResourceNotFoundError:
        return False            # the original is gone too: nothing to copy, ever
    img = Image.open(BytesIO(data)).convert("RGB")
    if img.width > width:
        img = img.resize((width, round(img.height * width / img.width)), Image.LANCZOS)
    buf = BytesIO()
    img.save(buf, format="WEBP", quality=quality, method=6)
    copy.upload_blob(buf.getvalue(), overwrite=True, content_settings=ContentSettings(
        content_type="image/webp", cache_control="public, max-age=31536000, immutable"))
    return True


def make_thumbs(addresses: list[str]):
    """Small copies for the pictures of old days on the home page. A missing one is no broken
    picture (the Worker falls back to a bigger copy), so nothing here fails a run."""
    service = BlobServiceClient.from_connection_string(os.environ["connection_string"])
    width, quality = home.THUMB

    def one(address):
        _, _, name, file = address.split("/")
        try:
            make_photo_copy(service.get_container_client(name), file.split(f"_w{width}_")[0], width, quality)
        except Exception as exc:  # noqa: BLE001
            print(f"[sitepub] no small copy of {file}: {type(exc).__name__}")

    _parallel(one, addresses, workers=4)


def make_strip(container, stems: list[str]) -> str:
    """Six panels in one small picture (3 across, 2 down) for the comic on the home page. Returns its
    file name. It is named after its first panel, whose name is never used again."""
    from io import BytesIO

    from PIL import Image, ImageOps

    file = f"{stems[0]}_strip_q62.webp"
    blob = container.get_blob_client(file)
    if blob.exists():
        return file
    w, h = home.CELL
    sheet = Image.new("RGB", (w * 3, h * 2))
    for i, stem in enumerate(stems):
        try:
            data = container.get_blob_client(f"{stem}_w800_q80.webp").download_blob().readall()
        except ResourceNotFoundError:
            data = container.get_blob_client(f"{stem}.png").download_blob().readall()
        cell = ImageOps.fit(Image.open(BytesIO(data)).convert("RGB"), (w, h), Image.LANCZOS, centering=(.5, .3))
        sheet.paste(cell, (i % 3 * w, i // 3 * h))
    buf = BytesIO()
    sheet.save(buf, format="WEBP", quality=62, method=6)
    blob.upload_blob(buf.getvalue(), overwrite=True, content_settings=ContentSettings(
        content_type="image/webp", cache_control="public, max-age=31536000, immutable"))
    return file


def make_home_pictures(app: str, card: dict, page: str):
    """The two small pictures the home page prints: the newspaper's photo and the comic's strip. The card
    only names a picture that is really there, and no trouble here fails a run."""
    try:
        service = BlobServiceClient.from_connection_string(os.environ["connection_string"])
        if app == "tomorrownews" and card.get("image"):
            _, _, name, file = card["image"].split("/")
            stem, (width, quality) = file.split("_w1200_")[0], home.SMALL
            if make_photo_copy(service.get_container_client(name), stem, width, quality):
                card["small"] = f"/media/{name}/{stem}_w{width}_q{quality}.webp"
        if app == "comicbook" and (stems := home.panels(page)):
            card["strip"] = "/media/comicbook-html/" + make_strip(service.get_container_client("comicbook-html"), stems)
    except Exception as exc:  # noqa: BLE001
        print(f"[sitepub] {app}: no small picture for the home page: {type(exc).__name__}: {exc}")


def publish_photo_copies(sink: Sink, pages: list[str], name: str):
    """Copies for the photos of the pages just published, plus a few from the backlog.
    Never fails a publish: a page without copies still shows the originals."""
    if sink.out_dir:
        return                                  # a dry run must not write to storage
    service = BlobServiceClient.from_connection_string(os.environ["connection_string"])
    container = service.get_container_client(name)
    stems = {m.group(2) for html in pages for m in _PHOTO_RE.finditer(html) if m.group(1) == name}

    def one(stem):
        try:
            make_photo_copy(container, stem)
            return stem
        except Exception as exc:
            print(f"[sitepub] {name}: no copy of {stem}: {type(exc).__name__}")
            return None

    made = [s for s in _parallel(one, sorted(stems), workers=4) if s]
    backlog = json.loads(sink.read(PHOTO_BACKLOG) or "{}")
    waiting = backlog.get(name) or []
    if waiting and BACKLOG_PER_RUN:
        batch = waiting[:BACKLOG_PER_RUN]
        done = {s for s in _parallel(one, batch, workers=4) if s}
        # Read again: the other project may have written its own list meanwhile.
        backlog = json.loads(sink.read(PHOTO_BACKLOG) or "{}")
        backlog[name] = [s for s in backlog.get(name) or [] if s not in done]
        sink.put(PHOTO_BACKLOG, _dumps(backlog), JSON)
        print(f"[sitepub] {name}: {len(done)} older copies made, {len(backlog[name])} to go")
    print(f"[sitepub] {name}: {len(made)}/{len(stems)} photo copies in place")


# ---------------------------------------------------------------------------
# TomorrowNews
# ---------------------------------------------------------------------------

TN_LANGS = ("en", "fa", "it")


def publish_tomorrownews(sink: Sink, full: bool = False):
    from TomorrowNews.azurestorage import get_row, list_edition_keys

    # Same grouping as TomorrowNews.prompt.edition_index, minus the "today" it adds.
    # Keys: YYYYMMDD_HH (early hourly, English), YYYYMMDD_00 (daily, English), and
    # YYYYMMDD_00_{lang}. For English, `_try_cache` prefers `{base}_en` over the bare `{base}`.
    rows: dict[tuple[str, str], str] = {}   # (base, lang) -> RowKey to read
    for key in list_edition_keys():
        parts = key.split("_")
        base = "_".join(parts[:2])
        lang = parts[2] if len(parts) > 2 else "en"
        if lang not in TN_LANGS:
            continue
        try:
            parse_flat_date_hour(base)
        except ValueError:
            continue
        if (base, lang) in rows and len(parts) == 2:
            continue                       # a bare legacy key never beats `{base}_en`
        rows[(base, lang)] = key

    editions = {lang: sorted(parse_flat_date_hour(b).isoformat() for (b, l) in rows if l == lang)
                for lang in TN_LANGS}
    index = {"editions": editions,
             "latest": {lang: dates[-1] for lang, dates in editions.items() if dates}}

    recent = _recent_flat_dates()
    todo = [(b, l, k) for (b, l), k in sorted(rows.items()) if full or b[:8] in recent]

    pages: list[str] = []

    def one(item):
        base, lang, key = item
        row = get_row(key)
        html = (row or {}).get("html_content")
        if not html:
            return False
        sink.put(f"tomorrownews/{base}_{lang}.html", html, HTML, max_age=300)
        pages.append(html)
        return True

    done = sum(_parallel(one, todo))
    # The index goes last: it must never list an edition whose file is not there yet.
    sink.put("tomorrownews/index.json", _dumps(index), JSON)
    print(f"[sitepub] tomorrownews: {done}/{len(todo)} editions, "
          + ", ".join(f"{l}={len(editions[l])}" for l in TN_LANGS))
    publish_photo_copies(sink, pages, "tomorrownewsphotos")


# ---------------------------------------------------------------------------
# AIBlog
# ---------------------------------------------------------------------------

def publish_aiblog(sink: Sink, full: bool = False):
    from AIBlog.azurestorage import get_row, list_edition_keys

    keys = []
    for key in list_edition_keys():
        try:
            parse_flat_date_hour(key)
        except ValueError:
            continue
        keys.append(key)

    recent = _recent_flat_dates()
    todo = [k for k in keys if full or k[:8] in recent]
    pages: list[str] = []

    def one(key):
        row = get_row(key)
        html = (row or {}).get("html_content")
        if not html:
            return None
        sink.put(f"aiblog/{key[:8]}.html", html, HTML, max_age=300)
        pages.append(html)
        return key

    published = {k for k in _parallel(one, todo) if k}
    # A row that has html_blob_name but whose HTML cannot be read stays out of the index,
    # exactly like Flask, which reported it as a gap.
    listed = [k for k in keys if k in published or k not in todo]
    editions = sorted(parse_flat_date_hour(k).isoformat() for k in listed)
    index = {"editions": editions, "latest": editions[-1] if editions else None}
    sink.put("aiblog/index.json", _dumps(index), JSON)
    print(f"[sitepub] aiblog: {len(published)}/{len(todo)} posts, {len(editions)} in index")
    publish_page_manifest(sink, "aiblog/")
    publish_photo_copies(sink, pages, "aiblogphotos")


# ---------------------------------------------------------------------------
# ComicBook
# ---------------------------------------------------------------------------

CB_LANGS = ("en", "it", "fa")


def publish_comicbook(sink: Sink, full: bool = False, dates: set[str] | None = None):
    from ComicBook.azurestorage import get_arc_list, get_episode_by_date, get_episode_index
    from ComicBook.helpers import fix_comic_contrast
    from ComicBook.imageproxy import (
        _IMG_RE,
        SMALL_PANEL_QUALITY,
        SMALL_PANEL_WIDTH,
        ensure_webp_variant,
        rewrite_comic_images,
    )
    from ComicBook.panel_images import missing_images, page_image_urls

    episodes = get_episode_index()
    arcs = get_arc_list()
    wanted = dates or _recent_flat_dates()
    dates = sorted({e["date"] for e in episodes if (full and not dates) or e["date"] in wanted})
    broken: list[str] = []

    def one(flat_date):
        written = 0
        for lang in CB_LANGS:
            cached = get_episode_by_date(flat_date, lang=lang)
            if not cached:
                continue
            # Same pick as ComicBook.prompt.get_comicbook.
            content_key = "html_content" if lang == "en" else f"html_content_{lang}"
            html = cached.get(content_key, "") or cached.get("html_content", "")
            # Make sure every panel's WebP exists now, so /cbimg in the Worker is a plain
            # redirect and never has to transcode anything.
            # (Skipped in a dry run, which must not write to storage.)
            for match in _IMG_RE.finditer(html or "") if not sink.out_dir else ():
                ensure_webp_variant(match.group(1))
                # The smaller copy phones get through the panel's srcset.
                ensure_webp_variant(match.group(1), SMALL_PANEL_WIDTH, SMALL_PANEL_QUALITY)
            # A panel image that does not exist is a broken picture for every reader. Publish
            # anyway (the rest of the page is fine) but fail the run, so it shows up red.
            for url in missing_images(page_image_urls(html)):
                broken.append(f"{flat_date} {lang}: {url or '(empty src)'}")
            body = rewrite_comic_images(fix_comic_contrast(html))
            # The Arc-Id header travels as the first line of the file, so the Worker needs one
            # read per request. `<!--arc:...-->` is harmless if anything ever renders it raw.
            sink.put(f"comicbook/{flat_date}_{lang}.html",
                     f"<!--arc:{cached.get('PartitionKey') or ''}-->\n{body}", HTML, max_age=300)
            written += 1
        return written

    done = sum(_parallel(one, dates, workers=4))
    # The character sheets open from the reader's toolbar. Older ones got their copy on 2027-01-01.
    for arc in [] if sink.out_dir else arcs if full else arcs[-2:]:
        if sheet := arc.get("character_sheet_url"):
            ensure_webp_variant(sheet)
    sink.put("comicbook/index.json", _dumps({"episodes": episodes, "arcs": arcs}), JSON)
    print(f"[sitepub] comicbook: {done} pages over {len(dates)} dates, "
          f"{len(episodes)} episodes in index")
    publish_page_manifest(sink, "comicbook/")
    if broken:
        for line in broken:
            print(f"[sitepub] comicbook BROKEN panel image: {line}")
        raise RuntimeError(f"{len(broken)} panel image link(s) point at nothing "
                           "(fix with scripts/repair_comic_images.py)")


# ---------------------------------------------------------------------------
# Page manifests (what the Worker's SEO pages read)
# ---------------------------------------------------------------------------

_PAGE_FILE = re.compile(r"^(\d{8})(?:_([a-z]{2}))?\.html$")


def _text(fragment: str) -> str:
    """Visible text of an HTML fragment: <br> as a space, tags dropped, entities decoded."""
    fragment = re.sub(r"<br\s*/?>", " ", fragment or "", flags=re.I)
    fragment = re.sub(r"<[^>]+>", "", fragment)
    return re.sub(r"\s+", " ", htmllib.unescape(fragment)).strip()


def _first(pattern: str, body: str) -> str:
    m = re.search(pattern, body, re.I | re.S)
    return _text(m.group(1)) if m else ""


def extract_comic_page(body: str) -> dict:
    """Title, number, recap, teaser and first panel of a published ComicBook page."""
    body = re.sub(r"^<!--arc:[^>]*-->\n", "", body)
    meta = _first(r'<div class="comic-meta">(.*?)</div>', body)
    number = re.search(r"\d+", meta)
    image = ""
    m = re.search(r'data-full="([^"]+)"', body) or re.search(r'<img[^>]*\ssrc="([^"]+)"', body)
    if m:
        image = htmllib.unescape(m.group(1))
        if image.startswith("/cbimg"):
            image = parse_qs(urlparse(image).query).get("u", [""])[0]
    return {
        "title": _first(r'<h1 class="comic-title">(.*?)</h1>', body),
        "subtitle": _first(r'<div class="comic-subtitle">(.*?)</div>', body),
        "number": int(number.group(0)) if number else None,
        "recap": _first(r'<div class="comic-recap">(.*?)</div>', body),
        "teaser": _first(r'<div class="teaser">(.*?)</div>', body),
        "image": image,
    }


def extract_blog_page(body: str) -> dict:
    """Title, description and banner of a published AIBlog post."""
    title = _first(r"<h1[^>]*>(.*?)</h1>", body) or _first(r"<title>(.*?)</title>", body)
    m = re.search(r'<meta\s+name="description"\s+content="([^"]*)"', body, re.I)
    description = _text(m.group(1)) if m else ""
    if not description:
        for para in re.findall(r"<p[^>]*>(.*?)</p>", body, re.I | re.S):
            if len(_text(para)) >= 80:
                description = _text(para)
                break
    img = re.search(r"<img\b[^>]*>", body, re.I)
    src = re.search(r'\ssrc="([^"]+)"', img.group(0)) if img else None
    alt = re.search(r'\salt="([^"]*)"', img.group(0)) if img else None
    return {
        "title": title,
        "description": description,
        "image": htmllib.unescape(src.group(1)) if src else "",
        "image_alt": _text(alt.group(1)) if alt else "",
    }


def publish_page_manifest(sink: Sink, prefix: str) -> dict:
    """Write `{prefix}pages.json`: one entry per published page, keyed by the file's stem
    (`20261210_en` or `20261210`). Only pages whose file changed since the last manifest are
    read again, and `updated` moves only when the content itself changed."""
    extract = extract_comic_page if prefix == "comicbook/" else extract_blog_page
    try:
        old = json.loads(sink.read(f"{prefix}pages.json") or "{}")
    except ValueError:
        old = {}
    pages, todo = {}, []
    for name, mtime in sink.listing(prefix).items():
        if not _PAGE_FILE.match(name[len(prefix):]):
            continue
        stem = name[len(prefix):-len(".html")]
        prev = old.get(stem)
        if prev and prev.get("seen") == mtime:
            pages[stem] = prev
        else:
            todo.append((stem, name, mtime, prev))

    def one(item):
        stem, name, mtime, prev = item
        body = sink.read(name)
        if body is None:
            return stem, None
        sha = hashlib.sha1(body.encode("utf-8")).hexdigest()[:16]
        if prev and prev.get("sha") == sha:
            return stem, {**prev, "seen": mtime}
        return stem, {**extract(body), "updated": mtime, "seen": mtime, "sha": sha}

    for stem, entry in _parallel(one, todo):
        if entry:
            pages[stem] = entry
    sink.put(f"{prefix}pages.json",
             json.dumps(pages, sort_keys=True, ensure_ascii=False, separators=(",", ":")),
             JSON, max_age=300)
    print(f"[sitepub] {prefix}pages.json: {len(pages)} pages, {len(todo)} re-read")
    return pages


# ---------------------------------------------------------------------------
# GenBox
# ---------------------------------------------------------------------------

def publish_genbox(sink: Sink, full: bool = False):
    from GenBox.azurestorage import get_row, list_decision_dates
    from GenBox.prompt import _extract_output
    from GenBox.schedule import current_slot_date, generation_interval_days
    from GenBox.video import video_status
    from utils import get_readable_date

    flat_dates = list_decision_dates()
    recent = _recent_flat_dates()
    # The live slot is the newest slot of the grid; it can sit a few days back with a
    # weekly cadence, so it is always refreshed too.
    live_slot = get_flat_date(current_slot_date())
    todo = [d for d in flat_dates if full or d in recent or d == live_slot]

    def one(flat):
        row = get_row("assistant", flat)
        day = datetime.strptime(flat, "%Y%m%d").date()
        output = _extract_output(row)
        # What GenBox.prompt.get_llm_response returned for a stored date.
        text = f"{output}\n\n{get_readable_date(day)}" if output else ""
        if text:
            sink.put(f"genbox/text/{flat}.txt", text, TEXT, max_age=300)
        status = video_status(day)
        sink.put(f"genbox/status/{flat}.json", _dumps(status), JSON, max_age=60)
        return flat if text else None

    with_text = {d for d in _parallel(one, todo) if d}
    listed = [d for d in flat_dates if d in with_text or d not in todo]
    dates = [datetime.strptime(d, "%Y%m%d").date().isoformat() for d in listed]
    live_iso = datetime.strptime(live_slot, "%Y%m%d").date().isoformat()
    if live_iso not in dates and dates:
        live_iso = dates[-1]      # the live slot has no bulletin yet: keep the newest on air
    channels = {"dates": dates, "live": live_iso, "interval_days": generation_interval_days()}
    sink.put("genbox/channels.json", _dumps(channels), JSON)
    print(f"[sitepub] genbox: {len(with_text)}/{len(todo)} bulletins, live {live_iso}, "
          f"{len(dates)} channels")


# ---------------------------------------------------------------------------
# AI Open Problem Solver
# ---------------------------------------------------------------------------

def publish_aiops(sink: Sink, full: bool = False):
    from AIOpenProblemSolver.azurestorage import (
        _fetch_iterations,
        _problem_partition,
        get_problem_details,
        get_problem_progress,
        iteration_rowkeys,
        list_problems,
    )
    from AIOpenProblemSolver.history import day_row, merge, overview
    from AIOpenProblemSolver.prompt import _format_entity

    def stored(name):
        try:
            return json.loads(sink.read(name) or "null")
        except ValueError:
            return None

    compact = lambda obj: json.dumps(obj, ensure_ascii=False, separators=(",", ":"))  # noqa: E731
    for_overview = []
    problems = list_problems()
    sink.put("aiops/problems.json", _dumps({"problems": problems}), JSON, max_age=300)

    total = 0
    for entry in problems:
        problem = entry["name"]
        slug = _problem_partition(problem)
        prefix = f"aiops/{slug}/"
        keys = iteration_rowkeys(problem)

        have = set() if full else sink.existing(prefix + "e/")
        # The newest few are always re-written: a re-run on the same day replaces that day's
        # entry under the same RowKey.
        fresh = set(keys[:3])
        todo = [k for k in keys if f"{prefix}e/{k}.json" not in have or k in fresh]

        # The graphs' files are topped up with the days they do not have yet, so a normal run
        # reads three entries per problem and never the whole history.
        old_scores = stored(f"{prefix}scores.json")
        charted = {r["k"] for r in (old_scores or {}).get("days", [])}
        upload = set(todo)
        need = [k for k in keys if k in upload or k not in charted]

        def one(key, problem=problem, prefix=prefix, upload=upload):
            rows = _fetch_iterations(problem, [key])
            if not rows:
                return None
            entry = _format_entity(rows[0])
            entry["metadata"].pop("raw_response", None)   # a second copy of the same text
            if key in upload:
                sink.put(f"{prefix}e/{key}.json", _dumps(entry), JSON, max_age=300)
            return entry

        entries = [e for e in _parallel(one, need) if e]
        total += sum(e["rowKey"] in upload for e in entries)
        scores, results = merge(old_scores, stored(f"{prefix}results.json"),
                                [day_row(e) for e in entries], set(keys))
        sink.put(f"{prefix}scores.json", compact(scores), JSON, max_age=300)
        sink.put(f"{prefix}results.json", compact(results), JSON, max_age=300)

        details = get_problem_details(problem) or {}
        progress = get_problem_progress(problem)
        sink.put(f"{prefix}details.json", _dumps({
            "problem": problem,
            "description": details.get("description", "") if details else "",
            "progress_percent": progress.get("progress_percent"),
            "progress_comment": progress.get("progress_comment"),
        }), JSON)
        # Keys last, so a page never asks for an entry that is not uploaded yet.
        sink.put(f"{prefix}keys.json", _dumps(keys), JSON)
        for_overview.append({"name": problem, "description": entry.get("description"),
                             "id": slug, "scores": scores})
    sink.put("aiops/overview.json", compact(overview(for_overview)), JSON, max_age=300)
    print(f"[sitepub] aiops: {len(problems)} problems, {total} entries written")


PUBLISHERS = {
    "tomorrownews": publish_tomorrownews,
    "aiblog": publish_aiblog,
    "comicbook": publish_comicbook,
    "genbox": publish_genbox,
    "aiops": publish_aiops,
}


def publish(projects, full: bool = False, out_dir: str | None = None,
            dates: set[str] | None = None) -> bool:
    """Publish the given projects. Returns False if any of them failed (the others still run).
    `dates` (YYYYMMDD) limits ComicBook to those days; the other projects ignore it."""
    sink = Sink(out_dir)
    ok = True
    if not isinstance(sys.stdout, _DropRowDumps):
        sys.stdout = _DropRowDumps(sys.stdout)
    for name in projects:
        try:
            if name == "comicbook" and dates:
                publish_comicbook(sink, full=full, dates=dates)
            else:
                PUBLISHERS[name](sink, full=full)
        except Exception as exc:  # noqa: BLE001 - one project must not stop the others
            ok = False
            print(f"[sitepub] {name} FAILED: {type(exc).__name__}: {exc}")
        # Its part of the home page, from what is published now. On any problem the old part
        # stays as it was and the run shows up red.
        try:
            home.publish_home_part(sink, name, thumbs=None if out_dir else make_thumbs,
                                   pictures=None if out_dir else make_home_pictures)
        except Exception as exc:  # noqa: BLE001
            ok = False
            print(f"[home] {name} FAILED, keeping the last good part: {type(exc).__name__}: {exc}")
    print(f"[sitepub] wrote {sink.written} files")
    return ok


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("project", choices=["all", *PUBLISHERS])
    parser.add_argument("--full", action="store_true", help="re-publish the whole archive")
    parser.add_argument("--out", help="dry run: write into this folder instead of blob storage")
    parser.add_argument("--dates", help="ComicBook only: republish these days, e.g. 20261007,20261019")
    args = parser.parse_args(argv)
    projects = list(PUBLISHERS) if args.project == "all" else [args.project]
    dates = {d.strip() for d in args.dates.split(",") if d.strip()} if args.dates else None
    return 0 if publish(projects, full=args.full, out_dir=args.out, dates=dates) else 1


if __name__ == "__main__":
    sys.exit(main())
