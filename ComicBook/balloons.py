"""Tiny reading-order numbers on speech balloons.

The image model places the balloons, and it doesn't always put the first line highest. So after a
panel is lettered, code finds every balloon in the pixels, works out which line of the script is
in it, and prints a very small number on its edge. The image model never draws the numbers.

Finding out which line is where is split so that it can't fool itself: a reader sees only the
cut-out balloons and copies their text, without knowing the script, and code compares those
copies with the script. Unless every line has its own balloon, clearly matched, the panel gets no
numbers at all. A missing number is a small loss, a wrong one sends the reader the wrong way.
"""
from __future__ import annotations

import asyncio
import base64
import json
import logging
import os
import re
import unicodedata
from difflib import SequenceMatcher
from io import BytesIO
from typing import Any, Dict, List, Optional

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage
from scipy.optimize import linear_sum_assignment

from ComicBook.lettering import RTL_LANGS, _split_speaker, one_line_per_speaker

logger = logging.getLogger("ComicBook")

ENABLED = os.environ.get("COMICBOOK_BALLOON_NUMBERS", "true").strip().lower() not in ("false", "0", "no")
FONT = os.path.join(os.path.dirname(__file__), "fonts", "Vazirmatn-digits.ttf")
MAX_BALLOONS = 12       # candidates shown to the reader, biggest first
MIN_MATCH = 0.55        # how alike a balloon's text and its line must be
MIN_LEAD = 0.12         # and how much better than the next best line
INK = (38, 38, 42)


def script_lines(dialogue: Any, cast: str = "") -> List[str]:
    """The spoken lines of a panel in script order, without the speakers' names."""
    if not dialogue:
        return []
    return [text for text in (_split_speaker(row)[1] for row in one_line_per_speaker(dialogue, cast).split("\n")) if text]


def digits(n: Any, lang: str) -> str:
    return str(n).translate(str.maketrans("0123456789", "۰۱۲۳۴۵۶۷۸۹")) if lang == "fa" else str(n)


def plain(text: str) -> str:
    """Letters and digits only, so capitals, accents, dots and Persian spelling variants don't count."""
    text = unicodedata.normalize("NFKD", (text or "").replace("ي", "ی").replace("ك", "ک")).casefold()
    return "".join(ch for ch in text if ch.isalnum())


def _pieces(whole: np.ndarray, unit: int, least: float) -> List[np.ndarray]:
    """The separate balloons in one white shape, without their tails. Two balloons of the same speaker
    are often joined by a bridge, thin or thick: shave the shape until it falls apart, and keep the
    shave that gives the most pieces. A single balloon is round, so it never falls apart."""
    depth = ndimage.distance_transform_edt(whole)
    best: List[np.ndarray] = []
    for reach in (unit, 2 * unit, 3 * unit, 4 * unit):
        cores, count = ndimage.label(depth > reach)
        # Judged by the size they grow back to, so that a small balloon isn't lost by the shaving.
        grown = []
        for j in range(1, count + 1):
            body = (ndimage.distance_transform_edt(cores != j) <= reach + 1) & whole
            if body.sum() >= least:
                grown.append(body)
        if len(grown) > len(best):
            best = grown
    return best


def find_balloons(image: Image.Image, base: Optional[Image.Image] = None, heal: bool = False) -> List[Dict[str, Any]]:
    """White, closed shapes with dark writing in them. `base` is the panel before lettering: whatever
    was already white there (snow, paper, a shirt) isn't a balloon. `heal` mends an outline that a letter
    touches, which would otherwise cut that balloon up. It can also glue two close balloons together,
    so it's only for a second try."""
    rgb = np.asarray(image.convert("RGB")).astype(np.int16)
    height, width = rgb.shape[:2]
    white = (rgb.min(axis=2) > 205) & (rgb.max(axis=2) - rgb.min(axis=2) < 34)
    # Closes the fine mesh that some art styles (a CRT screen, canvas) print over everything.
    white = ndimage.binary_closing(white, iterations=1)
    changed = None
    if base is not None and base.size == image.size:
        before = np.asarray(base.convert("RGB")).astype(np.int16)
        changed = np.abs(rgb - before).max(axis=2) > 40
    unit = max(3, round(width * 0.006))
    labels, _ = ndimage.label(ndimage.binary_opening(white, structure=np.ones((3, 3)), iterations=1))
    found = []
    for i, box in enumerate(ndimage.find_objects(labels), 1):
        if box is None:
            continue
        h, w = box[0].stop - box[0].start, box[1].stop - box[1].start
        if h < height * 0.02 or w < width * 0.025:
            continue
        edge = unit + 2
        shape = np.pad(labels[box] == i, edge)
        whole = ndimage.binary_fill_holes(ndimage.binary_closing(shape, iterations=max(2, unit // 2)) if heal else shape)
        for body in _pieces(whole, unit, width * height * 0.0008):
            mask = np.zeros((height + 2 * edge, width + 2 * edge), bool)
            mask[box[0].start:box[0].start + body.shape[0], box[1].start:box[1].start + body.shape[1]] = body
            mask = mask[edge:-edge, edge:-edge]
            ys, xs = np.where(mask)
            top, bottom, left, right = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
            inside = mask[top:bottom, left:right]
            # A balloon fills most of its box. A white collar or a bit of snow doesn't.
            if inside.mean() < 0.55:
                continue
            dark = inside & (rgb[top:bottom, left:right].max(axis=2) < 130)
            if not 0.003 < dark.sum() / inside.sum() < 0.6:
                continue
            if changed is not None and (changed[top:bottom, left:right] & inside).sum() < 0.35 * inside.sum():
                continue
            found.append({"mask": mask, "dark": dark, "box": (int(left), int(top), int(right), int(bottom)),
                          "area": int(inside.sum())})
    found.sort(key=lambda b: -b["area"])
    return found[:MAX_BALLOONS]


def match_lines(texts: List[str], lines: List[str]) -> Optional[Dict[int, int]]:
    """{balloon: line} when every line clearly has its own balloon, else None."""
    if len(texts) < len(lines) or not lines:
        return None
    want, got = [plain(line) for line in lines], [plain(text) for text in texts]

    def alike(a: str, b: str) -> float:
        if not a or not b:
            return 1.0 if a == b else 0.0
        return SequenceMatcher(None, a, b, autojunk=False).ratio()

    score = np.array([[alike(g, w) for w in want] for g in got])
    # A line that is only dots has no letters. It can still go to the one balloon that has none.
    rows, cols = linear_sum_assignment(-score)
    pairs = dict(zip((int(r) for r in rows), (int(c) for c in cols)))
    if len(pairs) != len(lines):
        return None
    for row, col in pairs.items():
        rivals = [score[row][c] for c in range(len(lines)) if c != col] + [score[r][col] for r in range(len(texts)) if r != row]
        if score[row][col] < MIN_MATCH or score[row][col] - max(rivals, default=0) < MIN_LEAD:
            return None
    return pairs


def _letter_height(balloon: Dict[str, Any]) -> float:
    marks, _ = ndimage.label(balloon["dark"])
    tall = [s[0].stop - s[0].start for s in ndimage.find_objects(marks) if s and s[0].stop - s[0].start >= 5]
    return float(np.median(tall)) if tall else 0.0


def _free_spot(x: float, y: float, r: float, inward: int, writing: np.ndarray, others: Optional[np.ndarray]) -> tuple:
    """The place nearest to the balloon's shoulder where the number touches no writing. It may slide
    out of the balloon a little, or along its edge, never further in."""
    height, width = writing.shape
    reach = r + max(1.5, width / 700)
    yy, xx = np.mgrid[-int(reach) - 1:int(reach) + 2, -int(reach) - 1:int(reach) + 2]
    disc = xx ** 2 + yy ** 2 <= reach ** 2
    best = None
    for out in np.arange(0, 1.7, 0.15):
        for along in np.arange(-1.8, 1.81, 0.3):
            # Outwards is up and away from the text. Along is down the side, or over the top edge.
            cx = x - inward * out * r * 0.7 + (inward * along * r if along > 0 else 0)
            cy = y - out * r * 0.7 - (along * r if along < 0 else 0)
            cx, cy = float(np.clip(cx, r + 1, width - r - 2)), float(np.clip(cy, r + 1, height - r - 2))
            rows, cols = np.clip(int(cy) + yy, 0, height - 1), np.clip(int(cx) + xx, 0, width - 1)
            cost = 60 * (writing[rows, cols] & disc).mean() + out + 0.8 * abs(along)
            cost += 4 * (others[rows, cols] & disc).mean() if others is not None else 0
            cost += 5 if (writing[rows, cols] & disc).any() else 0
            if best is None or cost < best[0]:
                best = (cost, cx, cy)
    return best[1], best[2]


def draw_numbers(image: Image.Image, balloons: List[Dict[str, Any]], order: Dict[int, int], lang: str = "en") -> Image.Image:
    """Print each balloon's place in the talk on its upper edge, at the side where reading starts."""
    out = image.convert("RGB")
    width, height = out.size
    usual = np.median([h for h in (_letter_height(balloons[i]) for i in order) if h] or [width / 60])
    size = float(np.clip(usual * 0.78, width / 100, width / 62))
    sharp = 4
    font = ImageFont.truetype(FONT, 100)
    probe = font.getbbox(digits(8, lang))
    font = ImageFont.truetype(FONT, max(8, round(100 * size * sharp / (probe[3] - probe[1]))))
    r = size * 0.86
    line = max(1.0, width / 700)
    rtl = lang in RTL_LANGS
    writing = np.zeros((height, width), bool)
    for balloon in balloons:
        left, top, right, bottom = balloon["box"]
        writing[top:bottom, left:right] |= balloon["dark"]
    for i, n in order.items():
        left, top, right, bottom = balloons[i]["box"]
        mask = balloons[i]["mask"]
        # Walk in from the corner of the box until we meet the balloon: that is its shoulder.
        x, y = float(right - 1 if rtl else left), float(top)
        while y < bottom - 1 and not mask[int(y), int(np.clip(x, 0, width - 1))]:
            x, y = x + (-1 if rtl else 1), y + 1
        others = np.any([b["mask"] for k, b in enumerate(balloons) if k != i], axis=0) if len(balloons) > 1 else None
        x, y = _free_spot(x, y, r + line, -1 if rtl else 1, writing, others)
        pad = int(r + line + 3)
        x0, y0 = int(x) - pad, int(y) - pad
        side = 2 * pad
        patch = out.crop((x0, y0, x0 + side, y0 + side)).resize((side * sharp,) * 2, Image.LANCZOS)
        pen = ImageDraw.Draw(patch)
        cx, cy = (x - x0) * sharp, (y - y0) * sharp
        outer, inner = (r + line) * sharp, r * sharp
        pen.ellipse((cx - outer, cy - outer, cx + outer, cy + outer), fill=(90, 90, 96))
        pen.ellipse((cx - inner, cy - inner, cx + inner, cy + inner), fill=(255, 255, 255))
        a, b, c, d = pen.textbbox((0, 0), digits(n + 1, lang), font=font)
        pen.text((cx - (a + c) / 2, cy - (b + d) / 2), digits(n + 1, lang), font=font, fill=INK)
        out.paste(patch.resize((side, side), Image.LANCZOS), (x0, y0))
    return out


READER = ("Each picture is a small cut-out from a comic. Copy the text written in it, exactly, in its own language. "
          "If there is no text, use an empty string. Answer as JSON: {\"texts\": [\"text of picture 1\", ...]}, one entry "
          "per picture, in order.")


async def read_balloons(image: Image.Image, balloons: List[Dict[str, Any]]) -> List[str]:
    from openai import AsyncAzureOpenAI

    content: List[Dict[str, Any]] = [{"type": "text", "text": READER}]
    for n, balloon in enumerate(balloons, 1):
        left, top, right, bottom = balloon["box"]
        cut = np.asarray(image.convert("RGB"))[top:bottom, left:right].copy()
        cut[~balloon["mask"][top:bottom, left:right]] = 255
        piece = Image.fromarray(cut)
        if piece.width < 500:
            piece = piece.resize((500, max(1, round(piece.height * 500 / piece.width))), Image.LANCZOS)
        buf = BytesIO()
        piece.save(buf, "JPEG", quality=88)
        content.append({"type": "text", "text": f"Picture {n}:"})
        content.append({"type": "image_url", "image_url": {
            "url": "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()}})
    async with AsyncAzureOpenAI(
        api_key=os.environ["AZURE_OPENAI_API_KEY"], azure_endpoint=os.environ["AZURE_OPENAI_ENDPOINT"],
        api_version=os.environ.get("AZURE_OPENAI_API_VERSION", "2025-04-01-preview"), timeout=90, max_retries=2,
    ) as client:
        reply = await client.chat.completions.create(
            model=os.environ.get("COMICBOOK_READER_MODEL") or os.environ["AZURE_OPENAI_MODEL"],
            messages=[{"role": "user", "content": content}], response_format={"type": "json_object"})
    texts = json.loads(reply.choices[0].message.content or "{}").get("texts", [])
    return [str(t or "") for t in texts] if len(texts) == len(balloons) else []


async def number_panel(lettered: bytes, base: Optional[bytes], dialogue: Any, lang: str = "en", cast: str = "") -> Optional[bytes]:
    """The lettered panel with its reading order printed on it, or None to leave it as it is."""
    lines = script_lines(dialogue, cast)
    if not ENABLED or len(lines) < 2:
        return None
    image = Image.open(BytesIO(lettered)).convert("RGB")
    before = Image.open(BytesIO(base)) if base else None
    for heal in (False, True):
        balloons = await asyncio.to_thread(find_balloons, image, before, heal)
        if len(balloons) < len(lines):
            continue
        order = match_lines(await read_balloons(image, balloons), lines)
        if order:
            buf = BytesIO()
            (await asyncio.to_thread(draw_numbers, image, balloons, order, lang)).save(buf, "PNG")
            return buf.getvalue()
    logger.info("  -> no numbers (%s): %d lines, and not sure which balloon holds which", lang, len(lines))
    return None
