"""The newspaper's photographer: every photo is taken for the story it stands in, after that story is written.

Until 2027-01-01 the writer ordered its photos first and wrote the page afterwards. A picture ordered as "a grocery
shop in a British town" then had to serve a fund for Japanese villages and maize in Kenya, both on the same page.
Now the page comes with orders, `<img data-photo="what to photograph" alt="...">`, and the addresses are put in here.
So a photo can't stand on two stories, and no model ever writes an address. A photo that can't be taken is left out
with its caption. Nothing in here may cost the edition.
"""
import html
import re
from concurrent.futures import ThreadPoolExecutor
from typing import Callable, Optional

LIMIT = 4            # photos in one edition. The archive has 1 to 5, mostly 3
_IMG = re.compile(r"<img\b[^>]*>", re.I)
_HEAD = re.compile(r"<h[1-4]\b[^>]*>(.*?)</h[1-4]>", re.S | re.I)
_CAPTION = re.compile(r"\s*<(p|div|span|small|figcaption)\b[^>]*(?:caption|credit)[^>]*>.*?</\1>|\s*<figcaption\b.*?</figcaption>", re.S | re.I)

PROMPT = """
Photos: three or four stories get a photo, the main headline always. The photographer takes them after you have finished, \
so you have no image tool and never write an image address. Where a photo belongs, inside the <article> of its own story, put \
<figure><img data-photo="..." alt="..."><figcaption>...</figcaption></figure>, without a src. data-photo is your order to the \
photographer, always in English, 30 to 60 words, as a newspaper photographer would think: what happens in THIS story, in which \
country and what makes that place recognisable there (buildings, landscape, clothes, weather, light), who is in the picture and what \
they are doing. No famous or recognisable people and no children, no wounds or bodies, no readable text, no logos, and no double \
quotes inside it. Two stories never share a photo or a scene. The alt text and the caption are in the language of the paper and \
say what the photo shows."""


def _attr(tag: str, name: str) -> str:
    found = re.search(rf"""\s{name}\s*=\s*(?:"([^"]*)"|'([^']*)')""", tag, re.I)
    return " ".join(html.unescape(found.group(1) or found.group(2) or "").split()) if found else ""


def name_of(src: str) -> str:
    """The picture behind an address, whatever its size or format: '20270101_0017_a3fa...'."""
    return re.sub(r"(_w\d+)?(_q\d+)?\.\w+$", "", re.split(r"[?#]", src)[0].split("/")[-1])


def cut(page: str, start: int, end: int) -> str:
    """The page without the picture at [start:end], its figure and its caption."""
    opened = page.rfind("<figure", 0, start)
    if opened >= 0 and "</figure" not in page[opened:start]:
        closed = re.compile(r"</figure\s*>", re.I).search(page, end)
        if closed and not _IMG.search(page[opened:start] + page[end:closed.end()]):
            return page[:opened] + page[closed.end():]
    caption = _CAPTION.match(page, end)
    before, after = page[:start], page[caption.end() if caption else end:]
    box, shut = re.search(r"<(div|a|picture|p)\b[^>]*>\s*$", before, re.I), re.match(r"\s*</(div|a|picture|p)\s*>", after, re.I)
    if box and shut and box.group(1).lower() == shut.group(1).lower():     # a box that held only this picture
        before, after = before[:box.start()], after[shut.end():]
    return before + after


def no_twice(page: str, label: str) -> str:
    """Each picture once: the first place keeps it. Works on any page, the blog uses it too."""
    seen, at = set(), 0
    while found := _IMG.search(page, at):
        name = name_of(_attr(found.group(), "src"))
        if name and name in seen and not _attr(found.group(), "src").startswith("data:"):
            print(f"[photos] {label}: {name} was there twice, the second one is out")
            page, at = cut(page, *found.span()), 0
            seen.clear()
            continue
        seen.add(name)
        at = found.end()
    return page


def _headline(page: str, at: int) -> str:
    opened = page.rfind("<article", 0, at)
    inside = opened >= 0 and "</article" not in page[opened:at]
    heads = _HEAD.findall(page[opened:at]) if inside else _HEAD.findall(page[:at])[-1:]
    if inside and not heads:                                     # the photo stands above its headline
        heads = _HEAD.findall(page[at:at + 3000])
    return " ".join(html.unescape(re.sub(r"<[^>]+>", " ", heads[0])).split()) if heads else ""


def place_photos(page: str, take: Callable[[str], Optional[str]], label: str) -> str:
    """Take the ordered photos and put them in. `take(order)` gives an address, or None when it didn't work."""
    spots = []
    for found in _IMG.finditer(page):
        tag = found.group()
        if _attr(tag, "src").startswith("data:"):
            continue
        order = _attr(tag, "data-photo") or _attr(tag, "alt")
        head = _headline(page, found.start())
        opened = page.rfind("<article", 0, found.start())
        lead = opened >= 0 and bool(re.search(r"<h1\b|<article[^>]*\blead\b", page[opened:found.start()], re.I))
        spots.append({"span": found.span(), "tag": tag, "order": order, "head": head, "lead": lead})
    chosen, orders = [], set()
    for spot in sorted(spots, key=lambda s: not s["lead"]):
        if len(spot["order"]) > 15 and spot["order"] not in orders and len(chosen) < LIMIT:
            orders.add(spot["order"])
            chosen.append(spot)

    def one(spot):
        try:
            return take(spot["order"])
        except Exception as exc:
            print(f"[photos] {label}: not taken ({type(exc).__name__}: {str(exc)[:200]})")
            return None

    with ThreadPoolExecutor(max_workers=LIMIT) as pool:
        for spot, url in zip(chosen, pool.map(one, chosen)):
            spot["url"] = url if url and url.startswith("http") else None
    for spot in spots:
        print(f"[photos] {label}: {'photo' if spot.get('url') else 'NO PHOTO'} | {spot['head'][:80]} | {spot['order'][:160]}")
    for spot in reversed(spots):                                 # from the end, so the other places stay right
        start, end = spot["span"]
        if spot.get("url"):
            tag = re.sub(r"""\s(?:data-photo|src|srcset)\s*=\s*(?:"[^"]*"|'[^']*')""", "", spot["tag"], flags=re.I)
            page = page[:start] + f'<img src="{html.escape(spot["url"])}"' + tag[4:] + page[end:]
        else:
            page = cut(page, start, end)
    if not spots:
        print(f"[photos] {label}: the page ordered NO photo")
    return no_twice(page, label)
