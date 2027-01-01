"""What the home page shows: one small file per app, written by that app's own run.

    sandbox-site/home/{tomorrownews|genbox|aiblog|comicbook|aiops}.json

The Worker (worker/src/home.ts) puts the five together for the visitor, adds the agent's own last
month for trAIde, and answers `/home.json` and `/home-history.json`.

Why one file per app and not one file: the apps run at different hours and sometimes at the same
time. A run only ever writes its own file, so it cannot wipe or roll back another app's part. Two
runs of the SAME app are settled by `Sink.swap`: the write only goes through if nobody else wrote
in between, and an older day never replaces a newer one.

Everything is read from the files the run has just published, so the home page can never announce
something that is not there yet. If a part cannot be built, the old one stays, with its own date.
"""
from __future__ import annotations

import html as htmllib
import json
import re
from datetime import date, datetime, timezone

START = date(2024, 12, 8)                    # the first day of the site
APPS = ("tomorrownews", "genbox", "aiblog", "comicbook", "aiops")
THUMB = (420, 72)                            # width, quality of the small pictures of old days
SMALL = (620, 70)                            # the news photo as the home page prints it
CELL = (260, 278)                            # one panel in the comic strip of the home page, 3 across, 2 down
_BLOB = re.compile(r"/(tomorrownewsphotos|aiblogphotos|comicbook-html)/([\w-]+?)(?:_w\d+)?(?:_q\d+)?\.(?:png|webp)")


def _iso(flat: str) -> str:
    return f"{flat[:4]}-{flat[4:6]}-{flat[6:8]}"


def _text(fragment: str) -> str:
    return re.sub(r"\s+", " ", htmllib.unescape(re.sub(r"<[^>]+>", " ", fragment or ""))).strip()


def shorten(text: str, limit: int) -> str:
    """At most `limit` characters, whole words, preferably whole sentences."""
    text = " ".join((text or "").split())
    if len(text) <= limit:
        return text
    cut = text[:limit]
    end = max(cut.rfind(". "), cut.rfind("? "), cut.rfind("! "))
    if end > limit * 0.5:
        return cut[:end + 1]
    return cut[:cut.rfind(" ")].rstrip(",;:. ") + "..."


def picture(url: str, size: str = "") -> str:
    """A stored picture address -> our own cached address (worker/src/media.ts)."""
    m = _BLOB.search(url or "")
    if not m:
        return ""
    size = size or ("_w800_q80" if m.group(1) == "comicbook-html" else "_w1200_q82")
    return f"/media/{m.group(1)}/{m.group(2)}{size}.webp"


def panels(page: str) -> list[str]:
    """Names of six panels of an episode, in reading order, for the little comic on the home page.
    A long episode is sampled from first to last; one with fewer than four pictures gets no strip."""
    found = list(dict.fromkeys(re.findall(r'data-full="[^"]*/comicbook-html/([\w-]+)\.png"', page or "")))
    if len(found) < 4:
        return []
    if len(found) < 6:
        return (found + found)[:6]
    return [found[round(i * (len(found) - 1) / 5)] for i in range(6)]


def days_string(dates) -> str:
    """'1' for every day since START that has something, '0' for the others."""
    offsets = {(date.fromisoformat(d[:10]) - START).days for d in dates}
    offsets = {o for o in offsets if o >= 0}
    return "".join("1" if i in offsets else "0" for i in range(max(offsets, default=-1) + 1))


# ---------------------------------------------------------------------------
# TomorrowNews: a headline and a picture from the SAME story
# ---------------------------------------------------------------------------

def stories(page: str) -> list[dict]:
    """The stories of an edition, in order: headline, first paragraph, own picture or ''."""
    page = re.sub(r"<(style|script)\b.*?</\1>", "", page, flags=re.S | re.I)
    out = []
    for block in re.split(r"<article\b", page, flags=re.I)[1:]:
        block = block.split("</article", 1)[0]
        head = re.search(r"<h[1-4][^>]*>(.*?)</h[1-4]>", block, re.S | re.I)
        title = _text(head.group(1)) if head else ""
        if len(title) < 12:
            continue
        img = re.search(r"<img\b[^>]*?\ssrc=\"([^\"]+)\"", block, re.S | re.I)
        body = re.sub(r"<figure\b.*?</figure>", "", block[head.end():], flags=re.S | re.I)
        para = next((_text(p) for p in re.findall(r"<p\b[^>]*>(.*?)</p>", body, re.S | re.I) if len(_text(p)) > 60), "")
        out.append({"title": title, "text": para, "image": htmllib.unescape(img.group(1)) if img else ""})
    return out


def lead_story(found: list[dict]) -> dict | None:
    """The first story that has its own picture; without any picture, simply the first one."""
    return next((s for s in found if picture(s["image"])), found[0] if found else None)


def part_tomorrownews(sink, old: dict) -> dict:
    editions = json.loads(sink.read("tomorrownews/index.json"))["editions"]["en"]
    page = lambda iso: sink.read(f"tomorrownews/{iso[:10].replace('-', '')}_{iso[11:13] or '00'}_en.html") or ""  # noqa: E731
    found = stories(page(editions[-1]))
    top = lead_story(found)
    if not top:
        raise ValueError(f"no story found in the edition of {editions[-1]}")
    return {
        "date": editions[-1][:10],
        "card": {"url": "/tomorrownews", "title": top["title"], "text": shorten(top["text"], 300),
                 "image": picture(top["image"]), "more": [s["title"] for s in found if s is not top][:6]},
        "days": days_string(editions),
        "finds": _news_finds(editions, page, old),
    }


def _news_finds(editions, page, old):
    known = {f["d"]: f for f in old.get("finds", [])}
    out = []
    for iso in [e for e in editions if e[11:13] == "00"][8::48]:
        day = iso[:10]
        if day not in known:
            top = lead_story(stories(page(iso)))
            # An old edition without a picture is remembered as empty, so it is not read again.
            known[day] = {"k": "news", "d": day, "t": top["title"] if top else "",
                          "i": picture(top["image"], "_w%d_q%d" % THUMB) if top else ""}
        out.append(known[day])
    return out


# ---------------------------------------------------------------------------
# The other four
# ---------------------------------------------------------------------------

def genbox_title(text: str) -> str:
    """'From 2029, every city ...' or, for the long bulletins of 2026, the name of the compact."""
    named = re.search(r"the world adopts the ([A-Z][^.\n]{8,110})\.", text)
    if named:
        return named.group(1)
    first = re.sub(r"^\W*(decision|objective)\s*:\s*", "", text.strip().split("\n")[0], flags=re.I)
    sentence = re.split(r"(?<=[.!?;])\s", first)[0].rstrip(".;")
    return shorten(sentence[:1].upper() + sentence[1:], 110)


def part_genbox(sink, old: dict) -> dict:
    channels = json.loads(sink.read("genbox/channels.json"))
    live = channels["live"]
    text = sink.read(f"genbox/text/{live.replace('-', '')}.txt") or ""
    first = re.sub(r"^\W*(decision|objective)\s*:\s*", "", text.strip().split("\n")[0], flags=re.I)
    if not first:
        raise ValueError(f"no bulletin for {live}")
    return {"date": live, "days": days_string(channels["dates"]),
            "card": {"url": "/genbox", "title": genbox_title(text), "text": shorten(first[:1].upper() + first[1:], 300)}}


def part_aiblog(sink, old: dict) -> dict:
    pages = json.loads(sink.read("aiblog/pages.json"))
    posts = {k: p for k, p in pages.items() if p.get("title")}
    newest = max(posts)
    post = posts[newest]
    shown = [k for k in sorted(posts) if picture(posts[k].get("image", ""))]
    return {"date": _iso(newest), "days": days_string(_iso(k) for k in posts),
            "card": {"url": "/aiblog", "title": post["title"], "text": shorten(post["description"], 320),
                     "image": picture(post["image"])},
            "finds": [{"k": "blog", "d": _iso(k), "t": posts[k]["title"],
                       "i": picture(posts[k]["image"], "_w%d_q%d" % THUMB)} for k in shown[5::52]]}


def part_comicbook(sink, old: dict) -> dict:
    pages = json.loads(sink.read("comicbook/pages.json"))
    index = json.loads(sink.read("comicbook/index.json"))
    english = {k[:8]: p for k, p in pages.items() if k.endswith("_en") and p.get("title")}
    newest = max(english)
    page = english[newest]
    arcs, finds = [], []
    for i, arc in enumerate(index["arcs"]):
        dates = sorted(e["date"] for e in index["episodes"] if e["arc_id"] == arc["arc_id"])
        if not dates:
            continue
        arcs.append({"t": arc["title"], "a": _iso(dates[0]), "b": _iso(dates[-1]), "n": len(dates)})
        last = english.get(dates[-1])
        if i % 3 == 0 and arc.get("status") != "active" and last and picture(last["image"]):
            finds.append({"k": "comic", "d": _iso(dates[-1]), "t": arc["title"],
                          "i": picture(last["image"], "_w%d_q%d" % THUMB)})
    return {"date": _iso(newest), "days": days_string(_iso(e["date"]) for e in index["episodes"]),
            "card": {"url": "/comicbook", "title": page["title"], "episode": page["number"],
                     "text": shorten(page["recap"], 400), "teaser": page["teaser"], "image": picture(page["image"])},
            "arcs": arcs, "finds": finds}


def part_aiops(sink, old: dict) -> dict:
    data = json.loads(sink.read("aiops/overview.json"))
    since = max(s["from"] for s in data["scales"] if not s.get("same"))
    start = date.fromisoformat(data["start"])
    tail = lambda p: [v for v in p["series"][(date.fromisoformat(since) - start).days:] if v is not None]  # noqa: E731
    day = max(p["updated"] for p in data["problems"])
    today = [p for p in data["problems"] if p["updated"] == day]
    # A graph with something to see, and another problem every day.
    moving = sorted(today, key=lambda p: (-len(set(tail(p))), p["slug"]))[:5]
    pick = moving[date.fromisoformat(day).toordinal() % len(moving)]
    worked = {i for p in data["problems"] for i, v in enumerate(p["series"]) if v is not None}
    return {"date": day,
            "days": days_string(date.fromordinal(start.toordinal() + i).isoformat() for i in worked),
            "card": {"url": f"/ai-open-problem-solver/{pick['slug']}", "all": "/ai-open-problem-solver",
                     "title": pick["short"], "text": shorten(pick["last"], 300),
                     "line": (pick.get("line") or {}).get("label", ""), "series": tail(pick), "since": since}}


PARTS = {"tomorrownews": part_tomorrownews, "genbox": part_genbox, "aiblog": part_aiblog,
         "comicbook": part_comicbook, "aiops": part_aiops}


def newer(old: dict | None, new: dict) -> bool:
    """May `new` replace `old`? Never with an earlier day, and for the same day the run that
    looked last wins, whichever of the two happens to finish first."""
    return not old or (new["date"], new["made"]) > (old.get("date", ""), old.get("made", ""))


def publish_home_part(sink, app: str, thumbs=None, pictures=None) -> dict | None:
    """Build and store one app's part. Raises when it cannot be built; the old one then stays.
    `pictures(app, card, page)` adds the addresses of the small pictures it really made: without one the
    home page prints the thing in another way, so a missing picture never costs the day's card."""
    name = f"home/{app}.json"
    made = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")
    try:
        old = json.loads(sink.read(name) or "{}")
    except ValueError:
        old = {}
    part = {"app": app, "made": made, **PARTS[app](sink, old)}
    if not part["card"].get("title"):
        raise ValueError(f"{app}: nothing to show")
    if thumbs:
        seen = {f["i"] for f in old.get("finds", [])}
        thumbs([f["i"] for f in part.get("finds", []) if f["i"] and f["i"] not in seen])

    if pictures:
        flat = part["date"].replace("-", "")
        pictures(app, part["card"], (sink.read(f"comicbook/{flat}_en.html") or "") if app == "comicbook" else "")

    def decide(current: str | None):
        try:
            have = json.loads(current) if current else None
        except ValueError:
            have = None                    # a broken file is replaced, not kept
        return json.dumps(part, ensure_ascii=False, separators=(",", ":")) if newer(have, part) else None

    wrote = sink.swap(name, decide)
    print(f"[home] {app}: {part['date']}, " + ("written" if wrote else "a newer part is already there, left alone"))
    return part if wrote else None
