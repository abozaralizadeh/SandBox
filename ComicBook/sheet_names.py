"""Who is who on the character sheet: where each character stands, and their name per language.

The picture itself stays clean, because it is also the reference every panel is drawn from: a
name in it would end up in the panels. The page writes the names over it as text, in the
language the reader chose. So one small record per story is enough for every language.

A wrong name is worse than none. One look finds the people, a second look gets only the cut-out
of each person, without being told who was found there, and has to name them again. Only a
character both looks agree on gets a name. The Persian and Italian spellings come from the
story's own glossary, and code checks that they really are in it.
"""
from __future__ import annotations

import base64
import json
import logging
import os
import random
import re
from io import BytesIO
from typing import Any, Dict, List, Optional

from PIL import Image

from ComicBook.lettering import cast_block

logger = logging.getLogger("ComicBook")

_PERSIAN = re.compile(r"[\u0600-\u06ff]")


def roster(characters: str) -> List[Dict[str, str]]:
    """[{name, look}] from the story's character list. Empty when it can't be read as a list."""
    people = []
    for row in cast_block(characters, limit=8).split("\n"):
        name, colon, look = row.partition(": ")
        if row.startswith("- ") and colon:
            people.append({"name": tidy(name[2:]), "look": look})
    return people


def tidy(name: str) -> str:
    """'ODETTE BRIN' is how the script marks a speaker, the story writes 'Odette Brin'."""
    name = re.sub(r"\s+", " ", name).strip(" *_")
    return name.title().replace("’S", "’s").replace("'S", "'s") if name.isupper() and " " in name else name


def _picture(image: Image.Image, most: int = 1536) -> Dict[str, Any]:
    image = image.convert("RGB")
    image.thumbnail((most, most))
    buf = BytesIO()
    image.save(buf, "JPEG", quality=88)
    return {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()}}


def _ask(content: List[Dict[str, Any]]) -> Dict[str, Any]:
    from openai import AzureOpenAI

    with AzureOpenAI(
        api_key=os.environ["AZURE_OPENAI_API_KEY"], azure_endpoint=os.environ["AZURE_OPENAI_ENDPOINT"],
        api_version=os.environ.get("AZURE_OPENAI_API_VERSION", "2025-04-01-preview"), timeout=120, max_retries=2,
    ) as client:
        reply = client.chat.completions.create(
            model=os.environ.get("COMICBOOK_READER_MODEL") or os.environ["AZURE_OPENAI_MODEL"],
            messages=[{"role": "user", "content": content}], response_format={"type": "json_object"})
    return json.loads(reply.choices[0].message.content or "{}")


def _box(raw: Any) -> Optional[List[float]]:
    try:
        left, top, right, bottom = (float(v) / 1000 for v in raw)
    except (TypeError, ValueError):
        return None
    if not (0 <= left < right <= 1.001 and 0 <= top < bottom <= 1.001) or right - left < 0.02 or bottom - top < 0.05:
        return None
    return [left, top, min(right, 1.0), min(bottom, 1.0)]


def find_people(sheet: Image.Image, people: List[Dict[str, str]]) -> tuple:
    """({person: box} for the people both looks agree on, every box that was found). Fractions of the picture."""
    listed = "\n".join(f"{n}. {p['look']}" for n, p in enumerate(people, 1))
    first = _ask([
        {"type": "text", "text": (
            "This picture shows the characters of a comic. Here is what each one looks like:\n" + listed +
            "\n\nFind each one and give the box around the whole visible body, from head to feet, as [left, top, right, bottom] "
            "in thousandths of the picture's width and height (0 to 1000). If a character is drawn more than once, take the "
            "largest drawing of them, or the topmost if they are the same size. Leave out anyone you can't find or aren't sure about. Answer as JSON: "
            "{\"people\": [{\"number\": 1, \"box\": [0, 0, 0, 0]}], \"names_written\": false}. Set names_written to true if the "
            "picture itself already has the characters' names lettered next to them.")},
        _picture(sheet)])
    if first.get("names_written") is True:
        # Sheets of the first stories were drawn with labels. Once is enough.
        logger.info("  -> sheet names: the picture already has them")
        return {}, []
    boxes: Dict[int, List[float]] = {}
    for row in first.get("people", []):
        box = _box(row.get("box"))
        number = row.get("number")
        if box and isinstance(number, int) and 1 <= number <= len(people):
            boxes[number - 1] = box
    if not boxes:
        return {}, []

    # The second look, twice, with the people and the cut-outs in another order each time. Someone counts
    # as found when a look names the same person and neither look names somebody else.
    votes: Dict[int, List[int]] = {i: [] for i in boxes}
    for seed in (7, 23):
        shuffle = random.Random(seed)
        order, cuts = list(range(len(people))), list(boxes)
        shuffle.shuffle(order)
        shuffle.shuffle(cuts)
        content: List[Dict[str, Any]] = [{"type": "text", "text": (
            "Each picture is cut out of a comic's character sheet and shows one main person. Which of these is it?\n"
            + "\n".join(f"{n}. {people[i]['look']}" for n, i in enumerate(order, 1))
            + "\n\nAnswer as JSON: {\"who\": [number for picture 1, ...]}. Use 0 when it's nobody on the list, when two "
              "people are equally in the middle, or when you aren't sure.")}]
        for n, i in enumerate(cuts, 1):
            left, top, right, bottom = boxes[i]
            content.append({"type": "text", "text": f"Picture {n}:"})
            content.append(_picture(sheet.crop((int(left * sheet.width), int(top * sheet.height),
                                                int(right * sheet.width), int(bottom * sheet.height))), 640))
        who = _ask(content).get("who", [])
        if len(who) == len(cuts):
            for i, said in zip(cuts, who):
                if isinstance(said, int) and 1 <= said <= len(order):
                    votes[i].append(order[said - 1])
    sure = {i: box for i, box in boxes.items() if votes[i] and set(votes[i]) == {i}}
    for i in set(range(len(people))) - set(sure):
        logger.info("  -> sheet names: not sure where %s is, no name for them", people[i]["name"])
    return sure, list(boxes.values())


def local_names(names: List[str], glossary: Dict[str, Any], speakers: List[str], lang: str) -> List[str]:
    """How the story in `lang` spells each name, '' where it doesn't have one. Only words the story
    really uses (its glossary, its speakers) are accepted."""
    words = {str(k).casefold(): str(v) for k, v in glossary.items()}
    options = [k for k in dict.fromkeys(re.sub(r"\s+", " ", w or "").strip() for w in [*words.values(), *speakers])
               if k and len(k) < 60 and (lang != "fa" or _PERSIAN.search(k))]
    if not options:
        return [""] * len(names)
    exact = {o.casefold(): o for o in options}
    found = [exact.get(words.get(n.casefold(), n).casefold(), "") for n in names]
    if all(found):
        return [_capital(f) for f in found]
    listed = "\n".join(f"{n}. {o}" for n, o in enumerate(options, 1))
    reply = _ask([{"type": "text", "text": (
        "These are words from the " + {"it": "Italian", "fa": "Persian"}.get(lang, lang) + " edition of a comic:\n" + listed +
        "\n\nFor each of these characters, which word is that character's name (the full name if both a full and a short "
        "one are there)? Use 0 if none is.\n" + "\n".join(f"- {n}" for n in names) +
        "\n\nAnswer as JSON: {\"numbers\": [one per character, in order]}")}])
    picked = reply.get("numbers", [])
    if len(picked) != len(names):
        return [_capital(f) for f in found]
    out = [f or (options[p - 1] if isinstance(p, int) and 1 <= p <= len(options) else "") for f, p in zip(found, picked)]
    # Two characters can't have the same name.
    return [_capital(o) if out.count(o) == 1 else "" for o in out]


def _capital(name: str) -> str:
    """'magistrato Hasegawa' is right inside a sentence, a label starts with a capital."""
    return name.title().replace("’S", "’s").replace("'S", "'s") if name.isupper() else name[:1].upper() + name[1:]


def spell(names: List[str], examples: List[str]) -> Dict[str, str]:
    """A Persian spelling for characters the story hasn't named in Persian yet."""
    reply = _ask([{"type": "text", "text": (
        "Write these names of comic characters in Persian script, the way a Persian comic would spell them by sound. "
        "Translate a title or a word like Aunt or General.\n" + "\n".join(f"- {n}" for n in names)
        + ("\n\nThe same comic already writes: " + "، ".join(examples) if examples else "")
        + "\n\nAnswer as JSON: {\"names\": [one per name, in order]}")}])
    out = [str(n or "").strip() for n in reply.get("names", [])]
    if len(out) != len(names):
        return {}
    return {n: o for n, o in zip(names, out) if _PERSIAN.search(o) and not re.search(r"[A-Za-z]", o) and len(o) < 60}


def name_sheet(arc: Dict[str, Any], speakers: Dict[str, List[str]], keep: bool = True) -> List[Dict[str, Any]]:
    """The whole job for one story: read its sheet and glossaries, and return what the page needs."""
    import httpx

    from ComicBook.azurestorage import get_arc_glossary, save_arc_glossary

    reply = httpx.get(arc["character_sheet_url"], timeout=60)
    reply.raise_for_status()
    glossaries = {lang: get_arc_glossary(arc, lang) or {} for lang in ("it", "fa")}
    cast = build(Image.open(BytesIO(reply.content)), arc.get("characters", ""), glossaries, speakers)
    missing = [row["en"] for row in cast if not row["fa"]]
    if missing:
        # Set once and kept in the story's glossary, so the next episodes write it the same way.
        spelled = spell(missing, [row["fa"] for row in cast if row["fa"]])
        for row in cast:
            row["fa"] = row["fa"] or spelled.get(row["en"], "")
        if spelled and keep:
            save_arc_glossary(arc["RowKey"], "fa", {**glossaries["fa"], **spelled})
    return cast


def build(sheet: Image.Image, characters: str, glossaries: Dict[str, Dict[str, Any]],
          speakers: Optional[Dict[str, List[str]]] = None) -> List[Dict[str, Any]]:
    """[{x, y, en, it, fa}]: the middle of the feet as fractions of the picture, left to right."""
    people = roster(characters)
    if not people:
        return []
    places, everyone = find_people(sheet, people)
    names = [p["name"] for p in people]
    spelled = {lang: local_names(names, glossaries.get(lang, {}), (speakers or {}).get(lang, []), lang) for lang in ("it", "fa")}
    out = []
    for i, (left, _top, right, bottom) in sorted(places.items(), key=lambda kv: kv[1][0]):
        x, y = (left + right) / 2, bottom + 0.02
        if any(b[0] < x < b[2] and b[1] - 0.02 < y < b[1] + 0.6 * (b[3] - b[1]) for b in everyone):
            logger.info("  -> sheet names: %s stands behind someone, the name would cover them", names[i])
            continue
        row = {"x": round(x, 4), "y": round(bottom, 4)}
        # Italian shares the English name unless the story has its own. Persian never falls back to Latin letters.
        row.update(en=names[i], it=spelled["it"][i] or names[i], fa=spelled["fa"][i])
        out.append(row)
    return out
