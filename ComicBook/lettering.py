"""Build the prompt that makes the image model letter a panel.

Why the model and not code: a balloon has to point at the right character, and only something
that can SEE the panel knows which figure is which. A Pillow version of this placed balloons in
the quietest region and guessed the tails, which put one character's line over another's head
roughly half the time. The model reads the cast description, finds that person in the picture
and aims the tail at them, in English, Italian and Persian alike.

This module is pure string work: no network, no storage, safe to import anywhere.
"""
from __future__ import annotations

import re
from typing import Any, Dict, List, Optional

# Lettering is one extra image edit per panel per language, so it is worth a kill switch.
# Set COMICBOOK_LETTERING=false to fall straight back to the HTML overlay.
LANG_RULES = {
    "en": "Hand-lettered comic capitals in black ink, evenly spaced and correctly spelled.",
    "it": ("The text is ITALIAN. Hand-lettered comic capitals in black ink. Reproduce every "
           "accented letter exactly as given (à è é ì ò ù) and never translate it."),
    "fa": ("The text is PERSIAN (Farsi), written in Arabic script and read RIGHT TO LEFT. Render "
           "it as properly joined cursive Persian with correct letter shapes, right-aligned "
           "inside each balloon. Do NOT transliterate it, do NOT use Latin letters, do NOT "
           "reverse the order of the letters, and do NOT translate it."),
}


# Persian is read right to left, so its balloons are too (the page grid flips with dir=rtl).
RTL_LANGS = {"fa"}


def reading_order_rule(count: int, lang: str = "en") -> str:
    """The letterer's placement rule for several balloons in one panel.

    Comics are read in a Z: the first balloon sits highest and on the reading side (top left,
    or top right for Persian), each next one lower and toward the other side. A balloon placed
    above and to the right of an earlier one is the classic lettering mistake: the reader meets
    the answer before the question. When the first speaker stands on the "wrong" side, the
    convention is to keep their balloon HIGHER rather than move it to their side.
    """
    start, end = ("right", "left") if lang in RTL_LANGS else ("left", "right")
    return (
        f"READING ORDER of the balloons, numbered 1 to {count} above. Readers go top to bottom, "
        f"then {start} to {end}. Show the order mainly by HEIGHT: balloon 1 is the highest in "
        f"the panel, and every next balloon sits clearly LOWER than the one before it, never "
        f"level with it and never above it. Each balloon stays near its own speaker, roughly "
        f"above their head, so its short tail points down at them without crossing anyone. "
        f"When speakers stand on both sides, the {start}-hand balloon should come first if you "
        f"can; if the first speaker stands on the {end}, keep their balloon higher anyway. If "
        f"one character speaks twice in a row, stack the second balloon just below the first, "
        f"joined by a short connector. Never move, add, copy or remove a person to make the "
        f"balloons fit: the picture stays exactly as it is."
    )


# Labels inside a character's description that look like a name before a colon.
_FIELD = re.compile(r"(exact |full |key |main |signature |distinctive )?(visual|coat\b|mane\b|fur\b|outfit|appearance|look|clothing|clothes|costume|wear|"
                    r"hair|face|build|body|age|role|personality|motivation|flaw|goal|traits?|features?|props?|accessor|colou?rs?|"
                    r"palette|skin|eyes|voice|arc|name|notes?|relationship|expression|supporting|characters?|background|secret)", re.I)


def cast_block(characters: str, limit: int = 6) -> str:
    """Condense the arc's character roster into 'NAME: what they look like' lines.

    The roster is free text written by the Director, shaped like
    'ADA BELL — ... Visual: straight black hair in a thick single braid ... Exact outfit: ...'.
    We keep the FULL name (dialogue labels use a part of it, and a nickname in quotes is often
    the part that gets used) plus the visual sentences, which is what the model needs to find
    the person in the frame. The personality prose is dropped.
    """
    if not characters:
        return ""
    # A record starts a line or a sentence with a name, maybe a note in brackets, then a dash or a
    # colon. The Director writes it differently every time: "ADA BELL — ", "Elian Voss — ",
    # "Sayo: ", "General Qin (the retiring door guardian): ", "Marta Varga (38), ". Only the first form was understood
    # until 2027, so most arcs were lettered with no cast at all and the lines were guessed.
    word = r"[\"'\u2018\u2019\u201c\u201d]?[A-Z\u00c0-\u00de][\w\u2019\u201c\u201d'\".\-]*"
    head = re.compile(r"(?:^|(?<=[.!?;\n]\s)|(?<=\n)|(?<=[-*)]\s))[*_]*(" + word + r"(?:\s+(?:(?:of|the|de|van|bin|al)\s+)?" + word
                      + r"){0,4})[*_]*\s*(?:\([^)]{0,160}\)|,[^.:\n\u2014]{0,40})?[*_]*\s*(?:[\u2014\u2013]|:|\s-\s|(?<=\)),)[*_]*\s*")
    marks = [m for m in head.finditer(characters) if not _FIELD.match(m.group(1))]
    lines: List[str] = []
    for i, m in enumerate(marks):
        name = re.sub(r"\s+", " ", m.group(1)).strip()
        if len(name) < 3:
            continue
        body = characters[m.end(): marks[i + 1].start() if i + 1 < len(marks) else len(characters)]
        look = re.search(r"Visual:\s*(.+?)(?:\s*Exact outfit:\s*(.+))?$", body, re.S)
        if look:
            desc = (look.group(1) or "").strip()
            if look.group(2):
                desc += " Wearing: " + look.group(2).strip()
        else:
            desc = body.strip()
        desc = re.sub(r"\s+", " ", desc).strip().rstrip(".")
        # Clothes first: they are what tells two people apart in a small picture, and the tail is cut.
        worn = re.search(r"\b(?:Wears|Wearing:?|Exact outfit:)\s+", desc)
        if worn and worn.start():
            desc = f"wears {desc[worn.end():].rstrip('. ')}. {desc[:worn.start()].strip()}"
        if desc:
            lines.append(f"- {name}: {desc[:300]}")
        if len(lines) >= limit:
            break
    # Better the raw text than nobody at all.
    return "\n".join(lines) or re.sub(r"\s+", " ", characters).strip()[:1800]


# Words that don't come from a person in the picture. The script marks them in brackets after the name,
# "CALLER 1 (on screen): ...", with these marks. Until 2027-01-01 their balloons pointed at whoever
# was in the room. The patterns are wider than the marks, because writers vary them.
MARKS = {
    "phone": {"en": "on the phone", "it": "al telefono", "fa": "پشت تلفن"},
    "screen": {"en": "on screen", "it": "sullo schermo", "fa": "روی صفحه"},
    "writing": {"en": "in writing", "it": "per iscritto", "fa": "نوشته"},
    "off": {"en": "off-panel", "it": "fuori campo", "fa": "بیرون کادر"},
}
_MARKED = {
    "phone": r"phone|telephone|radio|intercom|loudspeaker|speakers?|walkie|tv|broadcast|recording|tape|telefono|citofono|"
             r"altoparlante|registrazione|nastro|تلفن|رادیو|بلندگو|بی.?سیم|ضبط|تلویزیون",
    "screen": r"screen|on.?screen|post|posts|message|chat|bbs|online|e-?mail|text|texting|typed|typing|terminal|computer|"
              r"schermo|messaggio|post|digitato|صفحه|نمایشگر|پیام|پیامک|چت|پست|آنلاین|ایمیل",
    "writing": r"note|letter|draft|diary|sign|written|writing|postcard|scritt[oaei]|iscritto|nota|lettera|biglietto|diario|"
               r"bozza|cartello|نوشته|نامه|یادداشت|دفتر|پیش.?نویس|تابلو",
    "off": r"off|off.?panel|off.?screen|outside|unseen|behind|fuori|fuori campo|dietro|بیرون|خارج|پشت",
}
_BALLOON = {
    "phone": "A balloon with a JAGGED, electric zigzag outline for a voice that comes through a phone or a loudspeaker",
    "screen": "A message box with SQUARE corners and a thin double outline, for words that arrive on a screen",
    "writing": "A plain square-cornered slip of white paper, for words that are written down",
    "off": "A normal rounded balloon for a voice from outside the picture",
}


def off_picture(speaker: str) -> tuple:
    """'MINA (on screen)' -> ('MINA', 'screen'). The second part is '' for somebody in the picture, also
    with a bracket that only says how they talk: 'MINA (whispering)', 'MINA (reading the note)'."""
    m = re.match(r"^(.*?)\s*[(\[（]([^)\]）]*)[)\]）]\s*$", speaker or "", re.S)
    if not m:
        return (speaker or "").strip(), ""
    how = m.group(2).casefold()
    if not re.match(r"\s*(?:read|writ|typing|legge|leggendo|scriv|می.?خوان|می.?نویس)", how) or how.strip() in ("written", "writing"):
        # "off-screen" is outside the picture, not on a screen.
        for kind in ("off", "phone", "screen", "writing") if re.search(r"off|fuori|بیرون", how) else ("phone", "screen", "writing", "off"):
            if re.search(rf"(?<!\w)(?:{_MARKED[kind]})(?!\w)", how):
                return m.group(1).strip(), kind
    return m.group(1).strip(), ""


def off_voices(dialogue: Any, lang: str = "en") -> List[Dict[str, str]]:
    """The speakers of a panel who aren't in its picture, with the mark to write after their name."""
    found: Dict[str, str] = {}
    aloud = set()
    for row in one_line_per_speaker(dialogue).split("\n") if dialogue else []:
        name, kind = off_picture(_split_speaker(row)[0])
        if kind:
            found.setdefault(name, kind)
        else:
            aloud.add(name)
    return [{"speaker": name, "mark": f"({MARKS[kind].get(lang, MARKS[kind]['en'])})",
             **({"note": "also speaks out loud in this panel, those lines get no mark"} if name in aloud else {})}
            for name, kind in found.items()]


def _split_speaker(raw: str) -> tuple:
    """'ADA: line' -> ('ADA', 'line'). Works for localized labels too, which are not Latin."""
    m = re.match(r"^\s*([^:\n]{1,70}?)\s*:\s*(.+)$", (raw or "").strip(), re.S)
    name = re.sub(r"[(\[（][^)\]）]*[)\]）]", "", m.group(1)) if m else ""
    if m and name.strip() and len(name) <= 41 and len(name.split()) <= 4:
        return m.group(1).strip(), m.group(2).strip()
    return "", (raw or "").strip()


def one_line_per_speaker(dialogue: Any, cast: str = "") -> str:
    """Put every speaker's words on their own line.

    A script sometimes arrives with a whole exchange on one line ("RUE: ... ELIAN: ... RUE: ...").
    It was drawn as ONE balloon with the names printed inside (2026-12-22). A name counts as a
    new speaker when it is in capitals, already spoke in this panel or is in the `cast` list, and
    ends in a colon. Semicolons between the lines are the script's, not the speaker's.
    """
    text = "\n".join(dialogue) if isinstance(dialogue, list) else str(dialogue or "")
    known = {off_picture(_split_speaker(line)[0])[0] for line in text.split("\n")} - {""}
    for row in cast.split("\n"):
        name = row[2:].partition(": ")[0] if row.startswith("- ") else ""
        known |= {name, *(w for w in name.split() if len(w) > 2)} - {""}
    names = "|".join(re.escape(n) for n in sorted(known, key=len, reverse=True))
    caps = r"[A-ZÀ-Þ][A-ZÀ-Þ'’.\-]+(?: [A-ZÀ-Þ][A-ZÀ-Þ'’.\-]+){0,2}"
    # The whole name is taken in one go, and a line's own name is set aside first: "CHIAMANTE
    # MODEM-MA'AM:" is one speaker, not a balloon that says CHIAMANTE.
    # A new speaker only starts after a finished sentence. "Regola di MODEM-MA'AM: un solo bip" is one
    # line, it was cut into a balloon that just said "Regola di" (2027-01-01).
    cut = re.compile(r"(?<=[.!?;\u2026\u061f\u061b\u2014\u2013*)\]\"'\u2019\u201d\u00bb])\s+((?:" + (names + "|" if names else "") + caps + r")(?: \d+)?(?:\s*\([^)\n]{1,40}\))?\s*:\s)")
    lines = []
    for line in text.split("\n"):
        name, words = _split_speaker(line)
        rest = cut.sub(r"\n\1", words)
        lines += [part.strip() for part in (f"{name}: {rest}" if name else rest).split("\n")]
    return "\n".join(line for line in (re.sub(r"(?<=[^\w\s]);$|;$", "", line).rstrip() for line in lines) if line)


def _look_of(speaker: str, cast: str) -> str:
    """A few words on what this speaker looks like, to put right next to their line. With the look
    only in the cast list, about one panel in twenty had two characters' lines swapped."""
    for row in cast.split("\n"):
        name, _, look = row.lstrip("- ").partition(": ")
        if speaker and look and set(speaker.lower().split()) & set(name.lower().replace('"', " ").split()):
            return look[:110].rsplit(" ", 1)[0].rstrip(",;. ")
    return ""


def build_lettering_prompt(panel: Dict[str, Any], cast: str, lang: str = "en") -> Optional[str]:
    """The edit prompt for one panel, or None when there is nothing to letter."""
    dialogue = panel.get("dialogue") or ""
    lines_in = one_line_per_speaker(dialogue, cast).split("\n") if dialogue else []
    caption = (panel.get("caption") or "").strip()
    sfx = (panel.get("sfx") or "").strip()
    if not (lines_in or caption or sfx):
        return None

    parts = [
        "Add comic-book lettering to this image. Do NOT change the artwork, the characters, "
        "their poses, the colours or the composition in any way. Only add lettering.",
    ]
    if lines_in:
        parts.append(
            "\nDraw these speech balloons in classic comic style: opaque white, clean black "
            "outline, rounded, each with a short tail pointing at the character who says it."
        )
        if cast:
            parts.append(
                "\nThe cast, so you can tell who is who in the picture (a speaker's name may be "
                "written in the local language, match it to this list):\n" + cast
            )
        parts.append("")
        for n, raw in enumerate(lines_in, 1):
            speaker, text = _split_speaker(raw)
            speaker, kind = off_picture(speaker)
            if kind:
                name = speaker or "somebody"
                whose = (f"These are {name}'s written words, nobody in the picture is saying them" if kind in ("screen", "writing") else
                         f"It belongs to {name}, who is NOT in this scene, not even if somebody here looks like them")
                tail = {"writing": "It has no tail at all and sits close to the paper or screen the words are on",
                        "off": "Its small tail comes out of the nearest edge of the panel",
                        "screen": "Its small tail comes out of the screen or computer, and if you can't see one, out of the nearest edge of the panel",
                        "phone": "Its small tail comes out of the phone or loudspeaker, and if you can't see one, out of the nearest edge of the panel"}[kind]
                parts.append(f"{n}. {_BALLOON[kind]}, opaque white like the others. {whose}. {tail}. It never points at a person. "
                             f"It contains exactly this and nothing else: {text}")
                continue
            who = f"the character called {speaker}" if speaker else "the character who is speaking"
            look = _look_of(speaker, cast)
            who += f" ({look})" if look else ""
            parts.append(f"{n}. A balloon for {who}, tail pointing at them, containing exactly "
                         f"this and nothing else: {text}")
        if len(lines_in) > 1:
            parts.append("\n" + reading_order_rule(len(lines_in), lang))
            parts.append(f"The panel must show exactly {len(lines_in)} balloons. Count them before you finish: a missing "
                         "balloon is a missing line of the story.")
        parts.append("The names above only tell you who speaks. Never write a name inside a balloon. If a speaker isn't "
                     "a person you can see (a voice from outside, an object, a door), the tail points at that thing or "
                     "off the edge of the panel, never at someone else.")
    if caption:
        first = re.split(r"(?<=[.!?])\s", caption)[0].strip()
        parts.append(
            f"\nDraw one rectangular narration box in the top {'right' if lang in RTL_LANGS else 'left'} "
            f"corner, in the page's own caption colours, containing exactly this and nothing "
            f"else: {first}\nThe narration box is read before any balloon, so no balloon sits above it."
        )
    if sfx:
        parts.append(f"\nDraw the sound effect {sfx} as big stylised comic lettering over the "
                     f"action, angled, with a bold outline.")

    parts.append("\n" + LANG_RULES.get(lang, LANG_RULES["en"]))
    parts.append(
        "Copy the wording exactly: nothing added, nothing dropped, nothing abbreviated and "
        "nothing paraphrased. No signature, no watermark, no page number, no extra text of any "
        "kind. Balloons sit on empty background and must never cover a face, not even partly. "
        "FACES COME FIRST, before height and before being close: look where every face is, also small ones and those at "
        "the edge, and keep them all fully visible. When the free space above a head is taken, hang that balloon BELOW "
        "the face, over the chest, legs or scenery, with its tail pointing up. No tail crosses another tail or a face."
    )
    return "\n".join(parts)
