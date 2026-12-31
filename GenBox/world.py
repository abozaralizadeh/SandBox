"""What GenBox remembers of its own world, and what keeps two bulletins from sounding alike.

It used to send the last 100 full bulletins back to the model as its own earlier replies, and the
model copied their shape: by December 2026 every decision was a "Global ... Compact" of 2,500
words, and 11 of the last 14 were cut off at the token limit. Now code decides the area and the
kind of decision from the date, and hands over a short list of past decisions plus a few facts
that are true in GenBox's world. One of those past decisions has to show its consequences.
"""
import json
import re
from datetime import date
from typing import Any, Dict, List

AREAS = (
    "work and wages", "schools and learning", "sea and coasts", "policing and justice", "food and farming",
    "artificial intelligence and data", "ageing and care", "energy", "borders and migration", "medicine",
    "cities and transport", "money, tax and debt", "culture, sport and leisure", "war and disarmament",
    "nature and animals", "science and space", "media and free speech",
)

# The kind of decision. 7 kinds and 17 areas share no factor, so a pair repeats after 119 bulletins.
KINDS = (
    ("a simple rule for everyone", "One rule that fits in a sentence and changes something people do every week."),
    ("a trial in a few places", "Try something daring in two or three named places first, with an end date and the number that decides whether it spreads."),
    ("a correction", "Admit that a part of an earlier decision of yours went wrong, then repeal it or change it."),
    ("a hard choice between two groups", "Two groups want opposite things and both have a point. Pick a side and say openly who loses."),
    ("an answer to an emergency", "Something in the world can't wait. Act within days, with an end date for the special powers."),
    ("a project to build", "Something that can be seen or visited: where it stands, when it opens, what it costs."),
    ("an ending", "Close, ban or phase out something that exists today, and say what takes its place."),
)

_WORDS = re.compile(r"[^.!?]+[.!?]")


def turn(slot: date, interval: int) -> Dict[str, str]:
    """The area and the kind of decision for a publication slot."""
    n = slot.toordinal() // max(1, interval)
    kind, meaning = KINDS[n % len(KINDS)]
    return {"area": AREAS[n % len(AREAS)], "kind": kind, "meaning": meaning}


def short(row: Dict[str, Any], decision_output) -> str:
    """One line for an old decision. New bulletins open with it; older ones open with 'Objective: ...'."""
    text = " ".join(decision_output(row.get("content")).split())
    first = _WORDS.match(text)
    return re.sub(r"^(Decision|Objective):\s*", "", (first.group(0) if first else text))[:330]


def facts(rows: List[Dict[str, Any]]) -> List[str]:
    """What is true in GenBox's world by now, as the newest bulletin that kept a list left it."""
    for row in reversed(rows):
        try:
            found = json.loads(row.get("content") or "").get("world")
        except (ValueError, AttributeError):
            continue
        if isinstance(found, list) and found:
            return [str(f)[:200] for f in found][:8]
    return []


def look_back(rows: List[Dict[str, Any]], slot: Any, interval: int) -> int:
    """Which old decision shows its consequences now: between 2 and 9 bulletins back, a different one each time."""
    if not rows:
        return -1
    n = slot.toordinal() // max(1, interval)
    return max(0, len(rows) - 2 - (n * 3) % 8)
