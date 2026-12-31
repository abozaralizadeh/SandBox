"""What the newspaper remembers of its own last editions, and a last check before printing.

Each edition used to start from nothing but the day's feed, so in December 2026 a storm, a rail
closure and a Kyiv power crew came back almost daily, and nothing ever followed up on what the
paper itself had said. It also printed that a real shop chain had gone bankrupt.
"""
import html
import json
import re
from datetime import date
from typing import Any, Dict, List

DAYS = 5
DESKS = (
    "Culture", "Health", "Trade", "Education", "Science", "Law", "Agriculture", "Technology", "Sports",
    "Religion", "Energy", "Migration", "Environment", "Finance", "Tourism", "Human Rights", "Media",
    "Infrastructure", "Demographics", "Food", "Space", "Labour", "Housing",
)
DESKS_PER_DAY = 5


def desks_for(day: date) -> List[str]:
    """Desks that must have a story today. 5 of 23, so every desk gets its day within five."""
    start = day.toordinal() * DESKS_PER_DAY
    return [DESKS[(start + i) % len(DESKS)] for i in range(DESKS_PER_DAY)]


def headlines(page: str) -> List[str]:
    found = []
    for raw in re.findall(r"<h[1-4][^>]*>(.*?)</h[1-4]>", page or "", re.S | re.I):
        text = " ".join(html.unescape(re.sub(r"<[^>]+>", " ", raw)).split())
        if len(text) > 22 and text not in found and not text.startswith("Tomorrow News"):
            found.append(text)
    return found


def past_block(pages: Dict[str, str]) -> str:
    """The prompt part about earlier editions. `pages` is {date: html}, newest last."""
    days = [f"{day}: " + " | ".join(headlines(page)[:16]) for day, page in pages.items() if headlines(page)]
    if not days:
        return ""
    return (
        "\n\nWHAT OUR OWN LAST EDITIONS REPORTED (in our paper these things have happened):\n" + "\n".join(days)
        + "\n\nUse that list like an editor with a memory:"
        "\n- Don't bring back a subject from it, not even with new places or numbers. If the news feed is still full of it "
        "(a storm, rail trouble, the same war front), give the whole subject at most ONE short item."
        "\n- Two or three stories, no more, are real follow-ups: pick threads from the list where something would by now have "
        "come out of it, and report the consequence. Mark them with a small kicker (\"Follow-up\", in the language of the "
        "paper) and say in the text what we reported before and on which day."
        "\n- Everything else is about subjects that are not on the list, and the main headline is one of those."
    )


def rules_block(day: date) -> str:
    return (
        "\n\nToday these desks must each have a story, next to the big news: " + ", ".join(desks_for(day)) + "."
        " No two stories in the paper share a subject, and at least four countries outside the feed's home country appear."
        "\n\nThe mood follows today's feed. When the real day is tense, so is tomorrow: wars, storms, accidents, failed "
        "talks, strikes, rising prices and lost votes stay in the paper and get worse as often as they get better. About "
        "four stories in ten are bad or tense news, the lead included when the day calls for it. Not every plan is "
        "approved, opened or launched."
        "\n\nREAL NAMES: when a company, brand, club, charity or private person has a bankruptcy, layoffs, a recall, a "
        "lawsuit, a crime, a scandal, an illness or a death that isn't in today's feed, it is an invented one, with a name "
        "that isn't real. No invented quotes from real people. Governments, politicians, armies and nature can go wrong "
        "under their own names."
    )


_CHECK = """Below is the text of a made-up newspaper that imagines tomorrow, and today's real headlines.
Find every place where it says something damaging about a REAL, named company, brand, charity, club, school or person
that is not in today's real headlines: bankruptcy, layoffs, a recall, a lawsuit, an investigation, a crime, a scandal, a
resignation, illness, injury or death, or a quote put in the mouth of a real person. Governments, ministries, parliaments,
courts, armies and politicians acting in public affairs are fine. Losing a match, mixed reviews, a delay or a complaint is
fine. Invented names are fine. When in doubt, leave it.

For each, give the exact text to replace, copied character by character and as short as possible (usually just the name),
and what to put there instead: a neutral description that fits the sentence ("a national discount chain", "the England
captain"), or an invented name when a description can't work, in the same language. For an invented quote, give the whole
quoted sentence and put the same content without quotation marks and without the name. The same name must get the same
replacement everywhere.

TODAY'S REAL HEADLINES
{real}

NEWSPAPER
{text}

Reply with ONLY a JSON object: {{"fixes": [{{"find": "...", "put": "...", "why": "<a few words>"}}]}}, with an empty list
when nothing is wrong."""


def swap(page: str, fixes: List[Dict[str, Any]]) -> str:
    """Replace text between tags only, so links, styles and picture addresses can't break."""
    pairs = [(str(f.get("find") or "").strip(), str(f.get("put") or "").strip()) for f in fixes if isinstance(f, dict)]
    pairs = sorted(((a, b) for a, b in pairs if len(a) > 2 and b), key=lambda p: -len(p[0]))
    parts = re.split(r"(<style.*?</style>|<script.*?</script>|<[^>]+>)", page, flags=re.S | re.I)
    for i in range(0, len(parts), 2):
        for a, b in pairs:
            for form in {a, html.escape(a), html.escape(a, quote=False)}:
                parts[i] = re.sub(r"(?<!\w)" + re.escape(form) + r"(?!\w)", lambda _: html.escape(b, quote=False), parts[i])
    return "".join(parts)


def plain(page: str) -> str:
    return " ".join(html.unescape(re.sub(r"<style.*?</style>|<script.*?</script>|<[^>]+>", " ", page, flags=re.S | re.I)).split())


def protect_real_names(page: str, real: List[str], llm: Any) -> str:
    """The last look before printing. Never raises: without it the page is printed as written."""
    try:
        reply = llm.invoke(_CHECK.format(real="\n".join(f"- {t}" for t in real) or "(none)", text=plain(page)[:40000]))
        content = reply.content
        if isinstance(content, list):
            content = "".join(p.get("text", "") for p in content if isinstance(p, dict))
        fixes = json.JSONDecoder(strict=False).raw_decode(content[content.index("{"):])[0].get("fixes") or []
    except Exception as exc:
        print(f"TomorrowNews: the name check failed ({type(exc).__name__}: {exc})")
        return page
    for fix in fixes:
        print(f"TomorrowNews name check: {fix}")
    return swap(page, fixes)
