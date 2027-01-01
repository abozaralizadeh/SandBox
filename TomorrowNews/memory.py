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
        "that isn't real. Invent it from the first sentence, place included: \"a big museum in Paris\" with the Louvre's own "
        "wing or street still names the Louvre. No invented quotes from real people. Governments, politicians, armies and "
        "nature can go wrong under their own names."
        "\n\nIN THE STORIES: one small line under the masthead may say that this paper imagines tomorrow. Below it, every "
        "headline, byline, caption and sentence is plain newspaper copy. Nothing there speaks of a scenario, an edition, "
        "fiction, a feed, a source list or how many stories a subject gets, and no story explains what it leaves out or "
        "doesn't claim. Don't pass on anything from these instructions to the reader."
    )


_CHECK = """Below are the numbered stories of a made-up newspaper that imagines tomorrow, and today's real headlines.
Find two kinds of trouble.

"name": the story says something damaging about a REAL, named company, brand, charity, club, museum, school or person
that is not in today's real headlines: bankruptcy, layoffs, a recall, a lawsuit, an investigation, a crime, a scandal, a
resignation, illness, injury or death, damage or a closure, or a quote put in the mouth of a real person. Governments, ministries, parliaments,
courts, armies and politicians acting in public affairs are fine. Losing a match, mixed reviews, a delay or a complaint is
fine. Invented names are fine. When in doubt, leave it.

"leak": a sentence, byline or caption in which the paper talks about itself instead of the news: that this is a scenario,
fiction or an edition, what the feed or its instructions said, how many stories a subject gets, that no real names were used,
or a disclaimer put in somebody's mouth ("it did not name individual companies or claim that every platform had broken
the rules"). "We reported on Monday that ..." is normal and fine, in every language. So is "illustrative image" in a
caption. So is a researcher, a court or an official who says what a result or a ruling does not settle.

TODAY'S REAL HEADLINES
{real}

STORIES
{text}

Reply with ONLY a JSON object: {{"trouble": [{{"story": <number>, "kind": "name" or "leak", "what": "<the real name, or the
sentence, copied character by character>"}}]}}, with an empty list when nothing is wrong."""

_RETELL = """You are the copy editor of a newspaper that imagines tomorrow. The story below gives INVENTED bad news to something
real: {names}. That can't be printed, so the same kind of story now happens to something that doesn't exist.

The story comes as numbered pieces of text, in the order they stand on the page. Write every piece again, in the same
language, style and length:
- Invent a name that fits the language and the country, and use it naturally from the headline on. Don't write "a large
  museum" or "a company" as a stand-in, and don't pick another real name.
- Change everything that would still point at the real one: its halls, streets, owner, products, founding year, and its
  city if everybody would know which one is meant there.
- Everything else stays word for word: the country, what happened, the numbers, who reacted.
- Headlines and sentences start with a capital letter.
- A piece that tells a photographer what to photograph stays in English and describes the invented place.

PIECES
{pieces}

Reply with ONLY a JSON object: {{"pieces": ["...", ...]}} with exactly {n} entries, in the same order."""

_MEND = """You are the copy editor of a newspaper that imagines tomorrow. In the story below, some lines talk about the paper
itself (that it is a scenario or an edition, what it covers, what it leaves out) instead of the news.

STORY
{story}

LINES
{lines}

Write a replacement for each line, in the same language and style, that says only what belongs to the news:
- Keep the part of the line that is news, as a complete sentence with a capital letter, and drop the rest.
- If no news is left, answer "". Don't repeat what the story already says.
- For a byline or a label, keep only the real label ("Scenario report, Tokyo bureau" becomes "Tokyo bureau"), or "".
Never mention fiction, scenarios, editions, or what the article doesn't say.

Reply with ONLY a JSON object: {{"lines": ["...", ...]}} with exactly {n} entries, in the same order."""

_SPLIT = re.compile(r"(<style.*?</style>|<script.*?</script>|<[^>]+>)", re.S | re.I)
# The paper talking about itself, in its three languages. Only used inside stories.
_ITSELF = re.compile(
    r"\b(fictional|imagined|imaginary|invented|hypothetical|this|the|our) (next-day |future-news )?(scenario|edition|exercise|mock-?up)\b|\bscenario (report|edition|basis|details?)\b"
    r"|\bnews feed\b|\bsupplied\b.{0,20}\bfeed\b|\bedition\u2019?'?s (sole|only|close)\b"
    r"|\bscenario (immaginario|ipotetico|narrativo|di fantasia)\b|\b(questo|nello|nel nostro) scenario\b|\b(questa|di questa|nostra) edizione\b|\bsviluppo inventato\b"
    r"|\u0633\u0646\u0627\u0631\u06cc\u0648|\u0631\u0648\u0627\u06cc\u062a (\u0641\u0631\u0636\u06cc|\u062f\u0627\u0633\u062a\u0627\u0646\u06cc)", re.I)
# Looking back at an earlier edition is what follow-ups are for.
_BEFORE = re.compile(r"\bwe (first |had )?report|\bour (news)?paper|\bnostro giornale|\b(abbiamo|avevamo) (riferito|scritto|raccontato|riportato|dato notizia)|"
                     r"(\u06af\u0632\u0627\u0631\u0634|\u062e\u0628\u0631) (\u062f\u0627\u062f\u0647|\u062f\u0627\u062f\u06cc\u0645|\u06a9\u0631\u062f)|\u0646\u0648\u0634\u062a\u0647 \u0628\u0648\u062f\u06cc\u0645", re.I)
_SENTENCE = re.compile(r"(?<=[.!?\u061f])\s+")


def plain(page: str) -> str:
    return " ".join(html.unescape(re.sub(r"<style.*?</style>|<script.*?</script>|<[^>]+>", " ", page, flags=re.S | re.I)).split())


def _ask(llm: Any, prompt: str) -> Dict[str, Any]:
    content = llm.invoke(prompt).content
    if isinstance(content, list):
        content = "".join(p.get("text", "") for p in content if isinstance(p, dict))
    return json.JSONDecoder(strict=False).raw_decode(content[content.index("{"):])[0]


def _says(name: str, text: str) -> bool:
    """Whole words only: "Meta" is not in "metadata"."""
    return bool(re.search(r"(?<!\w)" + re.escape(name) + r"(?!\w)", text, re.I))


class Story:
    """One <article>: its pieces of text (and picture descriptions), which can be written again one by
    one while every tag, link and picture stays where it is."""

    def __init__(self, source: str):
        self.parts = _SPLIT.split(source)
        self.spots = []                     # (part, None) for text, (part, "alt") for a picture's description or order
        for i, part in enumerate(self.parts):
            if i % 2 == 0 and re.search(r"\w", part):
                self.spots.append((i, None))
            elif i % 2 and part.lower().startswith("<img"):
                self.spots += [(i, name) for name in ("alt", "data-photo") if re.search(rf'\b{name}="[^"]*\w', part)]

    def pieces(self) -> List[str]:
        raw = (re.search(rf'\b{name}="([^"]*)"', self.parts[i]).group(1) if name else self.parts[i] for i, name in self.spots)
        return [" ".join(html.unescape(t).split()) for t in raw]

    def write(self, pieces: List[str]):
        for (i, name), new, old in zip(self.spots, pieces, self.pieces()):
            if new == old:
                continue
            if name:
                self.parts[i] = re.sub(rf'\b{name}="[^"]*"', lambda _: f'{name}="{html.escape(new)}"', self.parts[i])
            else:
                lead, tail = re.match(r"\s*", self.parts[i]).group(), re.search(r"\s*$", self.parts[i]).group()
                self.parts[i] = lead + html.escape(new, quote=False) + tail

    def __str__(self):
        return "".join(self.parts)


def _retell(story: Story, names: List[str], llm: Any) -> bool:
    """The whole story again, about something invented. False when no try was usable."""
    old = story.pieces()
    ask = _RETELL.format(names=", ".join(names), n=len(old), pieces=json.dumps(old, ensure_ascii=False, indent=0))
    for _ in range(2):
        try:
            new = [" ".join(str(t).split()) for t in _ask(llm, ask).get("pieces") or []]
        except Exception as exc:
            print(f"TomorrowNews: a story was not retold ({type(exc).__name__}: {exc})")
            continue
        text = " ".join(new)
        if (len(new) == len(old) and all(new) and 0.6 < len(text) / len(" ".join(old)) < 1.6
                and not any(_says(n, text) for n in names)):
            story.write(new)
            return True
    return False


def _mend(story: Story, lines: List[str], llm: Any):
    """Only the lines that talk about the paper change. Without a usable answer they are dropped."""
    old = story.pieces()
    try:
        new = [" ".join(str(t).split()) for t in _ask(llm, _MEND.format(
            story="\n".join(old), n=len(lines), lines=json.dumps(lines, ensure_ascii=False, indent=0))).get("lines") or []]
    except Exception as exc:
        print(f"TomorrowNews: lines were dropped, not mended ({type(exc).__name__}: {exc})")
        new = []
    if len(new) != len(lines):
        new = [""] * len(lines)
    new = ["" if _ITSELF.search(t) or len(t) > len(line) + 40 else t[:1].upper() + t[1:] for t, line in zip(new, lines)]
    for line, put in zip(lines, new):
        old = [" ".join(piece.replace(line, put).split()) for piece in old]
    story.write(old)


def proofread(page: str, real: List[str], llm: Any) -> str:
    """The last look before printing: no invented harm to a real name, and no story that talks about the
    paper or its instructions. A real name means the whole story is told again about an invented one, because
    swapping the name alone left "ala Richelieu" in a story about "a museum" (2027-01-01). A line about the
    paper is mended on its own. Never raises: what can't be checked is printed as written."""
    chunks = re.split(r"(<article\b.*?</article>)", page, flags=re.S | re.I)
    stories = {n: Story(chunk) for n, chunk in enumerate(chunks) if n % 2}
    try:
        text = "\n\n".join(f"[{n}] " + "\n".join(story.pieces()) for n, story in stories.items())
        found = _ask(llm, _CHECK.format(real="\n".join(f"- {t}" for t in real) or "(none)", text=text[:60000])).get("trouble") or []
    except Exception as exc:
        print(f"TomorrowNews: the last check failed ({type(exc).__name__}: {exc})")
        found = []
    trouble: Dict[int, Dict[str, List[str]]] = {}
    for item in found:
        what = " ".join(str(item.get("what") or "").split()) if isinstance(item, dict) else ""
        if len(what) < 3 or item.get("kind") not in ("name", "leak"):
            continue
        if item["kind"] == "leak" and _BEFORE.search(what) and not _ITSELF.search(what):
            continue
        # The story it named, or when the words aren't in there, wherever they are.
        having = [n for n, story in stories.items() if any(_says(what, piece) for piece in story.pieces())]
        for n in [item.get("story")] if item.get("story") in having else having:
            if n in stories:
                trouble.setdefault(n, {"name": [], "leak": []})[item["kind"]].append(what)
    for n, story in stories.items():
        for piece in story.pieces():
            for sentence in _SENTENCE.split(piece):
                if _ITSELF.search(sentence):
                    told = trouble.setdefault(n, {"name": [], "leak": []})["leak"]
                    told += [] if any(sentence in t or t in sentence for t in told) else [sentence]
    for n, what in trouble.items():
        story = stories[n]
        print(f"TomorrowNews last check, story {n}: {what}")
        if what["leak"]:
            _mend(story, what["leak"], llm)
        if what["name"] and not _retell(story, what["name"], llm):
            print(f"TomorrowNews: story {n} is left out")
            chunks[n] = ""
            continue
        chunks[n] = str(story)
    return "".join(chunks)
