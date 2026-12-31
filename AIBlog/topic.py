"""Choose the day's paper before anything is written.

The writer used to look for its own topic, with a list of posts to avoid. That list held the
first 30 posts ever instead of the last 30 (see `recent_posts` in azurestorage.py), so in
December 2026 seven posts were about one and the same paper. Now:

1. a scout with web search proposes papers from fields that change every day,
2. code drops any whose page doesn't exist, or whose paper a recent post already used,
3. a reader who only sees titles says which of the rest repeat a recent post's subject,
4. code takes the first one left. The writer gets that paper and nothing to choose.
"""
import asyncio
import json
import os
import re
from datetime import date
from difflib import SequenceMatcher
from typing import Any, Dict, List, Optional

import requests

# Five a day. The start moves by one more every third day, so the field that comes first changes too.
FIELDS = (
    "language models: training and data", "robotics and control", "medicine and health",
    "computer vision and video", "AI safety, evaluation and interpretability",
    "reinforcement learning and games", "biology and chemistry", "speech, music and audio",
    "climate, weather and earth science", "agents and tool use",
    "theory of learning and optimisation", "physics, materials and astronomy",
    "efficient inference and hardware", "human and AI interaction, education and society",
    "generative images, 3D and design",
)
PER_DAY = 5
_ARXIV = re.compile(r"arxiv\.org/(?:abs|pdf|html)/(\d{4}\.\d{4,5})", re.I)

_SCOUT = """Today is {today}. Find recent AI research papers worth one in-depth blog post each.
Use web search. Give exactly one paper for each of these fields, in this order:
{fields}

Rules:
- Published in the last 60 days. Prefer the newest. Open the page and check the date.
- One specific result, method or finding, not a survey, a product announcement or a trend piece.
- Prefer papers whose finding would surprise or matter to a curious reader outside the field.
- "url" must be the paper's own page (arXiv abs page, journal, or conference page) that you really found.
- Avoid the subjects of these recent posts:
{recent}

Reply with ONLY a JSON object: {{"papers": [{{"field": "...", "title": "<the paper's exact title>",
"url": "...", "finding": "<one sentence>"}}, ...]}}"""

_COMPARE = """Below are the titles of recent blog posts and some candidate papers. For each candidate, decide
whether a regular reader would feel the blog had already covered it: the same paper, the same method, or
the same narrow question, even in other words. The same broad field is fine.

RECENT POSTS
{recent}

CANDIDATES
{candidates}

Reply with ONLY a JSON object: {{"repeats": ["<title of the recent post it repeats, or an empty string>", ...]}}
with exactly {n} entries."""


def fields_for(day: date) -> List[str]:
    start = day.toordinal() * PER_DAY + day.toordinal() // (len(FIELDS) // PER_DAY)
    return [FIELDS[(start + i) % len(FIELDS)] for i in range(PER_DAY)]


def arxiv_id(url: str) -> str:
    found = _ARXIV.search(url or "")
    return found.group(1) if found else ""


def same_source(a: str, b: str) -> bool:
    if arxiv_id(a) or arxiv_id(b):
        return arxiv_id(a) == arxiv_id(b)
    clean = lambda u: re.sub(r"^https?://(www\.)?|[?#].*$|/$", "", (u or "").lower())  # noqa: E731
    return bool(clean(a)) and clean(a) == clean(b)


def _parse(content: Any) -> Dict[str, Any]:
    if isinstance(content, list):
        content = "".join(p.get("text", "") for p in content if isinstance(p, dict))
    text = str(content or "")
    return json.JSONDecoder(strict=False).raw_decode(text[text.index("{"):])[0]


def real_title(url: str, claimed: str) -> str:
    """The paper's title as its own page gives it, or "" when the page isn't there or is another paper."""
    paper = arxiv_id(url)
    try:
        page = requests.get(f"https://export.arxiv.org/abs/{paper}" if paper else url, timeout=20,
                            headers={"User-Agent": "Mozilla/5.0"})
    except requests.RequestException:
        return ""
    if not paper:
        # Journals often refuse scripts (401/403) for pages that exist, so only a clear miss counts.
        return "" if page.status_code in (404, 410) or page.status_code >= 500 else claimed
    found = re.search(r'name="citation_title" content="([^"]+)"', page.text)
    if page.status_code != 200 or not found:
        return ""
    title = " ".join(found.group(1).split())
    return title if SequenceMatcher(None, title.lower(), claimed.lower()).ratio() >= 0.6 else ""


def _model(search: bool):
    from langchain_openai import AzureChatOpenAI
    from llm_runtime import STATELESS_CHAT_KWARGS

    llm = AzureChatOpenAI(azure_deployment=os.environ["AZURE_OPENAI_MODEL"],
                          api_version=os.environ["AZURE_OPENAI_API_VERSION"], use_responses_api=True,
                          output_version="responses/v1", max_retries=3, **STATELESS_CHAT_KWARGS)
    return llm.bind_tools([{"type": "web_search"}]) if search else llm


async def choose_paper(recent: List[Dict[str, str]], today: date) -> Optional[Dict[str, str]]:
    """{title, url, field, finding}, or None when no candidate survives. Never raises."""
    titles = "\n".join(f"- {p['title']}" for p in recent) or "- (none)"
    try:
        reply = await _model(True).ainvoke(_SCOUT.format(
            today=today.isoformat(), recent=titles, fields="\n".join(f"- {f}" for f in fields_for(today))))
        papers = [p for p in _parse(reply.content).get("papers") or [] if p.get("url") and p.get("title")]
        checked = await asyncio.gather(*(asyncio.to_thread(real_title, p["url"], p["title"]) for p in papers))
        fresh = [{**p, "title": t} for p, t in zip(papers, checked)
                 if t and not any(same_source(p["url"], r.get("source", "")) for r in recent)]
        if not fresh:
            print(f"AIBlog: none of {len(papers)} proposed papers can be used")
            return None
        reply = await _model(False).ainvoke(_COMPARE.format(
            recent=titles, n=len(fresh), candidates="\n".join(f"{i}. {p['title']}: {p.get('finding', '')}"
                                                              for i, p in enumerate(fresh, 1))))
        repeats = _parse(reply.content).get("repeats") or []
        for paper, repeat in zip(fresh, repeats):
            print(f"AIBlog candidate: {paper['title'][:90]} | {'repeats ' + repeat[:60] if repeat else 'new'}")
            if not repeat:
                return paper
    except Exception as exc:
        print(f"AIBlog topic choice failed ({type(exc).__name__}: {exc}); the writer will look for one")
    return None


def with_source(html: str, paper: Optional[Dict[str, str]]) -> str:
    """Make sure the post links the paper it is about (the post of 2026-12-27 linked nothing)."""
    if not paper or any(same_source(u, paper["url"]) for u in re.findall(r'href="([^"]+)"', html)):
        return html
    from html import escape
    line = (f'<p style="margin:2rem 0">Paper: <a href="{escape(paper["url"], quote=True)}">'
            f'{escape(paper["title"])}</a></p>')
    at = html.lower().rfind("</article>")
    at = at if at >= 0 else html.lower().rfind("</body>")
    return html[:at] + line + html[at:] if at >= 0 else html + line
