"""Read the day's paper in full, so the writer has it in front of it.

The writer has a browser and was told to open the full paper. When the browser is missing it only
has search results, and nobody notices. Now code fetches the text, and a paper that can't be read
isn't chosen. arXiv has a web version of nearly every new paper, with the formulas as
LaTeX, which is far better to read than a PDF.
"""
import re
from typing import Optional

import requests
from bs4 import BeautifulSoup

from AIBlog.topic import arxiv_id

LIMIT = 90_000            # characters, about 23k tokens. The reference list and appendices go first
ENOUGH = 6_000            # less than this is an abstract or a cookie page, not a paper
_AGENT = {"User-Agent": "Mozilla/5.0"}


def _tidy(text: str) -> str:
    text = re.sub(r"[ \t\u00a0]+", " ", text)
    return re.sub(r"\s*\n\s*(\n\s*)*", "\n", text).strip()


def paper_text(page: str) -> str:
    """The readable text of a paper's web page: headings marked, formulas as LaTeX, tables as rows."""
    soup = BeautifulSoup(page, "lxml")
    root = soup.find("article") or soup.find("main") or soup.body or soup
    for junk in root.select("script, style, nav, header, footer, button, svg, .ltx_bibliography, "
                            ".ltx_page_footer, .ltx_role_affiliations, .ltx_authors, .ltx_dates"):
        junk.decompose()
    for math in root.find_all("math"):
        math.replace_with(f" {math.get('alttext') or math.get_text(' ')} ")
    for row in root.find_all("tr"):
        cells = [_tidy(c.get_text(" ")).replace("\n", " ") for c in row.find_all(["td", "th"], recursive=False)]
        if any(cells):
            row.replace_with("\n" + " | ".join(cells) + "\n")
    for head in root.find_all(re.compile("^h[1-6]$")):
        head.replace_with("\n\n## " + " ".join(head.get_text(" ").split()) + "\n")
    for block in root.find_all(["p", "li", "figcaption", "div", "section", "table"]):
        block.append("\n")
    return _tidy(root.get_text())


def shorten_paper(text: str, limit: int = LIMIT) -> str:
    """Drop the appendices first; if it is still too long, keep the start and the end of the body."""
    if len(text) <= limit:
        return text
    appendix = re.search(r"\n## (Appendix\b|A(\.|\s)?\s?[A-Z]|Supplement)", text[ENOUGH:])
    if appendix:
        text = text[:ENOUGH + appendix.start()]
    if len(text) <= limit:
        return text
    head = int(limit * 0.75)
    return text[:head] + "\n[... part of the paper left out here ...]\n" + text[-(limit - head):]


def read_paper(url: str) -> Optional[str]:
    """The paper's text, or None when only an abstract (or nothing) can be reached. Never raises."""
    paper = arxiv_id(url)
    pages = [f"https://arxiv.org/html/{paper}", f"https://ar5iv.labs.arxiv.org/html/{paper}"] if paper else [url]
    for page in pages:
        try:
            got = requests.get(page, timeout=40, headers=_AGENT)
            if got.status_code != 200 or "html" not in got.headers.get("content-type", ""):
                continue
            text = paper_text(got.text)
        except Exception as exc:  # noqa: BLE001 - without the text the writer still has its tools
            print(f"AIBlog: could not read {page}: {type(exc).__name__}")
            continue
        if len(text) >= ENOUGH:
            return shorten_paper(text)
    return None
