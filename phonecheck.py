"""Does a generated page fit the screen, from a phone to a desktop?

The blog and the newspaper write their own layout every day, so any day can bring a rule nobody
thought of: on 2027-01-01 a `white-space: nowrap` on the source links made the post twice as wide as
the screen, and the same links were too wide on a desktop too, which nobody had measured. Before a page is stored
it is opened here at phone, tablet and desktop widths, with the same style the Worker adds (phone_fit.json), and measured. Too wide: the boxes that stick out get a repair rule, and it is measured again.

    python phonecheck.py page.html [...]      # measure files, change nothing

It runs in its own process, because the blog's job already has an event loop, and because whatever goes
wrong in a browser must never cost the day's page.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
# A repair only counts for the kind of screen it was made for, so a fix for a phone never flattens the desktop page.
BANDS = (("(max-width:700px)", (360, 390)), ("(min-width:700.02px) and (max-width:900px)", (768,)),
         ("(min-width:900.02px) and (max-width:1200px)", (1024,)), ("(min-width:1200.02px)", (1440,)))
WIDTHS = tuple(w for _, widths in BANDS for w in widths)
with open(os.path.join(ROOT, "phone_fit.json"), encoding="utf-8") as _f:
    FIT = "<style>" + "".join(json.load(_f)["css"]) + "</style>"
MARK = "data-phone-repair"

# What sticks out of the screen and can't be reached by scrolling a box of its own. A page that hides its
# overflow is measured too: cut-off text is as bad as a wide page.
MEASURE = r"""() => {
  const W = document.documentElement.clientWidth, out = [];
  const inBox = (e) => { for (let p = e.parentElement; p && p !== document.body; p = p.parentElement)
      if (/auto|scroll/.test(getComputedStyle(p).overflowX)) return true; return false; };
  for (const e of document.body.querySelectorAll('*')) {
    const s = getComputedStyle(e), r = e.getBoundingClientRect();
    if (!r.width || !r.height || s.visibility === 'hidden' || e.closest('[aria-hidden=true],svg svg')) continue;
    if (e.ownerSVGElement) continue;
    const text = [...e.childNodes].some(n => n.nodeType === 3 && n.textContent.trim());
    if (!text && !/^(IMG|VIDEO|IFRAME|TABLE|PRE|SVG|CANVAS)$/i.test(e.tagName)) continue;
    if ((r.right > W + 1.5 || r.left < -1.5) && !inBox(e)) out.push(e);
  }
  return {wide: Math.max(document.documentElement.scrollWidth, document.body.scrollWidth) - W, out};
}"""
REPORT = "() => { const m = (" + MEASURE + ")(); return {wide: m.wide, out: m.out.slice(0, 6).map(e => e.tagName.toLowerCase() + (e.className && e.className.baseVal === undefined ? '.' + String(e.className).trim().replace(/\\s+/g, '.') : '') + ' ' + Math.round(e.getBoundingClientRect().right) + ' ' + e.textContent.trim().slice(0, 40)), n: m.out.length}; }"
# Every box from a too wide element up to the body: grids become one column, flex rows wrap, fixed sizes go.
# On wider screens in small steps, so the columns stay if they can: first boxes may shrink and lines break, then
# the grid takes as many columns as fit, and only then it becomes one column.
REPAIR = "([step, phone]) => { const m = (" + MEASURE + ")(); const W = innerWidth, seen = new Map();" + r"""
  const all = m.out.length ? m.out : [...document.body.querySelectorAll('*')].filter(e => e.getBoundingClientRect().right > W + 1.5);
  const name = (e) => { const c = [...e.classList].map(x => '.' + CSS.escape(x)).join(''); if (e.id) return '#' + CSS.escape(e.id);
    if (c) return e.tagName.toLowerCase() + c; const p = e.parentElement;
    return (p && p !== document.body ? name(p) + '>' : 'body>') + e.tagName.toLowerCase(); };
  for (const o of all.slice(0, 60)) for (let e = o; e && e !== document.body; e = e.parentElement) {
    const s = getComputedStyle(e), d = ['min-width:0!important', 'max-width:100%!important', 'box-sizing:border-box!important'];
    if (e.closest('table,pre,svg') && !/^(TABLE|PRE|SVG)$/i.test(e.tagName)) continue;
    if (!phone && e === o) d.push('white-space:normal!important', 'overflow-wrap:anywhere!important');
    if (/^TABLE$/i.test(e.tagName)) d.push('display:block!important', 'overflow-x:auto!important');
    if (/grid/.test(s.display) && !phone && step === 1) d.push('grid-template-columns:repeat(auto-fit,minmax(min(100%,240px),1fr))!important', 'grid-template-areas:none!important');
    if (/grid/.test(s.display) && (phone || step > 1)) d.push('grid-template-columns:minmax(0,1fr)!important', 'grid-template-areas:none!important', 'grid-auto-flow:row!important');
    if (/flex/.test(s.display)) d.push('flex-wrap:wrap!important');
    if (s.gridColumnStart !== 'auto' && (phone || step > 0)) d.push('grid-column:auto!important');
    if (s.columnCount !== 'auto' || s.columnWidth !== 'auto') d.push('columns:auto!important');
    if ((phone || step > 0) && (e === o || e.getBoundingClientRect().right > W + 1.5)) { d.push('width:auto!important', 'margin-left:0!important', 'margin-right:0!important');
      if (s.position === 'absolute' || s.position === 'fixed') d.push('position:static!important');
      if (s.transform !== 'none') d.push('transform:none!important'); }
    if (step > 0 && e === o) d.push('overflow-x:auto!important', 'white-space:normal!important', 'letter-spacing:normal!important');
    const key = name(e); seen.set(key, new Set([...(seen.get(key) || []), ...d]));      // the same box can be met twice
  }
  return [...seen].map(([k, v]) => k + '{' + [...v].join(';') + '}').join(''); }"""


def add_style(page: str, style: str) -> str:
    at = re.search(r"</head>", page, re.I)
    return page[:at.start()] + style + page[at.start():] if at else page + style


def _picture() -> bytes:
    from io import BytesIO

    from PIL import Image

    out = BytesIO()
    Image.new("RGB", (1536, 1024), (200, 205, 215)).save(out, "PNG")
    return out.getvalue()


def check(page: str, browser, picture: bytes, repair: bool = True) -> dict:
    """{'page', 'before': {width: report}, 'after': {...}} for one page. The real pictures aren't downloaded, a grey
    one of the usual size stands in."""
    def open_at(html: str, width: int):
        tab = browser.new_page(viewport={"width": width, "height": 800}, device_scale_factor=1)
        tab.route("**/*", lambda route: route.fulfill(body=picture, content_type="image/png")
                  if route.request.resource_type == "image" else route.continue_())
        tab.set_content(add_style(html, FIT), wait_until="load", timeout=30000)
        tab.wait_for_timeout(400)
        return tab

    def measure(html: str) -> dict:
        found = {}
        for width in WIDTHS:
            tab = open_at(html, width)
            found[width] = tab.evaluate(REPORT)
            tab.close()
        return found

    def bad(found: dict, widths=WIDTHS) -> list[int]:
        return [w for w in widths if found[w]["wide"] > 1 or found[w]["n"]]

    before = after = measure(page)
    for step in range(3 if repair else 0):
        if not bad(after):
            break
        style = ""
        for media, widths in BANDS:
            for width in bad(after, widths)[:1]:
                tab = open_at(page, width)
                style += f"@media{media}{{{tab.evaluate(REPAIR, [step, width < 700])}}}"
                tab.close()
        page = add_style(page, f"<style {MARK}>{style}</style>")
        after = measure(page)
    return {"page": page, "before": before, "after": after, "fits": not bad(after)}


def fit_for_phones(page: str, label: str) -> str:
    """The page, repaired if it was too wide. Without a browser, or on any trouble, the page as it came."""
    try:
        run = subprocess.run([sys.executable, os.path.abspath(__file__), "--pipe"], input=json.dumps(page), text=True,
                             capture_output=True, timeout=180, cwd=ROOT)
        result = json.loads(run.stdout)
    except Exception as exc:
        print(f"[phonecheck] {label}: NOT CHECKED ({type(exc).__name__}: {str(exc)[:200]})")
        return page
    if "error" in result:
        print(f"[phonecheck] {label}: NOT CHECKED ({result['error'][:300]})")
        return page
    state = "fits" if result["page"] == page else "was too wide, repaired"
    if not result["fits"]:
        state = "STILL TOO WIDE after the repair"
    print(f"[phonecheck] {label}: {state} at {', '.join(map(str, WIDTHS))} px"
          + ("" if state == "fits" else f" | before {result['before']} | after {result['after']}"))
    return result["page"]


def _main(argv: list[str]) -> int:
    from playwright.sync_api import sync_playwright

    if argv == ["--pipe"]:
        page = json.load(sys.stdin)
        try:
            with sync_playwright() as p:
                browser = p.chromium.launch()
                result = check(page, browser, _picture())
                browser.close()
        except Exception as exc:
            result = {"error": f"{type(exc).__name__}: {exc}"}
        print(json.dumps(result))
        return 0
    worst = 0
    with sync_playwright() as p:
        browser, picture = p.chromium.launch(), _picture()
        for path in argv:
            with open(path, encoding="utf-8") as f:
                result = check(f.read(), browser, picture)
            ok = result["page"] and not any(m["wide"] > 1 or m["n"] for m in result["before"].values())
            print(f"{os.path.basename(path)}: {'fits' if ok else 'TOO WIDE, repair ' + ('works' if result['fits'] else 'FAILS')}",
                  "" if ok else json.dumps(result["before"], ensure_ascii=False)[:500], flush=True)
            worst |= not ok
        browser.close()
    return int(worst)


if __name__ == "__main__":
    sys.exit(_main(sys.argv[1:]))
