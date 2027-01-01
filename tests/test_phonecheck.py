"""A generated page must never be wider than a phone, and the check must never cost the page."""
import subprocess
import unittest
from unittest import mock

import phonecheck

HEAD = "<!DOCTYPE html><html><head><meta name='viewport' content='width=device-width'><style>{}</style></head><body>{}</body></html>"
LONG = "Reversing the Roles of Signal and Noise: Modeling Noise in Astronomical Images without Paired Data"
# The first ones the shared style handles alone, the others need the repair.
ALONE = {
    "nowrap link (2027-01-01)": HEAD.format("a.source{white-space:nowrap}.g{display:grid}", f"<div class=g><div class=c><a class=source href=x>{LONG}</a></div></div>"),
    "source boxes on a desktop (2027-01-01)": HEAD.format(".g{display:grid;grid-template-columns:repeat(3,1fr)}a{white-space:nowrap}", f"<div class=g>" + f"<div class=c><a href=x>{LONG}</a></div>" * 3 + "</div>"),
    "code in a grid": HEAD.format(".g{display:grid;grid-template-columns:1fr 1fr}", f"<div class=g><div><pre>{LONG * 4}</pre></div><p>x</p></div>"),
    "long word": HEAD.format("", "<h1>" + "Supercali" * 12 + "</h1>"),
    "code": HEAD.format("", f"<pre><code>{LONG * 3}</code></pre>"),
    "picture": HEAD.format("img{width:900px;min-width:900px}", "<img src='https://x.org/a.png'>"),
}
REPAIRED = {
    "table wider than a tablet": HEAD.format("td{white-space:nowrap}", f"<table><tr><td>{LONG}</td><td>{LONG}</td></tr></table>"),
    "fixed grid": HEAD.format(".g{display:grid;grid-template-columns:repeat(3,300px)}", f"<div class=g><p>{LONG}</p><p>{LONG}</p><p>{LONG}</p></div>"),
    "hidden overflow": HEAD.format("body{overflow-x:hidden}.g{display:grid;grid-template-columns:500px 1fr}", f"<div class=g><p>{LONG}</p><p>{LONG}</p></div>"),
    "wide only on a desktop": HEAD.format("@media(min-width:1201px){.g{display:grid;grid-template-columns:900px 900px}}", f"<div class=g><p>{LONG}</p><p>{LONG}</p></div>"),
    "pushed out": HEAD.format(".a{position:absolute;left:300px;width:300px}", f"<div class=a>{LONG}</div>"),
    "wide box in padding": HEAD.format("main{padding:0 40px}.w{width:640px}", f"<main><div class=w>{LONG} {LONG}</div></main>"),
}


def browser():
    from playwright.sync_api import sync_playwright

    started = sync_playwright().start()
    try:
        return started, started.chromium.launch()
    except Exception:
        started.stop()
        raise


class PhoneCheckTest(unittest.TestCase):
    def test_trouble_never_costs_the_page(self):
        for effect in (subprocess.TimeoutExpired("x", 1), OSError("no browser")):
            with mock.patch("phonecheck.subprocess.run", side_effect=effect):
                self.assertEqual(phonecheck.fit_for_phones("<p>x</p>", "t"), "<p>x</p>")
        with mock.patch("phonecheck.subprocess.run", return_value=mock.Mock(stdout='{"error": "no browser"}')):
            self.assertEqual(phonecheck.fit_for_phones("<p>x</p>", "t"), "<p>x</p>")

    def test_style_goes_at_the_end_of_the_head(self):
        self.assertEqual(phonecheck.add_style("<head></head><body>", "S"), "<head>S</head><body>")
        self.assertEqual(phonecheck.add_style("<p>", "S"), "<p>S")

    def test_wide_pages_end_up_fitting(self):
        try:
            started, chromium = browser()
        except Exception as exc:
            self.skipTest(f"no browser here ({type(exc).__name__})")
        try:
            picture = phonecheck._picture()
            for name, page in ALONE.items():
                result = phonecheck.check(page, chromium, picture)
                self.assertTrue(result["fits"] and result["page"] == page, (name, result["before"]))
            # Two columns that fit side by side stay side by side.
            page = phonecheck.check(REPAIRED["wide only on a desktop"], chromium, picture)["page"]
            tab = chromium.new_page(viewport={"width": 1440, "height": 800})
            tab.set_content(page)
            tops = tab.evaluate("[...document.querySelectorAll('p')].map(p => p.getBoundingClientRect().top)")
            tab.close()
            self.assertEqual(tops[0], tops[1])
            for name, page in REPAIRED.items():
                result = phonecheck.check(page, chromium, picture)
                self.assertNotEqual(result["page"], page, name)
                self.assertTrue(result["fits"], (name, result["after"]))
                self.assertEqual(result["page"].replace(result["page"][result["page"].find("<style data"):result["page"].rfind("</head>")], ""), page)
        finally:
            chromium.close()
            started.stop()


if __name__ == "__main__":
    unittest.main()
