"""The "Episode N • date" line under a comic's title comes from code, never from the model.

On 2026-12-10 the English page said "Episode 2 • 2025-03-08": the Cartoonist passed that date to
assemble_layout and the page printed it. 25 stored pages had a wrong date or number like that.

Run: .venv/bin/python -m unittest discover -s tests
"""
import ast
import os
import sys
import unittest
from datetime import datetime, timezone

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from ComicBook.helpers import _assemble_html, episode_meta_line, fix_episode_meta  # noqa: E402

DAY = datetime(2026, 12, 10, 1, 23, tzinfo=timezone.utc)
PANELS = [{"number": 1, "image_url": "https://example.com/a.png", "size": "wide"}]


class MetaLineTest(unittest.TestCase):
    def test_one_format_for_every_language_and_every_date_shape(self):
        self.assertEqual(episode_meta_line("en", 2, DAY), "Episode 2 &bull; 2026-12-10")
        self.assertEqual(episode_meta_line("it", 2, "20261210"), "Episodio 2 &bull; 2026-12-10")
        self.assertEqual(episode_meta_line("fa", 2, "2026-12-10"), "قسمت 2 &bull; 2026-12-10")

    def test_the_page_prints_the_real_date_in_every_language(self):
        for lang in ("en", "it", "fa"):
            html = _assemble_html("Title", 2, DAY, "recap", "teaser", PANELS, lang=lang)
            self.assertIn(f'<div class="comic-meta">{episode_meta_line(lang, 2, DAY)}</div>', html)
            self.assertNotIn("2025", html)


class FixStoredPageTest(unittest.TestCase):
    PAGE = '<h1>T</h1>\n<div class="comic-meta">Episode 2 &bull; 2025-03-08</div>\n<p>x</p>'

    def test_a_made_up_date_is_replaced(self):
        fixed, old, new = fix_episode_meta(self.PAGE, "en", 2, "20261210")
        self.assertEqual(old, "Episode 2 &bull; 2025-03-08")
        self.assertEqual(new, "Episode 2 &bull; 2026-12-10")
        self.assertEqual(fixed, self.PAGE.replace("2025-03-08", "2026-12-10"))

    def test_a_wrong_number_or_another_format_is_replaced(self):
        page = '<div class="comic-meta">Episode 1 &bull; December 9, 2026</div>'
        fixed, _, _ = fix_episode_meta(page, "en", 7, "20261209")
        self.assertEqual(fixed, '<div class="comic-meta">Episode 7 &bull; 2026-12-09</div>')

    def test_a_right_line_or_a_page_without_one_is_left_alone(self):
        right = '<div class="comic-meta">Episodio 2 &bull; 2026-12-10</div>'
        self.assertEqual(fix_episode_meta(right, "it", 2, "20261210")[0], right)
        self.assertEqual(fix_episode_meta("<p>no heading</p>", "en", 2, "20261210")[0],
                         "<p>no heading</p>")


class ModelCannotPassTheDateTest(unittest.TestCase):
    def test_assemble_layout_takes_no_date_or_episode_number(self):
        with open(os.path.join(ROOT, "ComicBook/tools/agent_tools.py"), encoding="utf-8") as fh:
            tree = ast.parse(fh.read())
        tool = next(n for n in ast.walk(tree)
                    if isinstance(n, ast.AsyncFunctionDef) and n.name == "assemble_layout")
        names = {a.arg for a in tool.args.args}
        self.assertFalse(names & {"date", "episode_number", "episode_date"}, names)


if __name__ == "__main__":
    unittest.main()
