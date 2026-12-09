"""Panel image links come from code, never from the model's text (ComicBook/panel_images.py).

Run: .venv/bin/python -m unittest discover -s tests
No Azure access needed: the storage calls are replaced by fakes.
"""
import ast
import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from ComicBook.panel_images import (  # noqa: E402
    blob_name,
    closest,
    missing_images,
    page_image_urls,
    register_image,
    resolve_panel_images,
    verify_pages,
)

BASE = "https://pkrstr.blob.core.windows.net/comicbook-html/"
# The two real cases, as stored before the repair on 2026-12-09.
REAL_1007 = BASE + "20261007_0334_1e7bf1bf-a08d-4b83-aaf2-a6747fa636a3.png"
TYPED_1007 = BASE + "20261007_0334_1e7bf1bf-a08d-4b1f-bb0c0cca?"
REAL_1019 = BASE + "20261019_0013_ce43af5d-8f63-45f5-8f1a-37908364ff26.png"
TYPED_1019 = BASE + "20261019_0013_ce43af5d-8f63-45dd-99bf-2d523c61ff26.png"
# Another panel drawn in the same minute: shares only the date/time head.
SAME_MINUTE = BASE + "20261007_0334_9a0c2d11-5e7f-4b21-8c3d-0f1e2d3c4b5a.png"


class ClosestTest(unittest.TestCase):
    def test_blob_name_drops_the_query(self):
        self.assertEqual(blob_name(TYPED_1007), "20261007_0334_1e7bf1bf-a08d-4b1f-bb0c0cca")
        self.assertEqual(blob_name(REAL_1019 + "?sv=x"), blob_name(REAL_1019))

    def test_the_two_real_retyped_links_find_their_images(self):
        self.assertEqual(closest(TYPED_1007, [SAME_MINUTE, REAL_1007]), REAL_1007)
        self.assertEqual(closest(TYPED_1019, [REAL_1007, REAL_1019]), REAL_1019)

    def test_a_different_panel_of_the_same_minute_is_not_a_match(self):
        self.assertIsNone(closest(TYPED_1007, [SAME_MINUTE]))

    def test_an_unused_image_wins_over_one_already_on_the_page(self):
        twin = REAL_1007.replace("a6747fa636a3", "a6747fa636a4")
        self.assertEqual(closest(TYPED_1007, [REAL_1007, twin], taken={REAL_1007}), twin)


class ResolveTest(unittest.TestCase):
    def setUp(self):
        self.images = {}
        self.a = register_image(self.images, REAL_1007)
        self.b = register_image(self.images, SAME_MINUTE)

    def test_register_gives_one_id_per_url(self):
        self.assertEqual((self.a, self.b), ("img_1", "img_2"))
        self.assertEqual(register_image(self.images, REAL_1007), "img_1")

    def test_ids_become_the_issued_urls(self):
        panels = [{"number": 1, "image_id": "img_2"}, {"number": 2, "image_id": "img_1"}]
        self.assertEqual(resolve_panel_images(panels, self.images), [])
        self.assertEqual([p["image_url"] for p in panels], [SAME_MINUTE, REAL_1007])
        self.assertNotIn("image_id", panels[0])

    def test_a_retyped_url_is_only_a_hint(self):
        panels = [{"number": 6, "image_url": TYPED_1007}]
        notes = resolve_panel_images(panels, self.images)
        self.assertEqual(panels[0]["image_url"], REAL_1007)
        self.assertEqual(len(notes), 1)

    def test_a_made_up_url_takes_the_next_unused_image(self):
        panels = [{"number": 1, "image_id": "img_1"},
                  {"number": 2, "image_url": "https://example.com/whatever.png"}]
        resolve_panel_images(panels, self.images)
        self.assertEqual(panels[1]["image_url"], SAME_MINUTE)

    def test_no_model_written_url_survives(self):
        panels = [{"number": 1, "image_id": "img_1", "base_image_url": TYPED_1007, "lettered": True}]
        resolve_panel_images(panels, self.images)
        self.assertEqual(panels[0], {"number": 1, "image_url": REAL_1007})

    def test_nothing_issued_leaves_the_panel_empty_for_the_check_to_catch(self):
        panels = [{"number": 1, "image_url": TYPED_1007}]
        resolve_panel_images(panels, {})
        self.assertEqual(panels[0]["image_url"], "")
        self.assertEqual(missing_images([panels[0]["image_url"]], lambda u: True), [""])


class VerifyTest(unittest.TestCase):
    def test_missing_images_uses_the_check_and_skips_inline_images(self):
        exists = {REAL_1007: True, TYPED_1007: False}.get
        self.assertEqual(missing_images([REAL_1007, TYPED_1007, "data:image/png;base64,x"], exists),
                         [TYPED_1007])

    def test_verify_pages_repairs_every_language_and_reports_the_rest(self):
        page = f'<img src="{REAL_1019}" alt="Panel 1"><img src="{TYPED_1007}" alt="Panel 6">'
        lost = BASE + "20261007_0400_00000000-0000-0000-0000-000000000000.png"
        pages = {"en": page, "it": page + f'<img src="{lost}">'}
        on_disk = {REAL_1007, REAL_1019, SAME_MINUTE}
        fixed, plan, still = verify_pages(pages, lambda missing: sorted(on_disk),
                                          exists=lambda u: u in on_disk)
        self.assertEqual(plan, {TYPED_1007: REAL_1007})
        self.assertEqual(still, [lost])
        for html in fixed.values():
            self.assertIn(REAL_1007, page_image_urls(html))
            self.assertNotIn(TYPED_1007, html)

    def test_a_clean_page_is_left_alone(self):
        page = f'<img src="{REAL_1007}">'
        self.assertEqual(verify_pages({"en": page}, lambda m: [], exists=lambda u: True),
                         ({"en": page}, {}, []))


class ModelNeverWritesUrlsTest(unittest.TestCase):
    """Structural: no comic tool takes a URL from the model, and the Cartoonist is told ids."""

    def _source(self, rel):
        with open(os.path.join(ROOT, rel), encoding="utf-8") as fh:
            return ast.parse(fh.read())

    def test_no_function_tool_has_a_url_parameter(self):
        tree = self._source("ComicBook/tools/agent_tools.py")
        tools = [n for n in ast.walk(tree)
                 if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
                 and any(getattr(d, "id", None) == "function_tool" for d in n.decorator_list)]
        self.assertTrue(any(t.name == "generate_panel_image" for t in tools))
        for tool in tools:
            for arg in tool.args.args:
                self.assertNotIn("url", arg.arg.lower(), f"{tool.name}({arg.arg})")

    def test_the_cartoonist_assembles_from_image_ids(self):
        tree = self._source("ComicBook/agents.py")
        text = next(n.value.value for n in tree.body if isinstance(n, ast.Assign)
                    and getattr(n.targets[0], "id", "") == "CARTOONIST_INSTRUCTIONS")
        self.assertIn('"image_id": "img_1"', text)
        self.assertNotIn("image_url", text)
        self.assertNotIn("reference_url", text)


if __name__ == "__main__":
    unittest.main()
