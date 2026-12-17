"""The lettering prompt must tell the image model the order to read the balloons in."""
import unittest

from ComicBook.lettering import build_lettering_prompt, reading_order_rule


class ReadingOrderTest(unittest.TestCase):
    panel = {"dialogue": "SAYO: Where is it?\nTOMOE: Up there!", "caption": "Dawn."}

    def test_lines_are_numbered_in_script_order(self):
        p = build_lettering_prompt(self.panel, "", "en")
        self.assertLess(p.index("1. A balloon for the character called SAYO"),
                        p.index("2. A balloon for the character called TOMOE"))
        self.assertIn("READING ORDER", p)

    def test_order_is_by_height_and_mirrors_for_persian(self):
        en, fa = reading_order_rule(2, "en"), reading_order_rule(2, "fa")
        for rule in (en, fa):
            self.assertIn("LOWER than the one before", rule)
            self.assertIn("Never move, add, copy or remove a person", rule)
        self.assertIn("then left to right", en)
        self.assertIn("then right to left", fa)
        self.assertIn("top right corner", build_lettering_prompt(self.panel, "", "fa"))
        self.assertIn("top left corner", build_lettering_prompt(self.panel, "", "en"))

    def test_single_line_needs_no_order_rule(self):
        p = build_lettering_prompt({"dialogue": "SAYO: Hi."}, "", "en")
        self.assertNotIn("READING ORDER", p)


if __name__ == "__main__":
    unittest.main()
