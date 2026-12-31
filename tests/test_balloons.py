import asyncio
import io
import os
import unittest
from unittest import mock

import numpy as np
from PIL import Image, ImageDraw

from ComicBook import balloons as B
from ComicBook.lettering import one_line_per_speaker

SPOTS = [(60, 40, 420, 190), (560, 230, 940, 380), (120, 560, 470, 720)]


def panel(joined=False, lettered=True):
    """A plain panel with a white wall in it (not a balloon) and three balloons with bars as writing."""
    image = Image.new("RGB", (1024, 1024), (70, 110, 90))
    pen = ImageDraw.Draw(image)
    pen.rectangle((600, 600, 1000, 1000), fill=(250, 250, 250))
    pen.rectangle((700, 700, 760, 900), fill=(20, 20, 20))
    if not lettered:
        return image
    if joined:
        pen.rectangle((225, 180, 260, 570), fill="white", outline="black", width=4)
    for left, top, right, bottom in SPOTS:
        pen.rounded_rectangle((left, top, right, bottom), 60, fill="white", outline="black", width=5)
    if joined:
        pen.rectangle((229, 176, 256, 574), fill="white")
    for left, top, right, bottom in SPOTS:
        for y in range(top + 45, bottom - 40, 34):
            for x in range(left + 60, right - 60, 26):
                pen.rectangle((x, y, x + 12, y + 20), fill="black")
    return image


def png(image):
    buf = io.BytesIO()
    image.save(buf, "PNG")
    return buf.getvalue()


class FindBalloons(unittest.TestCase):
    def boxes(self, found):
        return sorted((round(b["box"][0], -2), round(b["box"][1], -2)) for b in found)

    def test_only_what_the_lettering_added_is_a_balloon(self):
        found = B.find_balloons(panel(), panel(lettered=False))
        self.assertEqual(len(found), 3)

    def test_two_balloons_joined_by_a_bridge_are_still_two(self):
        self.assertEqual(len(B.find_balloons(panel(joined=True), panel(lettered=False))), 3)


class MatchLines(unittest.TestCase):
    LINES = ["You started this!", "We're not letting you take the line!", "…"]

    def test_order_is_the_scripts_not_the_pictures(self):
        self.assertEqual(B.match_lines(["WE'RE NOT LETTING YOU TAKE THE LINE!", "...", "YOU STARTED THIS!"], self.LINES),
                         {0: 1, 1: 2, 2: 0})

    def test_unsure_means_no_numbers(self):
        self.assertIsNone(B.match_lines(["YOU STARTED THIS! WE'RE NOT LETTING YOU TAKE THE LINE!", "..."], self.LINES))
        self.assertIsNone(B.match_lines(["Something else", "...", "You started this!"], self.LINES))
        self.assertIsNone(B.match_lines(["No.", "No."], ["No.", "No."]))

    def test_persian_spelling_variants_match(self):
        self.assertEqual(B.match_lines(["كتاب را بیاور", "نمي‌آیم"], ["نمی‌آیم!", "کتاب را بیاور."]), {0: 1, 1: 0})


class NumberPanel(unittest.TestCase):
    def run_panel(self, dialogue, texts, lang="en"):
        async def read(_image, found):
            by_place = {spot[0] // 100 * 100: text for spot, text in zip(SPOTS, texts)}
            return [by_place.get(b["box"][0] // 100 * 100, "") for b in found]
        with mock.patch.object(B, "read_balloons", read):
            return asyncio.run(B.number_panel(png(panel()), png(panel(lettered=False)), dialogue, lang))

    def test_numbers_never_touch_the_writing(self):
        out = self.run_panel("A: One line\nB: Another thing\nC: The third", ["The third", "One line", "Another thing"])
        before, after = np.asarray(panel()), np.asarray(Image.open(io.BytesIO(out)))
        changed = np.abs(before.astype(int) - after).max(axis=2) > 30
        self.assertTrue(0 < changed.sum() < 9000)
        writing = np.zeros(changed.shape, bool)
        for left, top, right, bottom in SPOTS:
            writing[top + 40:bottom - 34, left + 58:right - 58] = True
        self.assertFalse((changed & writing & (before.max(axis=2) < 40)).any())

    def test_persian_numbers_sit_on_the_right(self):
        out = self.run_panel("الف: یک خط\nب: چیز دیگر\nج: سومی اینجاست", ["یک خط", "چیز دیگر", "سومی اینجاست"], "fa")
        changed = np.abs(np.asarray(panel()).astype(int) - np.asarray(Image.open(io.BytesIO(out)))).max(axis=2) > 30
        left, top, right, bottom = SPOTS[0]
        self.assertGreater(np.where(changed[top - 30:bottom])[1].min(), (left + right) / 2 - 300)
        self.assertTrue(changed[top - 30:top + 60, right - 90:right + 30].any())
        self.assertFalse(changed[top - 30:top + 60, left - 30:left + 90].any())

    def test_one_line_gets_no_number(self):
        self.assertIsNone(asyncio.run(B.number_panel(b"", None, "A: Only me")))

    def test_the_font_has_both_kinds_of_digits(self):
        self.assertTrue(os.path.exists(B.FONT))
        self.assertEqual(B.digits(12, "fa"), "۱۲")


class ScriptLines(unittest.TestCase):
    def test_a_two_part_name_is_one_speaker(self):
        self.assertEqual(one_line_per_speaker("LEDA: Ehm... legge.\nCHIAMANTE MODEM-MA'AM: Ricevuto."),
                         "LEDA: Ehm... legge.\nCHIAMANTE MODEM-MA'AM: Ricevuto.")

    def test_names_from_the_cast_split_too_and_semicolons_go(self):
        self.assertEqual(B.script_lines("RUE: A little water.; Elian: I know. RUE: You can't.", "- Elian Voss: tall\n- Rue Bell: small"),
                         ["A little water.", "I know.", "You can't."])


if __name__ == "__main__":
    unittest.main()
