import json
import unittest
from unittest import mock

from PIL import Image

from ComicBook import sheet_names as N

CAST = ("ADA BELL (dash) x\n".replace(" (dash) x", " \u2014 A detective. Visual: black braid. Exact outfit: ochre apron.")
        + "GENERAL QIN \u2014 A guard. Visual: long beard. Exact outfit: red armour.")


class Names(unittest.TestCase):
    def answers(self, second, third):
        """The first look finds both. The later looks are answered by what each cut-out really is."""
        calls = []

        def ask(content):
            calls.append(content)
            if len(calls) == 1:
                return {"people": [{"number": 1, "box": [100, 100, 300, 900]}, {"number": 2, "box": [600, 100, 800, 950]}]}
            listed = [line for line in content[0]["text"].split("\n") if line[:2] in ("1.", "2.")]
            ada = next(i for i, line in enumerate(listed, 1) if "apron" in line)
            return {"who": (second if len(calls) == 2 else third)(ada, 3 - ada)}
        return ask

    def find(self, second, third):
        with mock.patch.object(N, "_ask", self.answers(second, third)):
            return N.find_people(Image.new("RGB", (900, 600)), N.roster(CAST))[0]

    def test_a_name_needs_two_looks_that_agree(self):
        import random
        orders = []
        for seed in (7, 23):
            r = random.Random(seed)
            order, cuts = [0, 1], [0, 1]
            r.shuffle(order)
            r.shuffle(cuts)
            orders.append(cuts)
        right = [lambda ada, qin, c=c: [ada if i == 0 else qin for i in c] for c in orders]
        self.assertEqual(set(self.find(*right)), {0, 1})
        swapped = [lambda ada, qin, c=c: [qin if i == 0 else ada for i in c] for c in orders]
        self.assertEqual(self.find(*swapped), {})
        self.assertEqual(self.find(right[0], swapped[1]), {})
        self.assertEqual(set(self.find(right[0], lambda a, q: [0, 0])), {0, 1})
        self.assertEqual(self.find(lambda a, q: [0, 0], lambda a, q: [0, 0]), {})

    def test_speaker_capitals_are_not_how_the_story_writes_a_name(self):
        self.assertEqual([p["name"] for p in N.roster(CAST)], ["Ada Bell", "General Qin"])

    def test_only_words_of_the_story_are_accepted(self):
        with mock.patch.object(N, "_ask", return_value={"numbers": [0, 2]}):
            self.assertEqual(N.local_names(["Ada Bell", "General Qin"], {"loom": "دار", "ژنرال چین": "ژنرال چین"}, [], "fa"),
                             ["", "ژنرال چین"])
        self.assertEqual(N.local_names(["General Qin"], {"General Qin": "generale Qin"}, [], "it"), ["Generale Qin"])
        self.assertEqual(N.local_names(["Ada Bell"], {"Ada Bell": "Ada Bell"}, [], "fa"), [""])

    def test_names_belong_to_one_picture(self):
        from ComicBook.azurestorage import _sheet_cast
        row = {"character_sheet_url": "https://x/c/a.png", "sheet_cast_for": "a.png", "sheet_cast": json.dumps([{"x": 1}])}
        self.assertEqual(_sheet_cast(row), [{"x": 1}])
        self.assertEqual(_sheet_cast({**row, "character_sheet_url": "https://x/c/b.png"}), [])


if __name__ == "__main__":
    unittest.main()
