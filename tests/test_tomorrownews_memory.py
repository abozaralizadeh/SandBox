"""The newspaper's memory of itself, and the check on real names."""
import importlib.util
import json
import os
import types
import unittest
from datetime import date, timedelta

_spec = importlib.util.spec_from_file_location(
    "tn_memory", os.path.join(os.path.dirname(os.path.dirname(__file__)), "TomorrowNews", "memory.py"))
memory = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(memory)

STORIES = ('<style>.Acme{}</style><h1>Tomorrow News</h1><div>A scenario edition: imagined.</div>'
           '<article><h2>Acme &amp; Sons shuts its Kings Hall</h2><img src="https://x/Acme.png" alt="Acme &amp; Sons shop">'
           '<p>Acme &amp; Sons said nothing.</p></article>\n'
           '<article><h3>Snow falls</h3><p>Roads are <b>shut</b>. This scenario is the edition\u2019s sole snow story.</p></article>')
PAGE = ('<style>.Acme{}</style><h1>Tomorrow News</h1><h2>Acme &amp; Sons enters administration today</h2>'
        '<img src="https://x/Acme.png" alt="Acme"><p>Acme &amp; Sons said nothing. Acmeville is fine.</p>')


class Memory(unittest.TestCase):
    def test_headlines_and_past(self):
        self.assertEqual(memory.headlines(PAGE), ["Acme & Sons enters administration today"])
        self.assertIn("2026-12-30: Acme & Sons enters", memory.past_block({"2026-12-30": PAGE}))
        self.assertEqual(memory.past_block({}), "")

    def test_a_photo_order_is_retold_with_its_story(self):
        story = memory.Story('<article><img data-photo="The Louvre in Paris" alt="Il Louvre"><p>Testo</p></article>')
        self.assertEqual(story.pieces(), ["Il Louvre", "The Louvre in Paris", "Testo"])
        story.write(["Il museo", 'A "new" museum', "Testo"])
        self.assertEqual(str(story), '<article><img data-photo="A &quot;new&quot; museum" alt="Il museo"><p>Testo</p></article>')

    def test_every_desk_gets_its_day(self):
        seen = {d for i in range(23) for d in memory.desks_for(date(2027, 1, 1) + timedelta(days=i))}
        self.assertEqual(seen, set(memory.DESKS))

    def read(self, *replies):
        """Run the last check against a model that gives these replies, one after the other."""
        asked = []

        class Model:
            def invoke(self, prompt):
                asked.append(prompt)
                reply = replies[min(len(asked), len(replies)) - 1]
                if isinstance(reply, Exception):
                    raise reply
                return types.SimpleNamespace(content=[{"type": "text", "text": json.dumps(reply) if isinstance(reply, dict) else reply}])

        return memory.proofread(STORIES, [], Model()), asked

    def test_a_real_name_means_the_whole_story_is_told_again(self):
        new = ["Bell &  Vale shuts its Green Hall", "A Bell & Vale shop", "Bell & Vale said nothing."]
        out, asked = self.read({"trouble": [{"story": 1, "kind": "name", "what": "Acme & Sons"}]}, {"pieces": new}, {"lines": [""]})
        self.assertIn("<h2>Bell &amp; Vale shuts its Green Hall</h2>", out)
        self.assertIn('<img src="https://x/Acme.png" alt="A Bell &amp; Vale shop">', out)
        self.assertNotIn("Acme &amp; Sons", out)
        self.assertEqual(len(asked), 3)

    def test_a_story_that_keeps_the_real_name_is_left_out(self):
        keeps = {"pieces": ["Acme & Sons shuts", "x", "y"]}
        out, _ = self.read({"trouble": [{"story": 1, "kind": "name", "what": "Acme & Sons"}]}, keeps, keeps, {"lines": [""]})
        self.assertNotIn("Acme &amp; Sons", out)
        self.assertIn("Snow falls", out)

    def test_the_paper_never_talks_about_itself_in_a_story(self):
        # The model saw nothing, code did; an unusable answer drops the line. The masthead may say it.
        for answer in ({"lines": [""]}, "no json", {"lines": ["Still a scenario edition."]}):
            out, _ = self.read({"trouble": []}, answer)
            self.assertIn("<p>Roads are <b>shut</b>.</p>", out.replace(". </p>", ".</p>"))
            self.assertIn("A scenario edition: imagined.", out)

    def test_a_failed_check_prints_the_page(self):
        out, _ = self.read(RuntimeError("down"))
        self.assertIn("Acme &amp; Sons shuts", out)

    def test_names_are_whole_words(self):
        self.assertFalse(memory._says("Meta", "metadata and treatment"))
        self.assertTrue(memory._says("Meta", "said Meta."))


if __name__ == "__main__":
    unittest.main()
