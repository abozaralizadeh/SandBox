"""The newspaper's memory of itself, and the check on real names."""
import importlib.util
import os
import types
import unittest
from datetime import date, timedelta

_spec = importlib.util.spec_from_file_location(
    "tn_memory", os.path.join(os.path.dirname(os.path.dirname(__file__)), "TomorrowNews", "memory.py"))
memory = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(memory)

PAGE = ('<style>.Acme{}</style><h1>Tomorrow News</h1><h2>Acme &amp; Sons enters administration today</h2>'
        '<img src="https://x/Acme.png" alt="Acme"><p>Acme &amp; Sons said nothing. Acmeville is fine.</p>')


class Llm:
    def __init__(self, reply):
        self.reply = reply

    def invoke(self, _):
        if isinstance(self.reply, Exception):
            raise self.reply
        return types.SimpleNamespace(content=[{"type": "text", "text": self.reply}])


class Memory(unittest.TestCase):
    def test_headlines_and_past(self):
        self.assertEqual(memory.headlines(PAGE), ["Acme & Sons enters administration today"])
        self.assertIn("2026-12-30: Acme & Sons enters", memory.past_block({"2026-12-30": PAGE}))
        self.assertEqual(memory.past_block({}), "")

    def test_every_desk_gets_its_day(self):
        seen = {d for i in range(23) for d in memory.desks_for(date(2027, 1, 1) + timedelta(days=i))}
        self.assertEqual(seen, set(memory.DESKS))

    def test_a_real_name_is_swapped_in_the_text_only(self):
        out = memory.protect_real_names(PAGE, [], Llm('{"fixes": [{"find": "Acme & Sons", "put": "Bell & Co"}]}'))
        self.assertIn("<h2>Bell &amp; Co enters", out)
        self.assertIn('src="https://x/Acme.png"', out)
        self.assertIn("Acmeville is fine", out)
        self.assertNotIn("Acme &amp; Sons", out)

    def test_a_failed_check_prints_the_page_as_written(self):
        for reply in (RuntimeError("down"), "no json", '{"fixes": [{"find": "x"}, "bad"]}'):
            self.assertEqual(memory.protect_real_names(PAGE, [], Llm(reply)), PAGE)


if __name__ == "__main__":
    unittest.main()
