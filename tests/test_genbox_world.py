"""GenBox: what keeps bulletins apart and tied to its own past."""
import importlib.util
import json
import os
import unittest
from datetime import date, timedelta

_spec = importlib.util.spec_from_file_location(
    "genbox_world", os.path.join(os.path.dirname(os.path.dirname(__file__)), "GenBox", "world.py"))
world = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(world)


class World(unittest.TestCase):
    slots = [date(2027, 1, 7) + timedelta(days=7 * i) for i in range(119)]

    def test_no_pair_repeats_for_two_years_and_neighbours_differ(self):
        turns = [world.turn(d, 7) for d in self.slots]
        self.assertEqual(len({(t["area"], t["kind"]) for t in turns}), 119)
        self.assertTrue(all(a["kind"] != b["kind"] and a["area"] != b["area"] for a, b in zip(turns, turns[1:])))

    def test_look_back_stays_inside_the_archive(self):
        for n in (1, 2, 5, 20):
            for d in self.slots:
                self.assertTrue(0 <= world.look_back([{}] * n, d, 7) < n)
        self.assertEqual(world.look_back([], self.slots[0], 7), -1)
        self.assertGreater(len({world.look_back([{}] * 20, d, 7) for d in self.slots[:8]}), 5)

    def test_facts_come_from_the_newest_bulletin_that_has_them(self):
        rows = [{"content": json.dumps({"world": ["old"]})}, {"content": json.dumps({"world": ["new"]})},
                {"content": '{"output": "cut off'}, {"content": "[]"}]
        self.assertEqual(world.facts(rows), ["new"])
        self.assertEqual(world.facts([]), [])


if __name__ == "__main__":
    unittest.main()
