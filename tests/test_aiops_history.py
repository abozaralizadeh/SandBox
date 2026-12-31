"""The Open Problem Solver's graph files: copied from stored entries, never guessed."""
import importlib.util
import os
import unittest

# Loaded by path: importing the package would connect to storage.
_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "AIOpenProblemSolver", "history.py")
_spec = importlib.util.spec_from_file_location("aiops_history", _PATH)
h = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(h)


def entry(day, score, **meta):
    return {"rowKey": day.replace("-", "") + "_000100", "progress_percent": score,
            "progress_comment": f"note {day}", "metadata": meta}


def build(*entries, old=(None, None)):
    return h.merge(*old, [h.day_row(e) for e in entries], {e["rowKey"] for e in entries}
                   | {r["k"] for r in (old[0] or {}).get("days", [])})


class History(unittest.TestCase):
    def test_wording(self):
        self.assertEqual(h.clean('<p>Following the STOP directive, I abandoned the line'), '<p>I abandoned the line')
        self.assertEqual(h.clean('New focus (label in JSON below): X'), 'New focus: X')
        self.assertEqual(h.clean('see <code>dead_ends</code>'), 'see the dead ends')
        self.assertEqual(h.clean('a record. \ue200cite\ue202turn0search3\ue202turn0search4\ue201 Next'), 'a record. Next')
        self.assertEqual(h.clean('A plain sentence about primes.'), 'A plain sentence about primes.')

    def test_slugs(self):
        self.assertEqual(h.url_slug("Collatz Conjecture (3n + 1 Problem)"), "collatz-conjecture")
        self.assertEqual(h.url_slug("Goldbach’s Conjecture"), "goldbachs-conjecture")
        self.assertEqual(h.url_slug("Yang–Mills Existence and Mass Gap"), "yang-mills-existence-and-mass-gap")

    def test_lines_and_results(self):
        scores, results = build(
            entry("2026-12-01", .1, focus="A", established=["Proven: x", "Verified y", "Conjectured z"], dead_ends=["d"]),
            entry("2026-12-02", .1, focus="a", relation_to_problem="Nothing direct yet"),
            entry("2026-12-03", .1, focus="B", relation_to_problem="Would imply the conjecture"),
            entry("2026-12-04", .1, focus="A"))
        self.assertEqual([(l["label"], l["days"], l.get("again")) for l in scores["lines"]],
                         [("A", 2, None), ("B", 1, None), ("A", 1, True)])
        self.assertEqual(scores["days"][0]["n"], [1, 1, 1])
        self.assertNotIn("n", scores["days"][1])      # not recorded that day, so not a zero
        self.assertEqual([d.get("r") for d in scores["days"]], [None, 0, 1, None])
        self.assertEqual(results["days"][0]["other"], ["Conjectured z"])

    def test_topping_up_keeps_old_days_and_replaces_a_rerun(self):
        old = build(entry("2026-12-01", .1), entry("2026-12-02", .2))
        scores, _ = build(entry("2026-12-02", .3), entry("2026-12-03", .4), old=old)
        self.assertEqual([(r["d"], r["p"]) for r in scores["days"]],
                         [("2026-12-01", .1), ("2026-12-02", .3), ("2026-12-03", .4)])

    def test_changes_never_cross_a_scale(self):
        scores, _ = build(entry("2026-11-03", .5), entry("2026-11-04", .1), entry("2026-11-05", .11), entry("2026-11-07", .12))
        out = h.overview([{"name": "Hodge Conjecture", "description": "", "id": "x", "scores": scores}])
        p = out["problems"][0]
        self.assertEqual(p["change"], {"1": .01, "7": None, "30": None})   # 6 Nov is missing: 5 Nov is used
        self.assertEqual(p["series"], [.5, .1, .11, None, .12])
        self.assertEqual(out["start"], "2026-11-03")

    def test_score_only_rises_on_a_direct_gain(self):
        gain = "Proved the conjecture for all even n below the new bound."
        self.assertEqual(h.hold_score(.05, .06, "", "Would help"), .05)
        self.assertEqual(h.hold_score(.05, .06, "None.", "Would help"), .05)
        self.assertEqual(h.hold_score(.05, .06, gain, "Nothing direct yet"), .05)   # it contradicts itself
        self.assertEqual(h.hold_score(.05, .06, gain, "Settles one case"), .06)
        self.assertEqual(h.hold_score(.05, .04, "", ""), .04)                       # a retraction
        self.assertEqual(h.hold_score(None, .01, "", ""), .01)
        self.assertIsNone(h.hold_score(.05, None, "", ""))

    def test_a_new_model_on_the_same_total_keeps_its_changes(self):
        scores, _ = build(entry("2026-12-30", .05), entry("2026-12-31", .06))
        out = h.overview([{"name": "Riemann Hypothesis", "description": "", "id": "x", "scores": scores}])
        self.assertEqual((out["current"], out["problems"][0]["change"]["1"]), ("2026-11-04", .01))
        self.assertTrue(next(s for s in out["scales"] if s["from"] == "2026-12-31")["same"])


if __name__ == "__main__":
    unittest.main()
