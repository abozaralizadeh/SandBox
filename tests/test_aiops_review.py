"""The second look at the solver's claims, and the rule that ends a line of attack."""
import importlib.util
import os
import sys
import types
import unittest

_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "AIOpenProblemSolver")


def load(name):  # by path: importing the package would connect to storage
    spec = importlib.util.spec_from_file_location(f"aiops_{name}", os.path.join(_DIR, f"{name}.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_stub = types.ModuleType("AIOpenProblemSolver.azurestorage")
_stub.load_memory_record = _stub.save_memory_record = lambda *a, **k: {}
_saved = {n: sys.modules.get(n) for n in ("AIOpenProblemSolver", "AIOpenProblemSolver.azurestorage")}
_pkg = types.ModuleType("AIOpenProblemSolver")
_pkg.azurestorage = _stub
sys.modules.update({"AIOpenProblemSolver": _pkg, "AIOpenProblemSolver.azurestorage": _stub})
review, memory = load("review"), load("memory")
for _n, _m in _saved.items():
    sys.modules.pop(_n) if _m is None else sys.modules.__setitem__(_n, _m)


class Review(unittest.TestCase):
    def test_only_a_claim_that_holds_stays_proved(self):
        claims = ["Proven: a", "Proven (short): b", "Proved: c", "Proven: d"]
        day = {"established": claims + ["Verified: e"], "dead_ends": ["x"], "next_steps": ["go on"],
               "html_content": "<p>hi</p>", "direct_gain": "settles a"}
        out = review.apply_review(day, claims, [{"verdict": v, "reason": f"r{i}."} for i, v in
                                                enumerate(("holds", "known", "gap", "wrong"))])
        self.assertEqual(out["established"], ["Proven: a", "Known fact: b", "Idea, not proved yet: c (missing: r2)", "Verified: e"])
        self.assertEqual(out["dead_ends"], ["x", "Claim withdrawn: d (r3)"])
        self.assertIn("Close the gap", out["next_steps"][0])
        self.assertEqual(out["direct_gain"], "settles a")
        self.assertIn("Second look", out["html_content"])
        self.assertEqual(day["dead_ends"], ["x"])

    def test_no_second_look_means_not_proved(self):
        out = review.apply_review({"established": ["Proven: a"], "direct_gain": "g"}, ["Proven: a"], None)
        self.assertEqual((out["established"], out["direct_gain"]), (["Claimed, not checked: a"], ""))

    def test_claims_are_escaped(self):
        out = review.apply_review({"established": ["Proven: x<y"]}, ["Proven: x<y"], [{"verdict": "holds", "reason": "<b>"}])
        self.assertIn("x&lt;y", out["html_content"])


class Wording(unittest.TestCase):
    """The short lines and the note must say what the second look said (2027-01-01: four of ten did not)."""

    def settle(self, verdicts, *replies, **day):
        import asyncio
        import json

        class Model:
            asked = []

            async def ainvoke(self, prompt):
                self.asked.append(prompt)
                return types.SimpleNamespace(content=json.dumps(replies[min(len(self.asked), len(replies)) - 1]))

        day = {"summary": "I proved a.", "plain_result": "A is proved.", "progress_comment": "Proved a.",
               "relation_to_problem": "Nothing direct yet.", "direct_gain": "a", "html_content": "", **day}
        model = Model()
        out = asyncio.run(review.settle_wording("P", day, [f"Proven: c{i}" for i in range(len(verdicts))],
                                                [{"verdict": v, "reason": "r"} for v in verdicts], model))
        return out, len(model.asked), day

    def test_nothing_changes_when_every_claim_holds(self):
        out, asked, day = self.settle(["holds", "holds"], {})
        self.assertEqual((asked, out["plain_result"], out["direct_gain"]), (0, day["plain_result"], "a"))

    def test_a_line_that_still_claims_a_proof_is_written_by_code(self):
        reply = {"summary": "It was wrong.", "plain_result": "We proved it rigorously.", "progress_comment": "Not proved yet.",
                 "relation_to_problem": "Nothing direct yet.", "direct_gain": "a"}
        out, asked, _ = self.settle(["wrong", "gap"], reply)
        self.assertEqual(asked, 2)
        self.assertEqual(out["plain_result"], "Today's main claim turned out to be wrong when it was checked.")
        self.assertEqual((out["progress_comment"], out["direct_gain"]), ("Not proved yet.", ""))

    def test_no_answer_still_takes_the_claim_back(self):
        out, _, _ = self.settle(["gap"], {})
        self.assertEqual(out["plain_result"], "Today's main claim is not proved yet.")
        self.assertIn("no new proof here held up", out["summary"])

    def test_labels_in_the_note(self):
        out, _, _ = self.settle(["known"], {}, html_content="<li><strong>Proven:</strong> x</li>")
        self.assertEqual(out["html_content"], "<li><strong>Claimed:</strong> x</li>")

    def test_edits_change_words_and_never_maths(self):
        edit = lambda a, b: review.edit_note("<p>This proves x = 2 for k.</p>", [{"find": a, "put": b}])  # noqa: E731
        self.assertEqual(edit("This proves x = 2 for k.", "This was meant to show x = 2 for k."),
                         "<p>This was meant to show x = 2 for k.</p>")
        for bad in ("This proves x = 3 for k.", "This proves x = 2 for <b>k.</b>", "This proves it for k."):
            self.assertIn("x = 2 for k.</p>", edit("This proves x = 2 for k.", bad))

    def test_unchecked_claims_say_so(self):
        out = review.apply_review({"established": ["Proven: a"], "plain_result": "We proved a."}, ["Proven: a"], None)
        self.assertEqual(out["plain_result"], "We proved a (not checked yet).")


class Replies(unittest.TestCase):
    def test_maths_and_line_breaks_survive(self):
        raw = 'Here: {"a": "\\(x\\) and \\frac{1}{2}, \\theta, \\\\(ok\\\\)", "b": "one\ntwo\\nthree \\"q\\" \\u00e9"} trailing }'
        got = review.parse_reply(raw)
        self.assertEqual(got["a"], "\\(x\\) and \\frac{1}{2}, \\theta, \\(ok\\)")
        self.assertEqual(got["b"], 'one\ntwo\nthree "q" \u00e9')

    def test_plain_words_after_a_line_break_are_left_alone(self):
        self.assertEqual(review.parse_reply('{"a": "x\\nnew \\ttab \\nnote"}')["a"], "x\nnew \ttab \nnote")

    def test_rubbish_still_fails(self):
        with self.assertRaises(ValueError):
            review.parse_reply('{"a": ')


class Stops(unittest.TestCase):
    def day(self, m, label, **k):
        return memory._merge(m, {"focus": label, **k}, "2027-01-01")

    def test_words_alone_cannot_stop_every_day(self):
        m, stops = memory._empty(), []
        for i in range(21):
            if memory.stop_is_due(m, ("abandoned",)):
                m["since_stop"] = 0
                stops.append(i)
            m = self.day(m, f"line {len(stops)}")
        self.assertEqual(stops, [7, 14])

    def test_overdue_line_keeps_asking(self):
        m = memory._empty()
        for _ in range(7):
            m = self.day(m, "A")
        self.assertTrue(memory.stop_is_due(m))
        m["since_stop"] = 0
        self.assertTrue(memory.stop_is_due(self.day(m, "A")))
        self.assertFalse(memory.stop_is_due(self.day(m, "B")))

    def test_plan_and_reason_are_carried(self):
        m = self.day(memory._empty(), "A", line_goal="prove L", next_step="do k=3")
        text = memory.render_attack_lines(m)
        self.assertIn("GOAL of this line: prove L", text)
        self.assertIn("TODAY'S STEP, set yesterday: do k=3", text)
        self.assertIn("L is false", memory.render_attack_lines(self.day(m, "B", left_because="L is false")))



class Sandbox(unittest.TestCase):
    def test_has_its_libraries_and_none_of_our_keys(self):
        import sys
        from unittest import mock
        path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "AIOpenProblemSolver", "tools", "mathtools.py")
        spec = importlib.util.spec_from_file_location("mathtools", path)
        tools = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(tools)
        with mock.patch.dict(os.environ, {"AZURE_OPENAI_API_KEY": "not-for-you"}):
            out = tools.python_math_sandbox.invoke(
                {"code": "import os, sys; print(factor(x**2 - 1), os.getenv('AZURE_OPENAI_API_KEY'), sys.executable)"})
        self.assertIn("(x - 1)*(x + 1) None", out)
        self.assertIn(os.path.basename(os.path.realpath(sys.executable))[:6], out)


if __name__ == "__main__":
    unittest.main()
