"""Reading a paper's web page (AIBlog/paper.py) and the browser's budget (AIBlog/graph.py)."""
import ast
import asyncio
import os
import unittest
from unittest import mock

from AIBlog import paper

PAGE = """<html><head><style>x{}</style></head><body><nav>Menu</nav><article>
<h1>A title</h1><div class="ltx_authors">Somebody, somewhere</div>
<h2>1 <span>Method</span></h2><p>We solve <math alttext="x^{2}=4"><mi>x</mi></math> twice.</p>
<table><tr><th>Model</th><th>Score</th></tr><tr><td>Ours</td><td>95.0</td></tr></table>
<section class="ltx_bibliography"><p>Old work, 1999</p></section></article></body></html>"""


class Paper(unittest.TestCase):
    def test_headings_formulas_and_tables_survive(self):
        text = paper.paper_text(PAGE)
        self.assertIn("## 1 Method", text)
        self.assertIn("x^{2}=4", text)
        self.assertIn("Ours | 95.0", text)
        for junk in ("Menu", "1999", "Somebody", "x{}"):
            self.assertNotIn(junk, text)

    def test_appendix_goes_first_then_the_middle(self):
        body = "word " * 4000
        self.assertEqual(paper.shorten_paper(body + "\n## Appendix A Proofs\n" + "long " * 900, 21_000), body)
        cut = paper.shorten_paper("start " + "x " * 30_000 + "limits", 10_000)
        self.assertTrue(cut.startswith("start") and cut.endswith("limits") and len(cut) < 10_100)

    def test_an_abstract_is_not_a_paper(self):
        reply = mock.Mock(status_code=200, headers={"content-type": "text/html"}, text=PAGE)
        with mock.patch.object(paper.requests, "get", return_value=reply):
            self.assertIsNone(paper.read_paper("https://arxiv.org/abs/2612.00001"))
        with mock.patch.object(paper.requests, "get", side_effect=OSError("down")):
            self.assertIsNone(paper.read_paper("https://arxiv.org/abs/2612.00001"))

    def test_the_browser_has_a_budget(self):
        # graph.py needs the Azure settings to import, so only this function is loaded.
        from langchain_core.messages import ToolMessage
        path = os.path.join(os.path.dirname(paper.__file__), "graph.py")
        with open(path, encoding="utf-8") as fh:
            tree = ast.parse(fh.read())
        keep = [n for n in tree.body if getattr(n, "name", "") == "_on_a_budget"]
        space = {"ToolMessage": ToolMessage, "BROWSE_CALLS": 6, "BROWSE_CHARS": 30_000}
        exec(compile(ast.Module(keep, []), path, "exec"), space)

        class Tool:
            name = "extract_text"

            async def ainvoke(self, call, config=None):
                return ToolMessage(content="x" * 50, name=self.name, tool_call_id=call["id"])
        one, two = space["_on_a_budget"]([Tool(), Tool()], calls=2, chars=10)
        ask = lambda t, i: asyncio.run(t.ainvoke({"type": "tool_call", "id": i, "name": "x", "args": {}}))  # noqa: E731
        self.assertTrue(ask(one, "a").content.startswith("x" * 10 + "\n[the rest"))
        ask(two, "b")
        last = ask(one, "c")                  # the budget is shared, and the answer keeps its id
        self.assertIn("enough pages", last.content)
        self.assertEqual(last.tool_call_id, "c")


if __name__ == "__main__":
    unittest.main()
