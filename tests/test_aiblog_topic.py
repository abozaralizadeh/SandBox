"""The blog must see its newest posts, and never write about the same paper twice."""
import ast
import asyncio
import importlib.util
import os
import types
import unittest
from datetime import date, timedelta
from unittest import mock

_ROOT = os.path.dirname(os.path.dirname(__file__))
_spec = importlib.util.spec_from_file_location("aiblog_topic", os.path.join(_ROOT, "AIBlog", "topic.py"))
topic = importlib.util.module_from_spec(_spec)      # by path: the package would connect to storage
_spec.loader.exec_module(topic)


def recent_posts_from(rows):
    tree = ast.parse(open(os.path.join(_ROOT, "AIBlog", "azurestorage.py"), encoding="utf-8").read())
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "recent_posts")
    space = {"table_client": types.SimpleNamespace(query_entities=lambda **k: iter(rows))}
    exec(compile(ast.Module([fn], []), "azurestorage", "exec"), space)
    return space["recent_posts"]


class Topic(unittest.TestCase):
    def test_newest_posts_come_first(self):
        rows = [{"RowKey": f"2026{m:02}01_00", "title": f"t{m}"} for m in (3, 1, 12, 7)] + [{"RowKey": "20261231_00"}]
        self.assertEqual([p["title"] for p in recent_posts_from(rows)(2)], ["t12", "t7"])

    def test_same_paper_in_any_form(self):
        self.assertTrue(topic.same_source("https://arxiv.org/abs/2612.00081v1", "http://arxiv.org/html/2612.00081"))
        self.assertFalse(topic.same_source("https://arxiv.org/abs/2612.00081", "https://arxiv.org/abs/2612.00082"))
        self.assertTrue(topic.same_source("https://www.nature.com/articles/x/", "https://nature.com/articles/x?a=1"))
        self.assertFalse(topic.same_source("", ""))

    def test_every_field_gets_its_turn_first(self):
        days = [date(2027, 1, 1) + timedelta(days=i) for i in range(45)]
        self.assertEqual({topic.fields_for(d)[0] for d in days}, set(topic.FIELDS))
        self.assertTrue(all(not set(topic.fields_for(d)) & set(topic.fields_for(d + timedelta(days=1))) for d in days[:2]))

    def test_missing_used_and_repeated_papers_are_skipped(self):
        papers = [{"field": "a", "title": t, "url": f"https://arxiv.org/abs/2612.0000{i}", "finding": ""}
                  for i, t in enumerate(("gone", "used", "again", "good"))]
        # The verdicts come out of order and one is missing: "dull" loses, "locked" can't be read.
        papers += [{"field": "a", "title": t, "url": f"https://arxiv.org/abs/2612.0001{i}", "finding": ""}
                   for i, t in enumerate(("locked", "dull", "no verdict"))]
        replies = iter([{"papers": papers}, {"candidates": [
            {"n": 3, "repeats": "", "interest": 10}, {"n": 1, "repeats": "old post", "interest": 10},
            {"n": 2, "repeats": "", "interest": 8}, {"n": 4, "repeats": "", "interest": 3}]}])

        class Model:
            async def ainvoke(self, prompt):
                import json
                return types.SimpleNamespace(content=[{"type": "text", "text": json.dumps(next(replies))}])
        with mock.patch.object(topic, "_model", lambda search: Model()), \
                mock.patch.object(topic, "real_title", lambda url, claimed: "" if claimed == "gone" else claimed), \
                mock.patch.dict("sys.modules", {"AIBlog.paper": types.SimpleNamespace(
                    read_paper=lambda url: None if url.endswith("00010") else "the whole paper")}):
            got = asyncio.run(topic.choose_paper([{"title": "old post", "source": "https://arxiv.org/pdf/2612.00001"}],
                                                 date(2027, 1, 1)))
        self.assertEqual((got["title"], got["text"]), ("good", "the whole paper"))

    def test_the_paper_is_always_linked(self):
        paper = {"title": "A & B", "url": "https://arxiv.org/abs/2612.00001"}
        linked = '<body><a href="https://arxiv.org/html/2612.00001v2">x</a></body>'
        self.assertEqual(topic.with_source(linked, paper), linked)
        self.assertIn("A &amp; B</a></p></body>", topic.with_source("<body>hi</body>", paper))
        self.assertEqual(topic.with_source("<p>x</p>", None), "<p>x</p>")


if __name__ == "__main__":
    unittest.main()
