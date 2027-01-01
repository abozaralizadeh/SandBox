"""Bring the two overview lines of stored days in line with their own "Second look".

The lines of 2027-01-01 were written before the claims were checked, and four of ten still told readers
what the note itself calls wrong or unproved. Only `plain_result` and `progress_comment` change. The note,
its summary and its results stay as published, and the first wording is kept in `first_lines`.

    AIOPS_REVIEW_MODEL=gpt-6-luna python scripts/settle_aiops_lines.py 20270101 [--apply]
    python sitepub.py aiops
"""
import asyncio
import html
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dotenv import load_dotenv

load_dotenv()
from AIOpenProblemSolver import review  # noqa: E402
from AIOpenProblemSolver.azurestorage import (  # noqa: E402
    _fetch_iterations, _serialize_metadata, iteration_rowkeys, list_problems, table_client)

VERDICT = {text: key for key, text in review._SAYS.items()}
FIELDS = ("plain_result", "progress_comment")
ROW = re.compile(r"<li><strong>(.*?)\.</strong> (.*?) <em>(.*?)</em></li>", re.S)


async def settle(day: str, apply: bool):
    for problem in [p["name"] for p in list_problems()]:
        for key in [k for k in iteration_rowkeys(problem) if day in k]:
            row = _fetch_iterations(problem, [key])[0]
            meta, page = json.loads(row["metadata"]), row["html_content"]
            at = page.rfind("<section><h2>Second look")
            rows = [(VERDICT[a], html.unescape(b), html.unescape(c)) for a, b, c in ROW.findall(page[at:])] if at > 0 else []
            if all(v == "holds" for v, _, _ in rows):
                print("left alone:", problem)
                continue
            out = await review.settle_wording(
                problem, {**meta, "summary": row["summary"], "html_content": page[:at]}, [f"Proven: {t}" for _, t, _ in rows],
                [{"verdict": v, "reason": r} for v, _, r in rows])
            print(f"\n{problem} {[v for v, _, _ in rows]}")
            for f in FIELDS:
                print(f"  {f}\n    was {meta.get(f)}\n    now {out[f]}")
            if apply:
                meta.setdefault("first_lines", {f: meta.get(f) for f in FIELDS})
                meta.update({f: out[f] for f in FIELDS})
                change = {"PartitionKey": row["PartitionKey"], "RowKey": row["RowKey"], "metadata": _serialize_metadata(meta)}
                if "progress_comment" in row:
                    change["progress_comment"] = out["progress_comment"]
                table_client.update_entity(change)      # merge: every other column stays


if __name__ == "__main__":
    asyncio.run(settle(sys.argv[1], "--apply" in sys.argv))
