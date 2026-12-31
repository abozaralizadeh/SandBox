"""The small files behind the Open Problem Solver's overview and graphs.

A full entry is about 20 KB and there are over 4,000 of them, so the graphs never touch one.
`sitepub.publish_aiops` keeps three small files up to date instead, adding only the days that
are not in them yet:

    aiops/overview.json         every problem: the whole score series, changes, current line
    aiops/{sha1}/scores.json    one short row per day (score, comment, line, counts) + lines
    aiops/{sha1}/results.json   what each day recorded as proved, checked or failed

Everything here is copied from stored entries. A day that did not record something (lines of
attack exist since 2026-11-04, results and dead ends since 2026-08-12) stays empty: nothing is
guessed, and old scores are never rescaled or smoothed.
"""
from __future__ import annotations

import json
import os
import re
import unicodedata
from datetime import date, timedelta
from typing import Any, Dict, Iterable, List, Optional

# When a score stopped being comparable with the day before. The dates are the first ENTRIES
# made the new way: commit 57cc659 asked for conservative scores, 0061c61 made the score a
# running total that starts from the previous one. On 2026-09-24 the rules did not change, but
# the model did, and all ten scores fell overnight (0.3..0.7 to 0.01..0.1).
SCALES = [
    {"from": "2026-05-06", "label": "Stricter scoring",
     "note": "From this day the AI was asked to score much more carefully. Before it, numbers "
             "like 20% or 60% were common and meant very little."},
    {"from": "2026-09-24", "label": "New AI model",
     "note": "A different AI model took over and judged the same work lower."},
    {"from": "2026-11-04", "label": "Running total",
     "note": "Since this day the score builds on the day before. Earlier it was a fresh guess "
             "every day, which is why it jumped around."},
    # `same`: still the same running total, so changes across this day count as usual.
    {"from": "2026-12-31", "label": "New AI model", "same": True,
     "note": "A different AI model took over and raised seven of the ten scores on its first day, "
             "though most of its own notes say nothing direct came of it. Since the day after, the "
             "score only goes up when the note names something it settled about the problem itself."},
]
CURRENT_SCALE = "2026-11-04"

SHORT_NAMES = {
    "birch-swinnerton-dyer-conjecture": "Birch and Swinnerton-Dyer",
    "existence-and-smoothness-of-navier-stokes-equations": "Navier-Stokes",
    "yang-mills-existence-and-mass-gap": "Yang-Mills mass gap",
    "foundations-of-mathematics": "Foundations of maths",
    "p-vs-np-problem": "P vs NP",
    "collatz-conjecture": "Collatz (3n + 1)",
    "twin-prime-conjecture": "Twin primes",
    "goldbachs-conjecture": "Goldbach",
    "hodge-conjecture": "Hodge",
}

_RULES = None


def clean(text: Any) -> str:
    """Public wording: the same rules the Worker applies to old entries."""
    global _RULES
    if _RULES is None:
        path = os.path.join(os.path.dirname(__file__), "public_wording.json")
        with open(path, encoding="utf-8") as fh:
            _RULES = [(re.compile(r["find"], re.I), r["with"], r.get("cap")) for r in json.load(fh)["rules"]]
    out = text if isinstance(text, str) else ("" if text is None else str(text))
    for pattern, repl, cap in _RULES:
        if cap:
            out = re.sub(pattern.pattern + r"(\w?)", lambda m: repl + m.group(m.lastindex or 0).upper(), out, flags=re.I)
        else:
            out = pattern.sub(lambda m: repl, out)
    return out


def clean_deep(value: Any) -> Any:
    if isinstance(value, str):
        return clean(value)
    if isinstance(value, list):
        return [clean_deep(v) for v in value]
    if isinstance(value, dict):
        return {k: clean_deep(v) for k, v in value.items()}
    return value


def url_slug(name: str) -> str:
    """`Goldbach's Conjecture` -> `goldbachs-conjecture`, for the shareable links."""
    name = re.sub(r"\([^)]*\)", " ", name)
    name = re.sub(r"['’`]", "", name).replace("–", "-").replace("—", "-")
    name = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z0-9]+", "-", name).strip("-")


def short_name(name: str) -> str:
    return SHORT_NAMES.get(url_slug(name)) or re.sub(r"\s*\([^)]*\)", "", name).strip()


def _iso(rowkey: str) -> str:
    return f"{rowkey[:4]}-{rowkey[4:6]}-{rowkey[6:8]}"


def _lines(raw: Any) -> List[str]:
    if isinstance(raw, str):
        raw = [raw]
    out = []
    for item in raw if isinstance(raw, list) else []:
        text = item if isinstance(item, str) else json.dumps(item, ensure_ascii=False)
        text = " ".join(clean(text).split())
        if text:
            out.append(text)
    return out


_PROVED = re.compile(r"^\W*(proven|proved)\b", re.I)
_CHECKED = re.compile(r"^\W*(verified|numerically|computationally|exhaustively)\b", re.I)
# Its own one-line verdict on what the day gave toward the real problem ("Nothing direct yet").
_NOTHING_DIRECT = re.compile(
    r"^\W*(nothing|no|not|none)\b|\b(nothing|no|not) (new )?direct\b|\bgroundwork\b|^this is only\b", re.I)


def hold_score(previous: Optional[float], new: Optional[float], direct_gain: Any, relation: str) -> Optional[float]:
    """The score only rises on a named direct gain. The prompt says so too, but a new model once
    raised seven of ten on a day with none, so code has the last word. Going down is allowed."""
    if previous is None or new is None or new <= previous:
        return new
    gain = direct_gain.strip() if isinstance(direct_gain, str) else ""
    named = gain and not re.match(r"^\W*(none|no|nothing|not|n/?a|empty)\b", gain, re.I)
    return new if named and not _NOTHING_DIRECT.search(relation or "") else previous


def day_row(entry: Dict[str, Any]) -> Dict[str, Any]:
    """One formatted iteration -> its short row, plus the results it recorded under `_results`."""
    meta = entry.get("metadata") or {}
    key = entry["rowKey"]
    established, dead = _lines(meta.get("established")), _lines(meta.get("dead_ends"))
    proved = [t for t in established if _PROVED.match(t)]
    checked = [t for t in established if _CHECKED.match(t)]
    other = [t for t in established if t not in proved and t not in checked]
    row: Dict[str, Any] = {"d": _iso(key), "k": key, "p": entry.get("progress_percent"),
                           "c": " ".join(clean(entry.get("progress_comment")).split())}
    focus = " ".join(clean(meta.get("focus")).split())
    relation = " ".join(clean(meta.get("relation_to_problem")).split())
    if focus:
        row["f"] = focus
    if relation:
        row["r"] = 0 if _NOTHING_DIRECT.search(relation) else 1
    if "established" in meta or "dead_ends" in meta:
        row["n"] = [len(proved), len(checked), len(dead)]
    plain = " ".join(clean(meta.get("plain_result")).split())
    if plain:
        row["s"] = plain
    results = {"d": row["d"]}
    for name, items in (("proved", proved), ("checked", checked), ("other", other), ("dead", dead)):
        if items:
            results[name] = items
    row["_results"] = results if len(results) > 1 else None
    row["_relation"] = relation
    return row


def _same(a: str, b: str) -> bool:
    norm = lambda t: re.sub(r"\W+", " ", t.lower()).strip()  # noqa: E731
    return norm(a) == norm(b)


def attack_lines(days: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Consecutive days with the same recorded line of attack, oldest first."""
    lines: List[Dict[str, Any]] = []
    for row in days:
        label = row.get("f")
        if not label:
            continue
        last = lines[-1] if lines else None
        if last and _same(last["label"], label):
            last.update(to=row["d"], days=last["days"] + 1)
        else:
            lines.append({"label": label, "from": row["d"], "to": row["d"], "days": 1,
                          "again": any(_same(l["label"], label) for l in lines)})
    for line in lines:
        if not line["again"]:
            del line["again"]
    return lines


def merge(old_scores: Optional[dict], old_results: Optional[dict], rows: Iterable[Dict[str, Any]],
          keep: set) -> tuple:
    """Fold new day rows into the stored files. `keep` is every RowKey that still exists."""
    days = {r["d"]: r for r in (old_scores or {}).get("days", []) if r["k"] in keep}
    results = {r["d"]: r for r in (old_results or {}).get("days", []) if r["d"] in days}
    for row in rows:
        row = dict(row)
        found = row.pop("_results")
        relation = row.pop("_relation")
        days[row["d"]] = row
        results.pop(row["d"], None)
        if found or relation:
            results[row["d"]] = {**(found or {"d": row["d"]}), **({"why": relation} if relation else {})}
    ordered = [days[d] for d in sorted(days)]
    return ({"days": ordered, "lines": attack_lines(ordered)},
            {"days": [results[d] for d in sorted(results)]})


def _change(by_day: Dict[str, float], latest: str, back: int) -> Optional[float]:
    """Score now minus the score `back` days before the latest entry, only inside the current
    scale. A missing day falls back to the closest earlier one, up to three days."""
    end = date.fromisoformat(latest)
    for slack in range(4):
        d = (end - timedelta(days=back + slack)).isoformat()
        if d < CURRENT_SCALE:
            return None
        if by_day.get(d) is not None:
            return round(by_day[latest] - by_day[d], 6)
    return None


def overview_entry(name: str, description: str, sha: str, scores: dict, start: str) -> Dict[str, Any]:
    days = scores["days"]
    by_day = {r["d"]: r["p"] for r in days}
    first, last = date.fromisoformat(start), days[-1]
    span = (date.fromisoformat(last["d"]) - first).days + 1
    series = [by_day.get((first + timedelta(days=i)).isoformat()) for i in range(span)]
    counted = [r["n"] for r in days if r.get("n")]
    rated = [r["r"] for r in days if "r" in r]
    out: Dict[str, Any] = {
        "name": name, "short": short_name(name), "slug": url_slug(name), "id": sha,
        "description": description or "", "updated": last["d"], "entries": len(days),
        "score": last["p"], "comment": last["c"], "last": last.get("s") or last["c"],
        "change": {str(n): _change(by_day, last["d"], n) if last["p"] is not None else None
                   for n in (1, 7, 30)},
        "series": series,
        "counts": {"proved": sum(n[0] for n in counted), "checked": sum(n[1] for n in counted),
                   "dead": sum(n[2] for n in counted),
                   "since": next((r["d"] for r in days if r.get("n")), None)},
        "direct": {"days": sum(rated), "of": len(rated),
                   "since": next((r["d"] for r in days if "r" in r), None)},
        "approaches": len(scores["lines"]),
    }
    if scores["lines"]:
        out["line"] = scores["lines"][-1]
    return out


def overview(problems: List[Dict[str, Any]]) -> Dict[str, Any]:
    """`problems`: [{name, description, id, scores}] -> the first page's whole data."""
    problems = [p for p in problems if p["scores"]["days"]]
    start = min((p["scores"]["days"][0]["d"] for p in problems), default=CURRENT_SCALE)
    return {"start": start, "scales": SCALES, "current": CURRENT_SCALE,
            "problems": [overview_entry(p["name"], p["description"], p["id"], p["scores"], start)
                         for p in problems]}
