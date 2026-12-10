"""Make every stored ComicBook page's "Episode N • date" line match the episode it belongs to.

Until 2026-12-10 the English line printed whatever date the Cartoonist passed in, so one page
said "2025-03-08" on 2026-12-10, and the format wandered ("December 9, 2026", "2026-12-08").
This rewrites the line on every stored page (all three languages) from the episode's real
number and date, in the one format the generator now uses (`Episode 2 &bull; 2026-12-10`).
The real number is the episode's position by date within its arc, the rule save_episode
uses; a stored `episode_number` that disagrees (what the navigation shows) is fixed too.

    DEBUG=false .venv/bin/python scripts/repair_comic_headings.py            # report only
    DEBUG=false .venv/bin/python scripts/repair_comic_headings.py --apply    # write them

Then republish the days it printed: `.venv/bin/python sitepub.py comicbook --dates ...`.
"""
from __future__ import annotations

import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from dotenv import load_dotenv  # noqa: E402

load_dotenv(os.path.join(ROOT, ".env"))

from ComicBook.helpers import fix_episode_meta  # noqa: E402

LANG_SUFFIX = {"en": "", "it": "_it", "fa": "_fa"}
SKIP_PARTITIONS = ("debugarc", "generation_lock", "generation_failure")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--apply", action="store_true", help="write the fixes (default: report only)")
    args = parser.parse_args(argv)

    import ComicBook.azurestorage as cs
    from azure.data.tables import UpdateMode

    if cs.DEBUG:
        print("DEBUG is on, which reads the debug partitions. Run with DEBUG=false.")
        return 2

    rows = [r for r in cs.episodes_table.list_entities()
            if not str(r.get("PartitionKey", "")).startswith(SKIP_PARTITIONS)
            and str(r.get("RowKey", "")).isdigit()]
    by_arc: dict[str, list[str]] = {}
    for r in rows:
        by_arc.setdefault(r["PartitionKey"], []).append(r["RowKey"])

    pages = changed = wrong_date = renumbered = 0
    days: set[str] = set()
    for row in rows:
        pk, day = str(row["PartitionKey"]), str(row["RowKey"])
        number = sorted(by_arc[pk]).index(day) + 1
        if int(row.get("episode_number", 0) or 0) != number:
            renumbered += 1
            days.add(day)
            print(f"{day}: stored episode_number {row.get('episode_number')} -> {number} "
                  f"(position by date in {pk})")
            if args.apply:
                cs.episodes_table.upsert_entity(
                    {"PartitionKey": pk, "RowKey": day, "episode_number": number}, mode=UpdateMode.MERGE)
        iso = f"{day[:4]}-{day[4:6]}-{day[6:8]}"
        for lang, suffix in LANG_SUFFIX.items():
            blob_key, content_key = f"html_blob_name{suffix}", f"html_content{suffix}"
            html = row.get(content_key) or ""
            if row.get(blob_key):
                html = cs.download_html_from_blob(row[blob_key])
            if not html:
                continue
            pages += 1
            fixed, old, new = fix_episode_meta(html, lang, number, day)
            if fixed == html:
                if not old:
                    print(f"{day} {lang}: no single heading line found, left alone")
                continue
            changed += 1
            days.add(day)
            # A matching date in another format is a format fix; anything else was wrong.
            from dateutil import parser as dp  # noqa: PLC0415
            try:
                same = dp.parse(old.split("&bull;")[-1].strip(), fuzzy=True).strftime("%Y-%m-%d") == iso
            except (ValueError, OverflowError):
                same = False
            if not same or str(number) not in old.split("&bull;")[0]:
                wrong_date += 1
                print(f"{day} {lang}: WRONG  {old!r} -> {new!r}")
            if args.apply:
                if row.get(blob_key):
                    cs.container_client.get_blob_client(row[blob_key]).upload_blob(
                        fixed.encode("utf-8"), overwrite=True)
                else:
                    cs.episodes_table.upsert_entity(
                        {"PartitionKey": pk, "RowKey": day, content_key: fixed}, mode=UpdateMode.MERGE)

    print(f"\n{pages} pages checked, {changed} heading line(s) rewritten to one format, "
          f"{wrong_date} of them had a wrong date or number, {renumbered} stored number(s) fixed"
          f"{'' if args.apply else ' (report only, run with --apply to write them)'}")
    if days:
        print("republish: .venv/bin/python sitepub.py comicbook --dates " + ",".join(sorted(days)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
