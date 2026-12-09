"""Find and fix ComicBook panel images that point at blobs that do not exist.

Lists the comic container's real image names once, reads every stored episode (all three
languages) and every arc's key panels, and reports each image link with no blob behind it. A
broken link is repaired to the real image of the same day whose name is closest (a retyped
name keeps its head and loses its tail; see ComicBook/panel_images.py).

    DEBUG=false .venv/bin/python scripts/repair_comic_images.py            # report only
    DEBUG=false .venv/bin/python scripts/repair_comic_images.py --apply    # write the repairs
    ... --dates 20261007,20261019                                          # just those days

Then republish the fixed days so the site shows them:

    .venv/bin/python sitepub.py comicbook --dates 20261007,20261019

Production only: it refuses to run with DEBUG=true, which would read the debug partitions.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from dotenv import load_dotenv  # noqa: E402

load_dotenv(os.path.join(ROOT, ".env"))

from ComicBook.panel_images import blob_name, page_image_urls, plan_repairs, repair_html, url_exists  # noqa: E402

LANG_SUFFIX = {"en": "", "it": "_it", "fa": "_fa"}
SKIP_PARTITIONS = ("debugarc", "generation_lock", "generation_failure")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--apply", action="store_true", help="write the repairs (default: report only)")
    parser.add_argument("--dates", help="only these days, e.g. 20261007,20261019")
    args = parser.parse_args(argv)
    only = {d.strip() for d in args.dates.split(",")} if args.dates else None

    import ComicBook.azurestorage as cs
    from azure.data.tables import UpdateMode

    if cs.DEBUG:
        print("DEBUG is on, which reads the debug partitions. Run with DEBUG=false.")
        return 2

    base = cs.get_blob_container_url() + "/"
    names = {b.name for b in cs.container_client.list_blobs() if b.name.endswith(".png")}
    print(f"{len(names)} panel images in {base}")

    def exists(url: str) -> bool:
        return blob_name(url) in names if url.startswith(base) else url_exists(url)

    def same_day(url: str) -> list[str]:
        day = blob_name(url)[:9]
        return [base + n for n in names if n.startswith(day)] if day[:8].isdigit() else []

    pages = broken = repaired = 0
    unrepairable: list[str] = []

    for row in cs.episodes_table.list_entities():
        pk, day = str(row.get("PartitionKey", "")), str(row.get("RowKey", ""))
        if pk.startswith(SKIP_PARTITIONS) or (only and day not in only):
            continue
        for lang, suffix in LANG_SUFFIX.items():
            blob_key, content_key = f"html_blob_name{suffix}", f"html_content{suffix}"
            html = row.get(content_key) or ""
            if row.get(blob_key):
                html = cs.download_html_from_blob(row[blob_key])
            if not html:
                continue
            pages += 1
            urls = page_image_urls(html)
            missing = [u for u in urls if not exists(u)]
            if not missing:
                continue
            broken += len(missing)
            pool = [c for u in missing for c in same_day(u)]
            plan = plan_repairs(missing, pool, in_use=[u for u in urls if u not in missing])
            for bad in missing:
                good = plan.get(bad)
                print(f"{day} {lang}: {bad}\n    -> {good or 'NO MATCH, left as is'}")
                if not good:
                    unrepairable.append(f"{day} {lang}: {bad}")
            if not plan:
                continue
            repaired += len(plan)
            if args.apply:
                fixed = repair_html(html, plan)
                if row.get(blob_key):
                    cs.container_client.get_blob_client(row[blob_key]).upload_blob(
                        fixed.encode("utf-8"), overwrite=True)
                else:
                    cs.episodes_table.upsert_entity(
                        {"PartitionKey": pk, "RowKey": day, content_key: fixed}, mode=UpdateMode.MERGE)
                print(f"    written ({'blob ' + row[blob_key] if row.get(blob_key) else 'table row'})")

    # Key panels are reference images for later episodes, so a dead one costs consistency.
    for arc in cs.arcs_table.query_entities(f"PartitionKey eq '{cs._ARC_PARTITION}'"):
        panels = cs.get_key_panels(arc)
        plan = plan_repairs([p["url"] for p in panels if p.get("url") and not exists(p["url"])],
                            [c for p in panels for c in same_day(p.get("url", ""))])
        dead = [p["url"] for p in panels if p.get("url") and not exists(p["url"])]
        for bad in dead:
            print(f"arc {arc['RowKey']} key panel: {bad}\n    -> {plan.get(bad) or 'NO MATCH'}")
        broken += len(dead)
        repaired += len(plan)
        unrepairable += [f"arc {arc['RowKey']} key panel: {u}" for u in dead if u not in plan]
        if plan and args.apply:
            for p in panels:
                p["url"] = plan.get(p.get("url"), p.get("url"))
            cs.arcs_table.upsert_entity({"PartitionKey": cs._ARC_PARTITION, "RowKey": arc["RowKey"],
                                         "key_panels": json.dumps(panels, ensure_ascii=False)},
                                        mode=UpdateMode.MERGE)
            print("    written")

    print(f"\n{pages} pages checked, {broken} broken image link(s), {repaired} with a repair"
          f"{'' if args.apply else ' (report only, run with --apply to write them)'}")
    for line in unrepairable:
        print(f"UNREPAIRED {line}")
    return 1 if unrepairable else 0


if __name__ == "__main__":
    sys.exit(main())
