"""Give the character sheets of earlier stories their names (see ComicBook/sheet_names.py).

Only writes two small fields on each story's row, `sheet_cast` and `sheet_cast_for`. No picture,
page or glossary is changed. The page shows the names once the index is published again:

    DEBUG=false python scripts/name_comic_sheets.py            # look only
    DEBUG=false python scripts/name_comic_sheets.py --apply    # store
    gh workflow run generate.yml -f project=comicbook -f publish_only=true -f force=true
"""
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dotenv import load_dotenv

load_dotenv()

from ComicBook.azurestorage import _ARC_PARTITION, _PERSIST, arcs_table, update_arc_metadata
from ComicBook.sheet_names import name_sheet


def main() -> None:
    apply = "--apply" in sys.argv
    if apply and not _PERSIST:
        sys.exit("DEBUG or DEBUG_SAVE settings stop writes, nothing would be stored.")
    arcs = sorted(arcs_table.query_entities(f"PartitionKey eq '{_ARC_PARTITION}'"), key=lambda a: a.get("start_date", ""))
    todo = [a for a in arcs if a.get("character_sheet_url")
            and a.get("sheet_cast_for") != a["character_sheet_url"].rsplit("/", 1)[-1]]
    print(f"{len(arcs)} stories in '{_ARC_PARTITION}', {len(todo)} sheets without names")

    def one(arc):
        try:
            return arc, name_sheet(dict(arc), {}, keep=False)
        except Exception as exc:
            return arc, exc

    with ThreadPoolExecutor(4) as pool:
        for arc, cast in pool.map(one, todo):
            if isinstance(cast, Exception):
                print(arc["RowKey"], "FAILED", str(cast)[:160])
                continue
            print(arc["RowKey"], arc.get("title", ""), "|", "; ".join(f"{c['en']} / {c['it']} / {c['fa']}" for c in cast) or "nobody recognised")
            if apply:
                update_arc_metadata(arc["RowKey"], sheet_cast=json.dumps(cast, ensure_ascii=False),
                                    sheet_cast_for=arc["character_sheet_url"].rsplit("/", 1)[-1])


if __name__ == "__main__":
    main()
