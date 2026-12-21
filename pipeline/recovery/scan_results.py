"""Keep new sitemap texts, date disagreements and duplication decisions separate."""

import sys
from collections import defaultdict

import pyarrow as pa
import pyarrow.parquet as pq

from pipeline.history.interviews import OUT
from pipeline.recovery import classify_recovery, extract_recovery
from pipeline.recovery.recovery_results import read_csv, resolve, write_csv
from pipeline.recovery.show_search import DIR
from pipeline.recovery.sitemap_scan import SCAN, paths

REFERENCE = [OUT / "analysis.parquet", DIR / "reviewed_supplement.parquet"]


def parse():
    """Check the complete response set and URL keys before expensive matching."""
    urls = paths()
    extract_recovery.main(SCAN, urls)
    t = pq.read_table(SCAN / "sources.parquet", columns=["url"])
    if urls != t["url"].to_pylist() or len(urls) != len(set(urls)):
        raise ValueError("Incomplete scan")
    for file in REFERENCE:
        if set(urls).intersection(
            pq.read_table(file, columns=["url"])["url"].to_pylist()
        ):
            raise ValueError("Previously retained URL")
    classify_recovery.main(SCAN)


def review():
    """Exclude date conflicts even when the text appears to be an interview."""
    originals = set()
    for file in REFERENCE:
        originals.update(
            pq.read_table(file, columns=["text_id"])["text_id"].to_pylist()
        )
    links = defaultdict(list)
    for r in read_csv(SCAN / "pairs.csv"):
        if r["kind"] in {"normalized_copy", "near_copy", "contained"}:
            links[r["url_a"]].append(r["url_b"])
            links[r["url_b"]].append(r["url_a"])
    table = pq.read_table(SCAN / "classified.parquet")
    rows = table.to_pylist()
    result = resolve(rows, links, originals)
    review = []
    selected = []
    for r in rows:
        url = r["url"]
        decision, parent = result.get(url, (r["state"], ""))
        if decision == "retain":
            if r["text_id"] in originals or len(r["text"].split()) != r["words"]:
                raise ValueError(url)
            originals.add(r["text_id"])
            selected.append(r)
        review.append(
            {
                "url": url,
                "decision": decision,
                "parent": parent,
                "show": r["notice_show"],
                "air_date": r["air_date"],
                "published": r["published"],
                "lag": r["publication_lag_days"],
                "words": r["words"],
                "overlaps": "|".join(sorted(links[url])),
                "notice": r["prefix"][:155],
                "opening": r["text"][:155],
            }
        )
    write_csv("decisions.csv", review, SCAN)
    pq.write_table(
        pa.Table.from_pylist(selected, schema=table.schema), SCAN / "supplement.parquet"
    )
    # Keep conflicting dates separate for later adjudication.
    pq.write_table(
        pa.Table.from_pylist(
            [r for r in rows if r["state"] == "date_review"], schema=table.schema
        ),
        SCAN / "date_review.parquet",
    )


if __name__ == "__main__":
    {"parse": parse, "review": review}[sys.argv[1]]()
