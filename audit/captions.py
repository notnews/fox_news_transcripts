"""Collect supplemental captions for unmatched weekday Five slots, 2016-18."""

import csv
import gzip
import time
from datetime import UTC, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pyarrow as pa
import pyarrow.parquet as pq
import requests
from archive_news_cc.fetch import fetch_details_html, make_session, write_atomic
from archive_news_cc.parse import parse_captions

ROOT = Path("data/audit")
OUT = Path("data/pile")


def targets():
    """Discover only identifiers recorded by Stanford on the missing dates."""
    with (ROOT / "slots.csv").open() as file:
        missing = {r["date"] for r in csv.DictReader(file) if r["candidates"] == "0"}
    with gzip.open(ROOT / "videos.csv.gz", "rt") as file:
        for row in csv.DictReader(file):
            if row["channel"] != "FOXNEWS" or row["show"] != "The Five":
                continue
            name = row["name"]
            stamp = name.split("_", 1)[1][:15]
            dt = (
                datetime.strptime(stamp, "%Y%m%d_%H%M%S")
                .replace(tzinfo=UTC)
                .astimezone(ZoneInfo("America/New_York"))
            )
            if str(dt.date()) in missing and dt.strftime("%H%M%S") == "170000":
                yield dt.date(), name


def main():
    """Cache raw pages and retain failures for retry."""
    session = make_session(timeout=25, retries=1)
    rows = []
    for day, name in sorted(set(targets())):
        path = OUT / "archive" / (name + ".html.gz")
        try:
            if not path.exists():
                time.sleep(1)
                write_atomic(path, fetch_details_html(session, name), compress=True)
            with gzip.open(path) as file:
                text = parse_captions(file.read())
            error = None if text else "no snippets"
        except requests.RequestException as exc:
            error = str(exc)
            text = ""
        rows.append(
            {
                "date": day,
                "identifier": name,
                "text": text,
                "words": len(text.split()),
                "error": error,
            }
        )
    pq.write_table(
        pa.Table.from_pylist(rows), OUT / "captions.parquet", compression="zstd"
    )


if __name__ == "__main__":
    main()
