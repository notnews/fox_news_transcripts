"""Collect weekday Five captions for the regular and 2017 prime-time slots."""

import argparse
import csv
import gzip
import time
from concurrent.futures import ThreadPoolExecutor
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
    """Use broadcast identifiers independently of Fox website availability."""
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
            slot = dt.strftime("%H%M%S")
            if dt.weekday() < 5 and (
                slot == "170000" or (dt.year == 2017 and slot == "210000")
            ):
                yield dt.date(), name


def path_for(name):
    """Reject unexpected paths in the external recording list."""
    if Path(name).name != name or not name.startswith(("FOXNEWS_", "FOXNEWSW_")):
        raise ValueError(name)
    return OUT / "archive" / (name + ".html.gz")


def collect(items):
    """Use one session per worker. Failed requests remain eligible for retry."""
    session = make_session(timeout=30, retries=2)
    errors = {}
    for _, name in items:
        path = path_for(name)
        if path.exists():
            continue
        try:
            time.sleep(1)
            write_atomic(path, fetch_details_html(session, name), compress=True)
        except requests.RequestException as exc:
            errors[name] = type(exc).__name__
    return errors


def main():
    """Cache raw pages first. Build one row per ID including empty results."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--before", type=int, help="Only cache years before this year")
    args = parser.parse_args()
    items = sorted(set(targets()))
    if args.before:
        items = [item for item in items if item[0].year < args.before]
    errors = {}
    with ThreadPoolExecutor(max_workers=2) as pool:
        for group in pool.map(collect, [items[::2], items[1::2]]):
            errors.update(group)
    if args.before:
        return
    rows = []
    for day, name in items:
        error = errors.get(name)
        text = ""
        if not error:
            with gzip.open(path_for(name)) as file:
                text = parse_captions(file.read())
            if not text:
                error = "no snippets"
        rows.append(
            {
                "date": day,
                "identifier": name,
                "text": text,
                "words": len(text.split()),
                "error": error,
            }
        )
    if len({r["identifier"] for r in rows}) != len(rows):
        raise ValueError("Duplicate recording")
    tmp = OUT / "captions.part"
    pq.write_table(pa.Table.from_pylist(rows), tmp, compression="zstd")
    tmp.replace(OUT / "captions.parquet")


if __name__ == "__main__":
    main()
