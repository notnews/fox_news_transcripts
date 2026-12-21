"""Profile show-year consistency on screened pages and check the joins."""

import csv
import hashlib
from collections import defaultdict
from pathlib import Path
from statistics import median

import pyarrow.parquet as pq

ROOT = Path("data/pile")


def main():
    """Compare dated web pages with dates recorded for the same show."""
    with (ROOT / "screen.csv").open() as file:
        ledger = {x["url"]: x for x in csv.DictReader(file)}
    programs = {
        r["url"]: r for r in pq.read_table(ROOT / "programs.parquet").to_pylist()
    }
    if ledger.keys() != programs.keys() or len(ledger) != 22503:
        raise ValueError("Program and screen keys differ")
    kept = {k: r for k, r in ledger.items() if r["included"] == "True"}
    tags = defaultdict(set)
    matched = defaultdict(set)
    airings = defaultdict(set)
    shows = defaultdict(list)
    record_keys = set()
    for r in pq.read_table(ROOT / "recordings.parquet").to_pylist():
        key = r["identifier"]
        if key in record_keys:
            raise ValueError(key)
        record_keys.add(key)
        day = r["date_eastern"]
        tag = r["show_tag"] or ""
        tags[r["show"], tag, day.year].add(day)
        if tag:
            airings[tag, day.year].add(day)
            matched[tag, day].add(key)
    for url, p in programs.items():
        if set(p["recording_ids"]) != matched.get(
            (p["notice_show"], p["air_date"]), set()
        ):
            raise ValueError(url)
    seen = set()
    for batch in pq.ParquetFile(ROOT / "dialogue.parquet").iter_batches(128):
        for x in batch.to_pylist():
            url = x["url"]
            meta = kept.pop(url)
            tokens = x.pop("text").split()
            key = hashlib.sha256(" ".join(tokens).encode()).hexdigest()
            if key in seen or key != x["text_id"] or key != meta["dialogue_id"]:
                raise ValueError(url)
            seen.add(key)
            if (
                len(tokens) != x["words"]
                or x["words"] + int(meta["removed_words"]) != programs[url]["words"]
            ):
                raise ValueError(url)
            if x["air_date"] and x["notice_show"]:
                shows[x["notice_show"], x["air_date"].year].append(x)
    if kept:
        raise ValueError("Missing screened records")
    web = {k: {r["air_date"] for r in rows} for k, rows in shows.items()}
    with (ROOT / "dialogue_year.csv").open("w") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "notice_show",
                "air_year",
                "pages",
                "words",
                "median_words",
                "partial",
                "long_pages",
                "tag_conflicts",
                "lag_flags",
                "web_dates",
                "recorded_dates",
                "both",
                "web_only",
                "recorded_only",
            ]
        )
        for k in sorted(set(shows) | set(airings)):
            rows = shows[k]
            days = web.get(k, set())
            rec = airings[k]
            sizes = [x["words"] for x in rows]
            writer.writerow(
                [
                    *k,
                    len(rows),
                    sum(sizes),
                    median(sizes) if rows else None,
                    sum(r["notice"] == "partial" for r in rows),
                    sum(n >= 5000 for n in sizes),
                    sum(r["comparison"] == "conflict" for r in rows),
                    sum(not -1 <= r["publication_lag_days"] <= 30 for r in rows),
                    len(days),
                    len(rec),
                    len(days & rec),
                    len(days - rec),
                    len(rec - days),
                ]
            )
    with (ROOT / "stanford_year.csv").open("w") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "stanford_show",
                "mapped_show",
                "year",
                "recorded_dates",
                "screened_overlap_dates",
            ]
        )
        for (name, tag, year), days in sorted(tags.items()):
            common = len(web.get((tag, year), set()) & days) if tag else None
            writer.writerow([name, tag, year, len(days), common])


if __name__ == "__main__":
    main()
