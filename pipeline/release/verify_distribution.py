"""Verify the delivered tables independently of the build scripts."""

import csv
import hashlib
import sys
from collections import Counter
from datetime import date, timedelta
from pathlib import Path

import pyarrow.parquet as pq


def read(folder, name):
    """Read a named release table."""
    with (folder / f"{name}.csv").open(newline="") as stream:
        return list(csv.DictReader(stream))


def verify_texts(folder, pages):
    """Match every normalized text and publication lag to the page index."""
    pending = {r["text_id"]: r for r in pages}
    if len(pending) != len(pages) or len({r["url"] for r in pages}) != len(pages):
        raise ValueError("Nonunique pages")
    for batch in pq.ParquetFile(folder / "dialogue.parquet").iter_batches(128):
        for r in batch.to_pylist():
            words = r["text"].split()
            tid = hashlib.sha256(" ".join(words).encode()).hexdigest()
            p = pending.pop(tid)
            if (
                tid != r["text_id"]
                or len(words) != r["words"]
                or any(str(r[k]) != p[k] for k in r if k != "text")
                or not 2003 <= r["air_date"].year <= 2022
                or (r["published"] - r["air_date"]).days != r["publication_lag_days"]
            ):
                raise ValueError(tid)
    if pending:
        raise ValueError("Missing dialogue")


def opportunities(periods):
    """Expand regular dates independently from the published intervals."""
    weekdays = {
        "wd": "12345",
        "tue_sat": "23456",
        "sat": "6",
        "sun": "7",
        "weekend": "67",
        "daily": "1234567",
    }
    result = set()
    for p in periods:
        start = date.fromisoformat(p["start"])
        end = date.fromisoformat(p["end"])
        for offset in range((end - start).days + 1):
            day = start + timedelta(days=offset)
            if str(day.isoweekday()) in weekdays[p["days"]]:
                k = p["show"], str(day)
                if k in result:
                    raise ValueError(k)
                result.add(k)
    return result


def verify_tables(folder, pages):
    """Check recording references, calendar preservation and summary denominators."""
    calendar = read(folder, "calendar")
    expected = opportunities(read(folder, "periods"))
    rows = {(r["show"], r["date"]): r for r in calendar}
    if len(rows) != len(calendar) or set(rows) != expected:
        raise ValueError("Schedule mismatch")
    recordings = read(folder, "recordings")
    index = {r["identifier"]: r for r in recordings}
    if len(index) != len(recordings):
        raise ValueError("Repeated identifier")
    slots = {(r["show"], r["date"], r["time_et"][:2]) for r in recordings}
    counts = Counter((p["show"], p["air_date"]) for p in pages)
    for r in read(folder, "coverage"):
        k = r["show"], r["date"]
        row = rows.pop(k)
        if any(r[field] != v for field, v in row.items()) or counts[k] != int(
            r["n_transcripts"]
        ):
            raise ValueError(k)
        h = row["expected_hours_et"]
        if h and any((*k, t) in slots for t in h.split("|")) != (
            r["recorded_in_slot"] == "1"
        ):
            raise ValueError(k)
    if rows:
        raise ValueError("Lost empty days")
    for r in read(folder, "caption_pages"):
        same = index[r["identifier"]]
        other = index[r["control_id"]]
        if (
            same["date"] != r["air_date"]
            or same["show"] != r["show"]
            or other["show"] != r["show"]
            or other["date"] >= r["air_date"]
        ):
            raise ValueError(r["identifier"])
    for name in ("year", "month", "show_year", "show_month"):
        unit = name.split("_")[-1]
        size = 4 if unit == "year" else 7
        totals = Counter(
            (r["show"] if name.startswith("show") else "all", r["air_date"][:size])
            for r in pages
        )
        for r in read(folder, name):
            if totals.pop((r["show"], r[unit]), 0) != int(r["n_transcripts"]) or int(
                r["zero_page_dates"]
            ) + int(r["represented_dates"]) != int(r["regular_dates"]):
                raise ValueError(name)
        if totals:
            raise ValueError(name)


def main(folder):
    """Run full checks from the release directory."""
    pages = read(folder, "pages")
    verify_texts(folder, pages)
    verify_tables(folder, pages)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
