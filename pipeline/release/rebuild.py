"""Rebuild classification and coverage from the delivered data, offline."""

import csv
import re
import sys
from pathlib import Path

import pyarrow.parquet as pq

from pipeline.coverage.schedule import calendar, period_index, regular
from pipeline.coverage.tables import build_calendar
from pipeline.release.classify import notice, scope
from pipeline.release.summarize_archive import main as summarize
from pipeline.release.verify_distribution import read


def write(folder, name, rows):
    """Keep the originals untouched so a diff exposes any disagreement."""
    with (folder / f"{name}.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def classify(folder, index, slots):
    """Require URL, text ID and program attribution to agree before scoring."""
    pages = {r["text_id"]: r for r in read(folder, "pages")}
    matches = {r["text_id"]: r for r in read(folder, "caption_pages")}
    for batch in pq.ParquetFile(folder / "dialogue.parquet").iter_batches(128):
        for r in batch.to_pylist():
            tid = r["text_id"]
            p = pages.pop(tid)
            if any(str(r[k]) != p[k] for k in r if k != "text"):
                raise ValueError(tid)
            key = p["show"], p["air_date"]
            label, opening = notice(p["notice_opening"])
            p.update(
                notice_label=label,
                explicit_excerpt=str(int(label in {"partial", "excerpt"})),
                mentions_editing=int(
                    bool(re.search(r"\bedited\b", opening, re.IGNORECASE))
                ),
                schedule_status=regular(*key, index)[0],
                recorded_in_slot=slots.get(key, ""),
            )
            p.update(scope(p, r["text"], matches.pop(tid, {})))
            yield p
    if pages or matches:
        raise ValueError("Unlinked page or comparison")


def main(folder, target):
    """Regenerate the main tables without using Vanderbilt or any web requests."""
    if folder.resolve() == target.resolve():
        raise ValueError("Choose a separate output directory")
    target.mkdir(parents=True, exist_ok=True)
    index = period_index(read(folder, "periods"))
    recordings = read(folder, "recordings")
    for r in recordings:
        for field in ("stanford", "cc_export", "cc_words"):
            r[field] = int(r[field] or 0)
    records = list(calendar(recordings, {}, index))
    slots = {(r["show"], r["date"]): r["recorded_in_slot"] for r in records}
    pages = list(classify(folder, index, slots))
    write(target, "pages", pages)
    tables = build_calendar(records, pages, read(folder, "caption_dates"))
    for name in ("calendar", "coverage", "exceptions"):
        write(target, name, tables[name])
    summarize(target)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
