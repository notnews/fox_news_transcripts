"""Keep additional recording evidence separate from the frozen schedule."""

import csv
import hashlib
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path
from time import strptime

import pyarrow.parquet as pq

from pipeline.baseline.pile import ROOT
from pipeline.history.interviews import OUT
from pipeline.recovery.story_frame import STORIES

VANDY = Path("../notwork_news/data/archive/vandy.csv")
LABELS = {
    "FOX Report": "fox-report",
    "FOX Report Saturday": "fox-report",
    "FOX Report Sunday": "fox-report",
    "Fox Report With Jon Scott": "fox-report",
    "The FOX Report With Jon Scott": "fox-report",
    "The Kelly File": "the-kelly-file",
    "Glenn Beck": "glenn-beck",
    "FOX News Watch": "fox-news-watch",
}


def vanderbilt(path):
    """Group distinct historical segment IDs by the printed broadcast date."""
    # Dataverse file 3654192 identifies the frozen segment export by MD5.
    with path.open("rb") as f:
        if (
            hashlib.file_digest(f, "md5").hexdigest()
            != "4399295784be824e5c59914a4c0bf343"
        ):
            raise ValueError("Unexpected Vanderbilt export")
    hours = defaultdict(Counter)
    ids = set()
    with path.open(encoding="latin1", newline="") as f:
        for r in csv.DictReader(f):
            if r["program_title"] != "FNC Evening News":
                continue
            key = r["broadcast_order"]
            if not key or key in ids:
                raise ValueError(key)
            ids.add(key)
            day = date(*strptime(r["date"], "%A, %b %d, %Y")[:3])
            if day.strftime("%A, %b %d, %Y") != r["date"]:
                raise ValueError(r["date"])
            stamp = strptime(r["broadcast_time"].split("-")[0].strip(), "%I:%M:%S %p")
            hours[day][stamp.tm_hour] += 1
    counts = Counter()
    with (OUT / "slot_review.csv").open("w") as f:
        w = csv.writer(f)
        w.writerow(["date", "source_hours", "segments"])
        for day, times in sorted(hours.items()):
            if usual_slot(times):
                counts[day, "fox-report"] = sum(times.values())
            else:
                w.writerow(
                    [day, "|".join(map(str, sorted(times))), sum(times.values())]
                )
    return counts


def usual_slot(times):
    """Require a strict majority of starts in the usual source hour."""
    return times.get(18, 0) * 2 > sum(times.values())


def expand(records, segments, pages):
    """Union independent source keys before counting qualifying web pages."""
    slots = defaultdict(list)
    ids = set()
    for r in records:
        if r["show"] not in LABELS:
            continue
        if r["show_tag"] or r["identifier"] in ids:
            raise ValueError(r["identifier"])
        ids.add(r["identifier"])
        slots[r["date_eastern"], LABELS[r["show"]]].append(
            (r["time_eastern"], r["identifier"])
        )
    counts = Counter()
    for r in pages:
        day = r["air_date"]
        if day and 0 <= (r["published_date"] - day).days <= 30:
            counts[day, r["notice_show"]] += 1
    for key in sorted(slots.keys() | segments.keys()):
        day, show = key
        times = sorted(slots.get(key, []))
        yield {
            "date": day,
            "show": show,
            "vanderbilt_segments": segments.get(key, 0),
            "stanford_recordings": len(times),
            "times_et": "|".join(t for t, _ in times),
            "identifiers": "|".join(i for _, i in times),
            "n_transcripts": counts[key],
        }


def main():
    """Reject collisions with the previously released coverage frame."""
    OUT.mkdir(parents=True, exist_ok=True)
    records = pq.read_table(ROOT / "recordings.parquet").to_pylist()
    pages = pq.read_table(
        STORIES / "analysis.parquet",
        columns=["air_date", "notice_show", "published_date"],
    ).to_pylist()
    rows = list(expand(records, vanderbilt(VANDY), pages))
    with (STORIES / "coverage.csv").open() as f:
        prior = {(r["date"], r["show"]) for r in csv.DictReader(f)}
    if any((str(r["date"]), r["show"]) in prior for r in rows):
        raise ValueError("Repeated baseline date")
    with (OUT / "additional_days.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
