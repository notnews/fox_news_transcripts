"""Resolve recording labels and local dates across the two inventories."""

from collections import Counter, defaultdict
from datetime import UTC, datetime
from zoneinfo import ZoneInfo

import pyarrow.parquet as pq

from fox_news_transcripts.sources import ROOT, SCAN, read_csv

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


NY = ZoneInfo("America/New_York")


def archival_label(name):
    """Use exact legacy series labels when the Stanford index has no row."""
    raw = " ".join(name.split("_")[3:]).lower().removeprefix("the ")
    if raw in {
        "fox report",
        "fox report with shepard smith",
        "fox report with jon scott",
        "fox report saturday",
        "fox report sunday",
        "fox report with julie banderas",
    }:
        return "fox-report"
    return {
        "kelly file": "the-kelly-file",
        "glenn beck": "glenn-beck",
        "fox news watch": "fox-news-watch",
    }.get(raw, "unmapped")


def local_time(name):
    """Convert the UTC recording identifier to Eastern civil time."""
    return (
        datetime.strptime(name.split("_", 1)[1][:15], "%Y%m%d_%H%M%S")
        .replace(tzinfo=UTC)
        .astimezone(NY)
    )


ALIASES = {
    **LABELS,
    "The First 100 Days": "the-first-100-days",
    "Fox News Night": "fox-news-night",
    "Fox News at Night": "fox-news-night",
    "Fox News at Night With Shannon Bream": "fox-news-night",
    "Geraldo at Large": "at-large",
}


def recordings():
    """Union IDs before dates and preserve labels without a program mapping."""
    records = {}
    for r in pq.read_table(ROOT / "recordings.parquet").to_pylist():
        key = r["identifier"]
        if key in records:
            raise ValueError(key)
        records[key] = {
            "identifier": key,
            "label": r["show"],
            "show": r["show_tag"] or ALIASES.get(r["show"], ""),
            "date": str(r["date_eastern"]),
            "time_et": r["time_eastern"],
            "stanford": 1,
            "cc_export": 0,
            "cc_words": "",
        }
    for r in read_csv(SCAN / "cc_index.csv"):
        key = r["identifier"]
        show = r["show"] if r["show"] != "unmapped" else ""
        row = records.setdefault(
            key,
            {
                "identifier": key,
                "label": " ".join(key.split("_")[3:]),
                "show": show,
                "date": r["date"],
                "time_et": r["time_et"],
                "stanford": 0,
            },
        )
        if (row["date"], row["time_et"], row["show"]) != (
            r["date"],
            r["time_et"],
            show,
        ):
            raise ValueError((key, row, r))
        row.update(cc_export=1, cc_words=int(r["words"]))
    return list(records.values())
