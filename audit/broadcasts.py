"""Index Stanford's Fox recordings and link possible matches to dated Fox pages."""

import csv
import gzip
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path("data/pile")
# Explicit names only. For example, FOX Report is not Special Report.
ALIASES = {
    "Hannity": "hannity",
    "The Five": "the-five",
    "The OReilly Factor": "oreilly-factor",
    "Special Report With Bret Baier": "special-report",
    "Your World With Neil Cavuto": "your-world",
    "Tucker Carlson Tonight": "tucker-carlson-tonight",
    "The Ingraham Angle": "ingraham-angle",
    "The Story With Martha MacCallum": "the-story",
    "FOX News Sunday With Chris Wallace": "fox-news-sunday",
    "FOX News Sunday": "fox-news-sunday",
    "On the Record": "on-the-record",
    "Greta Van Susteren": "on-the-record",
    "Justice With Judge Jeanine": "justice-with-judge-jeanine",
    "Gutfeld": "gutfeld",
    "The Journal Editorial Report": "journal-editorial-report",
    "The Greg Gutfeld Show": "the-greg-gutfeld-show",
    "MediaBuzz": "media-buzz",
    "Life Liberty  Levin": "life-liberty-levin",
    "Watters World": "watters-world",
    "Sunday Morning Futures With Maria Bartiromo": "sunday-morning-futures",
    "Sunday Morning Futures": "sunday-morning-futures",
    "The Fox News Specialists": "the-fox-news-specialists",
    "The Next Revolution With Steve Hilton": "the-next-revolution",
}


def index():
    """Keep reruns and unmatched broadcasts, including unmapped shows."""
    seen = set()
    with gzip.open("data/audit/videos.csv.gz", "rt", newline="") as source:
        for row in csv.DictReader(source):
            if row["channel"] != "FOXNEWS":
                continue
            name = row["name"]
            if name in seen or name.split("_")[0] not in {"FOXNEWS", "FOXNEWSW"}:
                raise ValueError(name)
            seen.add(name)
            stamp = datetime.strptime(
                name.split("_", 1)[1][:15], "%Y%m%d_%H%M%S"
            ).replace(tzinfo=UTC)
            local = stamp.astimezone(ZoneInfo("America/New_York"))
            yield {
                "identifier": name,
                "show": row["show"],
                "start_utc": stamp,
                "date_eastern": local.date(),
                "time_eastern": local.strftime("%H:%M:%S"),
                "show_tag": ALIASES.get(row["show"]),
            }


def main():
    """Return candidates, without choosing an airing when a program repeats."""
    pages = defaultdict(list)
    for r in pq.read_table(
        ROOT / "transcripts.parquet", columns=["show_tag", "air_date", "url"]
    ).to_pylist():
        tag = r["show_tag"]
        if tag == "your-world-cavuto":
            tag = "your-world"
        if tag and r["air_date"]:
            pages[tag, r["air_date"]].append(r["url"])
    rows = list(index())
    for row in rows:
        urls = pages[row["show_tag"], row["date_eastern"]]
        row["candidate_urls"] = sorted(urls)
    pq.write_table(
        pa.Table.from_pylist(rows), ROOT / "recordings.parquet", compression="zstd"
    )


if __name__ == "__main__":
    main()
