"""Select comparable broadcast dates independently of caption availability."""

import csv
import gzip
import hashlib
from collections import defaultdict

import pyarrow as pa
import pyarrow.parquet as pq
from archive_news_cc.parse import parse_captions
from captions import OUT, collect, path_for


def sample():
    """Cover disputed programs and up to two agreement dates per program-year."""
    records = {
        r["identifier"]: r
        for r in pq.read_table(OUT / "recordings.parquet").to_pylist()
    }
    with (OUT / "text_quality.csv").open() as file:
        suspect = {
            r["url"]
            for r in csv.DictReader(file)
            if float(r["repeated_fraction"]) >= 0.1 or r["overlap_url"]
        }
    groups = defaultdict(set)
    reasons = defaultdict(set)
    for row in pq.read_table(OUT / "programs.parquet").to_pylist():
        show = row["notice_show"]
        if show == "the-five" or not row["recording_ids"]:
            continue
        # Avoid overnight replays that usually belong to the previous day.
        candidates = [
            records[i]
            for i in row["recording_ids"]
            if records[i]["time_eastern"] >= "06:00:00"
        ]
        if not candidates:
            continue
        chosen = min(candidates, key=lambda r: (r["time_eastern"], r["identifier"]))
        item = (row["air_date"], chosen["identifier"])
        if row["url"] in suspect:
            reasons[item].add("repetition")
        if row["comparison"] == "conflict":
            reasons[item].add("conflict")
        elif row["comparison"] == "agree":
            groups[show, row["air_date"].year].add(item)
    for group in groups.values():
        for item in sorted(group, key=lambda x: hashlib.sha256(x[1].encode()).digest())[
            :2
        ]:
            reasons[item].add("agreement_sample")
    return reasons


def main():
    """Store failures in the sample so matching cannot silently select on success."""
    targets = sample()
    errors = collect(sorted(targets))
    rows = []
    for (day, name), reason in sorted(targets.items()):
        error = errors.get(name)
        text = ""
        if not error:
            with gzip.open(path_for(name)) as f:
                text = parse_captions(f.read())
            if not text:
                error = "no snippets"
        rows.append(
            {
                "identifier": name,
                "date": day,
                "selection": sorted(reason),
                "text": text,
                "words": len(text.split()),
                "error": error,
            }
        )
    pq.write_table(
        pa.Table.from_pylist(rows), OUT / "show_sample.parquet", compression="zstd"
    )


if __name__ == "__main__":
    main()
