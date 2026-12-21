"""Evaluate overlapping texts against both candidate broadcasts without redating."""

import csv
from pathlib import Path

import pyarrow.parquet as pq

if __package__:
    from pipeline.baseline.caption_matches import grams
else:
    from caption_matches import grams

ROOT = Path("data/pile")


def main():
    """Keep missing captions visible and compare the same words on both dates."""
    with (ROOT / "text_quality.csv").open() as file:
        pairs = {
            r["url"]: r["overlap_url"] for r in csv.DictReader(file) if r["overlap_url"]
        }
    compare(pairs, ROOT / "copy_evidence.csv")


def compare(pairs, output):
    """Compare one direct partner per URL with both recording sets."""
    urls = set(pairs) | set(pairs.values())
    cols = ["url", "air_date", "notice_show", "recording_ids"]
    pages = {
        r["url"]: r
        for r in pq.read_table(
            ROOT / "programs.parquet", columns=cols, filters=[("url", "in", list(urls))]
        ).to_pylist()
    }
    ids = {i for r in pages.values() for i in r["recording_ids"]}
    captions = {}
    for table in ["captions", "show_sample"]:
        for r in pq.read_table(
            ROOT / f"{table}.parquet", filters=[("identifier", "in", list(ids))]
        ).to_pylist():
            if r["words"]:
                captions[r["identifier"]] = grams(r["text"])
    with output.open("w") as file:
        writer = csv.writer(file)
        writer.writerow(
            [
                "url",
                "overlap_url",
                "side",
                "notice_show",
                "air_date",
                "identifier",
                "web_phrases",
                "matches",
            ]
        )
        for r in pq.read_table(
            ROOT / "transcripts.parquet",
            columns=["url", "text"],
            filters=[("url", "in", list(pairs))],
        ).to_pylist():
            url = r["url"]
            text = grams(r["text"])
            for side, key in [("own", url), ("other", pairs[url])]:
                page = pages[key]
                available = sorted(set(page["recording_ids"]) & captions.keys())
                for name in available or [None]:
                    hits = len(captions[name] & text) if name else None
                    writer.writerow(
                        [
                            url,
                            pairs[url],
                            side,
                            page["notice_show"],
                            page["air_date"],
                            name,
                            len(text),
                            hits,
                        ]
                    )


if __name__ == "__main__":
    main()
