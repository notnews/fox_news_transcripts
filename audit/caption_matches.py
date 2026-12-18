"""Compare caption dates against the final corpus, including earlier-only pages."""

import csv
from collections import defaultdict
from pathlib import Path

import pyarrow.parquet as pq

ROOT = Path("data/pile")


def main():
    """Record candidate URLs, preserving dates with zero or multiple matches."""
    dates = defaultdict(list)
    fields = ["url", "air_date", "prefix", "long_page"]
    corpus = pq.read_table(ROOT / "transcripts.parquet", columns=fields)
    for row in corpus.to_pylist():
        if row["long_page"] and "the five" in row["prefix"].lower():
            dates[row["air_date"]].append(row["url"])
    captions = pq.read_table(ROOT / "captions.parquet")
    with (ROOT / "caption_dates.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["date", "identifier", "words", "error", "matches", "urls"])
        for r in captions.to_pylist():
            urls = dates[r["date"]]
            writer.writerow(
                [
                    r["date"],
                    r["identifier"],
                    r["words"],
                    r["error"],
                    len(urls),
                    "|".join(urls),
                ]
            )


if __name__ == "__main__":
    main()
