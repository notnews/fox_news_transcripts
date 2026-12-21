"""Check the release against the HTML titles and an independent snippet extraction."""

import csv
import gzip
import hashlib
import html
import re
from pathlib import Path

import pyarrow.parquet as pq

ROOT = Path("data/pile")
SNIPPET = re.compile(r'<div class="snipin\s+nosel"[^>]*>(.*?)</div>', re.DOTALL)


def normalized(value):
    """Ignore punctuation differences between the title and identifier."""
    return re.sub("[^a-z0-9]", "", value.lower())


def main():
    """Check the web pages independently of the BeautifulSoup collector."""
    with (ROOT / "caption_sources.csv").open("w") as file:
        writer = csv.writer(file)
        writer.writerow(
            [
                "identifier",
                "archive_title",
                "html_sha256",
                "snippet_blocks",
                "text_agrees",
                "title_agrees",
            ]
        )
        for table in ("captions", "show_sample"):
            for batch in pq.ParquetFile(ROOT / f"{table}.parquet").iter_batches(64):
                for row in batch.to_pylist():
                    key = row["identifier"]
                    source = ROOT / "archive" / (key + ".html.gz")
                    if not source.exists():
                        writer.writerow([key, None, None, None, None, None])
                        continue
                    with gzip.open(source) as f:
                        raw = f.read()
                    page = raw.decode()
                    title = html.unescape(
                        page.partition("<title>")[2].partition("</title>")[0]
                    )
                    station, _, _, show = key.split("_", 3)
                    day = row["date"]
                    title_ok = (
                        normalized(title.partition(" : ")[0]) == normalized(show)
                        and f" : {station} : {day:%B} {day.day}, {day.year} " in title
                    )
                    parts = SNIPPET.findall(page)
                    words = html.unescape(
                        re.sub("</?[a-zA-Z][^>]*>", " ", " ".join(parts))
                    ).split()
                    writer.writerow(
                        [
                            key,
                            title,
                            hashlib.sha256(raw).hexdigest(),
                            len(parts),
                            words == row["text"].split(),
                            title_ok,
                        ]
                    )


if __name__ == "__main__":
    main()
