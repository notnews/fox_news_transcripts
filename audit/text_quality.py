"""Screen within-page repetition and cross-date reuse without merging web pages."""

import csv
import re
import zlib
from collections import Counter, defaultdict
from pathlib import Path

import pyarrow.parquet as pq

ROOT = Path("data/pile")
TOKEN = re.compile(rb"[a-z0-9]+")
BOILER = re.compile(
    r"(?:click here|subscribe to|fox news app|all rights reserved|"
    r"may be updated\.|copyright \d{4}|this is a rush transcript)",
    re.IGNORECASE,
)


def windows(text):
    """Use normalized eight-word sequences, as in the same-day screen."""
    tokens = TOKEN.findall(text.lower().encode())
    return zip(*(tokens[i:] for i in range(8)), strict=False)


def main():
    """Sample consistently across documents, then verify flagged pairs exactly."""
    index = defaultdict(list)
    pairs = set()
    rows = []
    path = ROOT / "transcripts.parquet"
    for b in pq.ParquetFile(path).iter_batches(64, columns=["url", "text"]):
        for row in b.to_pylist():
            url, text = row["url"], row["text"]
            unique = set(windows(text))
            # CRC only selects a stable 1/64 sample. Compare actual word tuples.
            sample = [g for g in unique if zlib.crc32(b" ".join(g)) % 64 == 0]
            counts = Counter(other for g in sample for other in index[g])
            n = len(rows)
            for other, hits in counts.items():
                if hits >= 3 and hits >= 0.4 * min(len(sample), rows[other][2]):
                    pairs.add((other, n))
            for g in sample:
                index[g].append(n)
            num = len(TOKEN.findall(text.lower().encode())) - 7
            rows.append(
                (
                    url,
                    1 - len(unique) / num,
                    len(sample),
                    len(BOILER.findall(text)),
                    text.rstrip().endswith(("-", "—", "\u2013")),
                )
            )
    del index
    wanted = {rows[i][0] for pair in pairs for i in pair}
    texts = {}
    for b in pq.ParquetFile(path).iter_batches(128, columns=["url", "text"]):
        for row in b.to_pylist():
            if row["url"] in wanted:
                texts[row["url"]] = row["text"]
    best = {}
    for i, j in sorted(pairs):
        left, right = rows[i][0], rows[j][0]
        a, b = set(windows(texts[left])), set(windows(texts[right]))
        n = len(a & b)
        for key, value in [(left, (n / len(a), right)), (right, (n / len(b), left))]:
            if value[0] >= 0.5:
                best[key] = max(best.get(key, value), value)
    with (ROOT / "text_quality.csv").open("w") as file:
        writer = csv.writer(file)
        writer.writerow(
            [
                "url",
                "repeated_fraction",
                "sample_size",
                "boilerplate_hits",
                "ends_in_dash",
                "overlap_fraction",
                "overlap_url",
            ]
        )
        for row in rows:
            writer.writerow([*row, *best.get(row[0], (None, None))])


if __name__ == "__main__":
    main()
