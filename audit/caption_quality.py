"""Flag unusual caption language and length without editing broadcast evidence."""

import csv
import re
from pathlib import Path

import pyarrow.parquet as pq

ROOT = Path("data/pile")
COMMON = {
    "the",
    "and",
    "to",
    "of",
    "a",
    "i",
    "in",
    "that",
    "it",
    "you",
    "is",
    "for",
    "on",
    "we",
    "he",
    "be",
    "this",
    "with",
    "are",
    "was",
}


def main():
    """A short fixed list makes a severe loss of common English words visible."""
    with (ROOT / "caption_quality.csv").open("w") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "identifier",
                "words",
                "common_share",
                "delete_chars",
                "repeat_fraction",
                "flags",
            ]
        )
        for name in ["captions", "show_sample"]:
            for b in pq.ParquetFile(ROOT / f"{name}.parquet").iter_batches(64):
                for r in b.to_pylist():
                    text = r["text"]
                    tokens = re.findall("[a-z]+", text.lower())
                    n = r["words"]
                    share = (
                        sum(word in COMMON for word in tokens) / len(tokens)
                        if tokens
                        else None
                    )
                    windows = set(zip(*(tokens[i:] for i in range(8)), strict=False))
                    repeat = (
                        1 - len(windows) / (len(tokens) - 7)
                        if len(tokens) >= 8
                        else None
                    )
                    flags = []
                    if not n:
                        flags.append("empty")
                    elif share is None or share < 0.15:
                        flags.append("low_common_words")
                    if n and not 4000 <= n <= 10000:
                        flags.append("length")
                    if repeat is not None and repeat >= 0.1:
                        flags.append("repetition")
                    writer.writerow(
                        [
                            r["identifier"],
                            n,
                            share,
                            text.count(chr(127)),
                            repeat,
                            "|".join(flags),
                        ]
                    )


if __name__ == "__main__":
    main()
