"""Read website credit lines from the sources retained for released pages."""

import csv
import re
from pathlib import Path

import pyarrow.parquet as pq

from fox_news_transcripts.sources import (
    DIR,
    OUT,
    RECOVERY,
    ROOT,
    SCAN,
    STORIES,
    read_csv,
)

SOURCES = (
    (ROOT / "transcripts.parquet", {"v3.1", "caption_restored"}),
    (ROOT / "additional.parquet", {"additional"}),
    (RECOVERY / "sources.parquet", {"sitemap"}),
    (STORIES / "sources.parquet", {"ordinary_story"}),
    (STORIES / "replays.parquet", {"wayback"}),
    (DIR / "sources.parquet", {"kelly_review"}),
    (SCAN / "sources.parquet", {"expanded_sitemap", "delayed"}),
)

# A later rights clause can name a different company from the credit line.
CREDIT = re.compile(
    r"\b(Transcription )?Copyright [0-9]{4} "
    r"(eMediaMillWorks|FDCH e-Media|Voxant|ASC LLC|CQ Transcriptions|"
    r"CQ-Roll Call|Roll Call|ASC Services II Media|VIQ Media Transcription)\b",
    re.IGNORECASE,
)


def credit(text):
    """Report a named credit and the strongest direct evidence for it."""
    text = " ".join(text.replace("—", "-").split())
    matches = set()
    for m in CREDIT.finditer(text):
        if m[1]:
            basis = "transcription_copyright"
        elif "takes sole responsibility for the accuracy of the transcription" in (
            text[m.end() : m.end() + 180].lower()
        ):
            basis = "accuracy_statement"
        else:
            basis = "copyright_only"
        matches.add((m[2], basis))
    if len(matches) > 1:
        raise ValueError(f"Conflicting credit lines: {matches}")
    return next(iter(matches), ("", "unmatched"))


def evidence(pages):
    """Match the exact collection and URL used for each released page."""
    for path, origins in SOURCES:
        fields = ["text", "suffix"] if path.parent == ROOT else ["raw"]
        for batch in pq.ParquetFile(path).iter_batches(256, columns=["url", *fields]):
            for row in batch.to_pylist():
                page = pages.get(row["url"])
                if page and page["origin"] in origins:
                    yield page, " ".join(row[k] or "" for k in fields)


def metadata(pages, sources):
    """Require one source per page and export only derived fields."""
    rows = {}
    for page, text in sources:
        key = page["text_id"]
        if not key or key in rows:
            raise ValueError(f"Invalid or repeated page key: {key}")
        name, basis = credit(text)
        rows[key] = {
            "text_id": key,
            "credit_name": name,
            "credit_basis": basis,
            "notice_label": page["notice_label"],
            "edited_for_clarity": int(
                "edited for clarity" in page["notice_opening"].lower()
            ),
        }
    if (
        not rows
        or len(rows) != len(pages)
        or rows.keys() != {p["text_id"] for p in pages}
    ):
        raise ValueError("Credit keys differ from released pages")
    return [rows[p["text_id"]] for p in pages]


def main():
    """Write the public companion table without modifying the release."""
    pages = read_csv(OUT / "pages.csv")
    rows = metadata(pages, evidence({p["url"]: p for p in pages}))
    path = Path("data/transcription_metadata.csv")
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
