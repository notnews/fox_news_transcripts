"""Preserve only corroborated Sunday interviews as a separate supplement."""

import csv
import json
import re
import shutil
from collections import Counter
from datetime import date

import pyarrow as pa
import pyarrow.parquet as pq

from pipeline.baseline.dialogue import screen
from pipeline.baseline.pile import ROOT, digest
from pipeline.baseline.text_quality import windows
from pipeline.coverage.selection import file_hash
from pipeline.history.interviews import OUT, repeated
from pipeline.history.speaker_evidence import evidence
from pipeline.recovery.classify_recovery import SITE, notice_info
from pipeline.recovery.combine_recovery import SCHEMA
from pipeline.recovery.search_markers import strip_markers
from pipeline.recovery.story_frame import STORIES


def excerpt(r):
    """Check the first line independently of the discovery snippet."""
    header, _, body = r["text"].partition("\n")
    show, day = notice_info(header)
    published = date.fromisoformat(r["published"])
    if (
        r["tag"] != "fox-news-sunday"
        or show != r["tag"]
        or not day
        or day.weekday() != 6
        or not 2003 <= day.year <= 2024
        or not 0 <= (published - day).days <= 30
        or not header.startswith("The following is a ")
        or not body.startswith(
            ("CHRIS WALLACE,", '"FOX NEWS SUNDAY" GUEST HOST BRIT HUME')
        )
        or SITE.search(body)
    ):
        return None
    text, markers = strip_markers(re.sub(r"\n+: ", ": ", body).strip())
    grams = list(windows(text))
    fraction = 1 - len(set(grams)) / max(len(grams), 1) if grams else 0
    text, reasons = screen(text, {"repeated_fraction": fraction, "overlap_fraction": 0})
    info = evidence(text)
    if (
        reasons
        or info["outside_changes"] < 5
        or info["unbalanced_markers"]
        or "|" not in repeated(text)
        or len(text.split()) < 40
    ):
        return None
    return {
        "url": r["url"],
        "source": "additional",
        "notice_show": show,
        "air_date": day,
        "published_date": published,
        "comparison": None,
        "search_markers": markers,
        "words": len(text.split()),
        "text_id": digest(text),
        "text": text,
    }


def main():
    """Write a supplement and cross-check keys against the prior corpus."""
    with (OUT / "interviews.csv").open() as f:
        wanted = {r["url"] for r in csv.DictReader(f) if r["queue"] == "notice_review"}
    leads = pq.read_table(OUT / "leads.parquet").to_pylist()
    added = [v for r in leads if r["url"] in wanted and (v := excerpt(r))]
    if not added:
        raise ValueError("No qualifying excerpts")
    base = STORIES / "analysis.parquet"
    table = pq.read_table(base, columns=["url", "text_id"])
    for key in ("url", "text_id"):
        values = table[key].to_pylist() + [r[key] for r in added]
        if len(set(values)) != len(values):
            raise ValueError(key)
    output = OUT / "sunday.parquet"
    pq.write_table(pa.Table.from_pylist(added, schema=SCHEMA), output)
    with (STORIES / "coverage.csv").open() as f:
        days = {(r["date"], r["show"]): r for r in csv.DictReader(f)}
    for r in added:
        key = str(r["air_date"]), r["notice_show"]
        if key not in days:
            raise ValueError(key)
        days[key]["additional"] = days[key].get("additional", 0) + 1
    with (OUT / "coverage.csv").open("w") as f:
        w = csv.DictWriter(
            f, fieldnames=["basis", "date", "show", "previous", "additional", "total"]
        )
        w.writeheader()
        for (day, show), r in days.items():
            n = r.get("additional", 0)
            w.writerow(
                {
                    "basis": r["basis"],
                    "date": day,
                    "show": show,
                    "previous": r["total"],
                    "additional": n,
                    "total": int(r["total"]) + n,
                }
            )
    combined = OUT / "analysis.parquet"
    temporary = combined.with_suffix(".part")
    if shutil.disk_usage(OUT).free < base.stat().st_size + 512 * 1024**2:
        raise RuntimeError("Insufficient space for the combined table")
    with pq.ParquetWriter(temporary, SCHEMA, compression="zstd") as writer:
        for source in (base, output):
            for batch in pq.ParquetFile(source).iter_batches(128):
                writer.write_batch(batch)
    if pq.ParquetFile(temporary).metadata.num_rows != table.num_rows + len(added):
        raise ValueError("Combined count mismatch")
    temporary.replace(combined)
    counts, words = Counter(), Counter()
    cols = ["published_date", "notice_show", "source", "words"]
    for row in pq.read_table(combined, columns=cols).to_pylist():
        group = (
            str(row["published_date"])[:7],
            row["notice_show"] or "",
            row["source"],
        )
        counts[group] += 1
        words[group] += row["words"]
    with (OUT / "publication_month.csv").open("w") as f:
        writer_csv = csv.writer(f)
        writer_csv.writerow(
            ["month", "notice_show", "source", "n_transcripts", "words", "mean_words"]
        )
        for group, n in sorted(counts.items()):
            writer_csv.writerow([*group, n, words[group], words[group] / n])
    files = [
        combined,
        OUT / "publication_month.csv",
        base,
        ROOT / "additional.parquet",
        STORIES / "coverage.csv",
        ROOT / "recordings.parquet",
        STORIES.parent / "sources.parquet",
        STORIES / "sources.parquet",
        STORIES / "replays.parquet",
        *[
            OUT / name
            for name in (
                "interviews.csv",
                "leads.parquet",
                "pairs.csv",
                "coverage.csv",
                "additional_days.csv",
                "slot_review.csv",
                "sunday.parquet",
            )
        ],
    ]
    (OUT / "hashes.json").write_text(
        json.dumps({str(p): file_hash(p) for p in files}, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
