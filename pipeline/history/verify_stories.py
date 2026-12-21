"""Cross-check local analysis text, monthly summaries, retrieval and coverage."""

import csv
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq

from pipeline.recovery.recovery_results import SELECTION, file_hash, read_csv
from pipeline.recovery.story_frame import STORIES


def main():
    """Recalculate IDs from final text and reconcile the full selection ledger."""
    urls = set()
    ids = set()
    days = set()
    monthly = Counter()
    words = Counter()
    added = set()
    coverage = read_csv(STORIES / "coverage.csv")
    for batch in pq.ParquetFile(STORIES / "analysis.parquet").iter_batches(128):
        for r in batch.to_pylist():
            text = r["text"]
            tokens = text.split()
            key = hashlib.sha256(" ".join(tokens).encode()).hexdigest()
            if not tokens or len(tokens) != r["words"] or key != r["text_id"]:
                raise ValueError(f"Text or word count differs for {r['url']}")
            if key in ids or r["url"] in urls:
                raise ValueError(f"Duplicate row {r['url']}")
            if "search" in text and re.search(r"\( *search *\)", text):
                raise ValueError(f"Unremoved marker {r['url']}")
            ids.add(key)
            urls.add(r["url"])
            if r["source"] in {"ordinary_story", "wayback"}:
                added.add(r["url"])
                days.add((str(r["air_date"]), r["notice_show"]))
            group = str(r["published_date"])[:7], r["notice_show"] or "", r["source"]
            monthly[group] += 1
            words[group] += len(tokens)
    summary = read_csv(STORIES / "publication_month.csv")
    for r in summary:
        group = r["month"], r["notice_show"], r["source"]
        count = monthly.pop(group)
        total = words.pop(group)
        if (int(r["n_transcripts"]), int(r["words"]), float(r["mean_words"])) != (
            count,
            total,
            total / count,
        ):
            raise ValueError(f"Monthly totals disagree at {group}")
    if monthly or words:
        raise ValueError("Missing groups")
    original = {(r["date"], r["show"]) for r in read_csv(SELECTION / "coverage.csv")}
    after = {(r["date"], r["show"]) for r in coverage}
    if original != after or len(coverage) != len(original):
        raise ValueError("Coverage keys changed")
    if days & after != {
        (r["date"], r["show"])
        for r in coverage
        if int(r["ordinary_story"]) or int(r["wayback"])
    }:
        raise ValueError("Missing or extra ordinary show date")
    decisions = read_csv(STORIES / "decisions.csv")
    if added != {r["url"] for r in decisions if r["decision"] == "retain"}:
        raise ValueError("Analysis table and retention decisions differ")
    speaker = read_csv(STORIES / "speaker_evidence.csv")
    if len(speaker) != len(urls) or {r["url"] for r in speaker} != urls:
        raise ValueError("Speaker evidence does not cover all URLs")
    for name in ["analysis.json", "manifest.json"]:
        for path, expected in json.loads((STORIES / name).read_text())[
            "sha256"
        ].items():
            if file_hash(Path(path)) != expected:
                raise ValueError(f"Checksum mismatch {path}")
    with (STORIES / "checksums.csv").open("w") as f:
        writer = csv.writer(f)
        writer.writerow(["filename", "sha256"])
        for path in sorted(STORIES.iterdir()):
            if (
                path.suffix in {".parquet", ".json", ".csv", ".zip"}
                and path.name != "checksums.csv"
            ):
                writer.writerow([path.name, file_hash(path)])


if __name__ == "__main__":
    main()
