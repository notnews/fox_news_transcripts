"""Freeze one local calendar build with checksums and its actual input names."""

import hashlib
import json
import sys
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from pipeline.coverage.report_days import DIR, OUT, SCAN
from pipeline.coverage.selection import ROOT, file_hash


def main(*, history=False):
    """Keep source texts and restricted segment records out of the bundle."""
    inputs = [
        ROOT / "recordings.parquet",
        OUT / "additional_days.csv",
        OUT / "analysis.parquet",
        DIR / "old_kelly.csv",
        DIR / "reviewed_supplement.parquet",
        *sorted(SCAN.glob("captions_*.csv.gz")),
    ]
    if (SCAN / "supplement.parquet").exists():
        inputs.append(SCAN / "supplement.parquet")
    files = [
        (Path("audit") if f.endswith(".md") else Path(__file__).parent) / f
        for f in (
            "program_periods.csv",
            "report_overlaps.csv",
            "report.md",
            "telecasts.py",
            "schedule.py",
            "report_days.py",
            "report_matches.py",
            "cc_extract.py",
        )
    ]
    files.extend(
        SCAN / f"{name}.csv"
        for name in (
            "calendar",
            "calendar_join",
            "calendar_year",
            "calendar_month",
            "recording_links",
            "page_links",
            "other_dates",
            "all_dates",
            "all_join",
            "all_year",
            "weekday_slots",
            "left",
            "left_join",
            "left_year",
            "cc_index",
        )
    )
    if history:
        inputs.extend(
            [
                Path("data/audit/annual.csv"),
                ROOT / "caption_dates.csv",
                ROOT / "caption_pairs.csv",
                SCAN / "network_2014.csv.gz",
                SCAN / "date_review.parquet",
                SCAN / "sources.parquet",
                SCAN / "decisions.csv",
                SCAN / "dated_dialogue.parquet",
                SCAN / "grapevine_pages.parquet",
            ]
        )
        files.extend(
            (Path("audit") if f.endswith(".md") else Path("pipeline/history")) / f
            for f in (
                "history.py",
                "history_texts.py",
                "date_evidence.py",
                "history.md",
            )
        )
        files.extend(
            SCAN / f"{name}.csv"
            for name in [
                "history",
                "history_month",
                "changes",
                "length_windows",
                "length_switches",
                "switch_captions",
                "date_evidence",
                "dated_year",
                "dated_month",
                "dated_changes",
                "date_sensitivity",
                "unassigned",
            ]
        )
    manifest = {
        "inputs": {str(f): file_hash(f) for f in inputs},
        "files": {f.name: file_hash(f) for f in files},
    }
    path = SCAN / ("history.zip" if history else "calendar.zip")
    temp = path.with_suffix(".zip.part")
    with ZipFile(temp, "w", compression=ZIP_DEFLATED) as archive:
        for f in files:
            archive.write(f, f.name)
        archive.writestr("manifest.json", json.dumps(manifest, indent=2))
    with ZipFile(temp) as archive:
        for name, digest in manifest["files"].items():
            if hashlib.sha256(archive.read(name)).hexdigest() != digest:
                raise ValueError(name)
    temp.replace(path)


if __name__ == "__main__":
    main(history=sys.argv[1:] == ["--history"])
