"""Measure evidence of speaker changes without treating labels as identities."""

import csv
import re
from collections import Counter
from itertools import pairwise

import pyarrow.parquet as pq

from pipeline.baseline.pile import BAD, TURN
from pipeline.recovery.story_frame import STORIES

CLIP = re.compile(
    r"^\s*[\[(](BEGIN|END) (?:[A-Z ]{0,30}CLIPS?|VIDEOTAPE)\b", re.IGNORECASE
)
ROLE = re.compile(r"\s*\([^)]*\)\s*")
GENERIC = re.compile(
    r"^(?:UNIDENTIFIED|UNKNOWN|CROWD|AUDIENCE|ANNOUNCER|HOST|REPORTER|"
    r"VOICE|TRANSLATOR|MALE|FEMALE|MAN|WOMAN)\b"
)


def evidence(text):
    """Fold full and abbreviated labels to their last name-like token."""
    outside = []
    all_names = []
    generic = 0
    labels = set()
    clip_words = 0
    opened = False
    unbalanced = False
    turns = 0
    for line in text.splitlines():
        if event := CLIP.match(line):
            begin = event[1].lower() == "begin"
            if opened == begin:
                unbalanced = True
            opened = begin
            continue
        if opened:
            clip_words += len(line.split())
        # A backtick in O`REILLY and quoted aliases like "TIFFANY" are
        # printing conventions. Leave the original dialogue untouched.
        label_line = line.replace("`", "'").replace('"', "")
        if not (match := TURN.match(line) or TURN.match(label_line)) or BAD.match(line):
            continue
        turns += 1
        original = match[0].rstrip(": ").upper()
        labels.add(original)
        head = ROLE.sub("", original.split(",")[0]).strip()
        if not head or GENERIC.match(head):
            generic += 1
            continue
        token = re.sub("[^A-Z]", "", head.split()[-1])
        if token:
            all_names.append(token)
            if not opened:
                outside.append(token)
    changes = sum(a != b for a, b in pairwise(outside))
    full_changes = sum(a != b for a, b in pairwise(all_names))
    if not full_changes:
        status = "generic_or_single" if generic else "no_name_change"
    elif opened or unbalanced:
        status = "clip_boundary_review"
    elif not changes:
        status = "changes_with_recordings_only"
    elif changes == 1:
        status = "one_change"
    else:
        status = "multiple_changes"
    return {
        "status": status,
        "labels": len(labels),
        "turns": turns,
        "all_changes": full_changes,
        "generic_labels": generic,
        "unbalanced_markers": opened or unbalanced,
        "outside_tokens": len(set(outside)),
        "outside_changes": changes,
        "clip_words": clip_words,
        "first_tokens": "|".join(dict.fromkeys(all_names))[:150],
    }


def main():
    """Export per-page evidence and comparable counts by publication year."""
    yearly = Counter()
    rows = []
    for batch in pq.ParquetFile(STORIES / "analysis.parquet").iter_batches(128):
        for row in batch.to_pylist():
            info = evidence(row["text"])
            year = row["published_date"].year
            yearly[year, row["source"], info["status"]] += 1
            rows.append(
                {
                    "url": row["url"],
                    "source": row["source"],
                    "year": year,
                    "show": row["notice_show"],
                    "words": row["words"],
                    **info,
                }
            )
    with (STORIES / "speaker_evidence.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with (STORIES / "speaker_year.csv").open("w") as f:
        w = csv.writer(f)
        w.writerow(["year", "source", "status", "n_transcripts"])
        for group, n in sorted(yearly.items()):
            w.writerow([*group, n])


if __name__ == "__main__":
    main()
