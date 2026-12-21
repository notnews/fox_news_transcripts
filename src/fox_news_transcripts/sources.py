"""Read saved collection inputs and write local release intermediates."""

import csv
import hashlib
from pathlib import Path

ROOT = Path("data/pile")

WORK = Path("data/audit")

RECOVERY = WORK / "recovery"

STORIES = RECOVERY / "ordinary"

BROADCAST = WORK / "broadcast"

DIR = BROADCAST / "shows"

SCAN = DIR / "scan"

DEST = WORK / "release_inputs"

OUT = Path("data/fox_2003_2022")


def read_csv(path):
    """Read a keyed audit export."""
    with path.open() as f:
        return list(csv.DictReader(f))


def write_csv(name, rows, out):
    """Write a table with a header."""
    with (out / name).open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def file_hash(path):
    """Identify the exact version of a local input or output."""
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()
