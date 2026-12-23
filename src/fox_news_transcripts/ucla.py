"""Recover Fox News originals from Drive ZIPs and run the sibling LACC converter."""

import argparse
import re
import shutil
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile

import pyarrow.parquet as pq

from fox_news_transcripts.inventory import DEST
from fox_news_transcripts.sources import file_hash, read_csv, write_csv

NAME = re.compile(r"\d{4}-\d{2}-\d{2}_\d{4}_FOX-News_.+\.txt")
RAW = DEST / "ucla"
CONVERTER = Path("../lacc/lacc.py")


def targets(rows):
    """Restrict extraction to unique, dated Fox cable files in the private index."""
    sizes = {}
    for row in rows:
        name = row["filename"]
        if NAME.fullmatch(name) and Path(name).name == name:
            if name in sizes:
                raise ValueError(f"Duplicate Drive filename: {name}")
            sizes[name] = int(row["bytes"])
    if not sizes:
        raise ValueError("No Fox News originals in the index")
    return sizes


def extract(archive, sizes, root):
    """Read only known members. ZIP reads check CRC before a file is installed."""
    with ZipFile(archive) as source:
        for member in source.infolist():
            name = Path(member.filename).name
            if name not in sizes or member.is_dir():
                continue
            if member.file_size != sizes[name]:
                raise ValueError(f"Drive size mismatch: {name}")
            dest = root / name[:7] / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            raw = source.read(member)
            if dest.exists():
                if dest.read_bytes() != raw:
                    raise ValueError(f"Conflicting copies: {name}")
                continue
            tmp = dest.with_suffix(".part")
            tmp.write_bytes(raw)
            tmp.replace(dest)


def reconcile(sizes, root):
    """Account for missing, zero-byte and recovered files separately."""
    for name, size in sorted(sizes.items()):
        path = root / name[:7] / name
        if path.exists() and path.stat().st_size != size:
            raise ValueError(f"Local size mismatch: {name}")
        digest = file_hash(path) if path.exists() else ""
        saved = path.with_suffix(".sha256")
        if saved.exists() and digest != saved.read_text().strip():
            raise ValueError(f"Drive checksum mismatch: {name}")
        yield {"filename": name, "bytes": size, "sha256": digest}


def convert(rows):
    """Checkpoint complete months and check their raw hashes on every resume."""
    months = defaultdict(dict)
    for row in rows:
        name = row["filename"]
        months[name[:7]][name] = row["sha256"]
    for month, expected in months.items():
        if not all(expected.values()):
            continue
        folder = DEST / "parsed" / month
        if not folder.exists():
            if shutil.disk_usage(DEST).free < 2 * 1024**3:
                raise OSError("Less than 2 GiB available for caption processing")
            subprocess.run(  # noqa: S603
                [sys.executable, CONVERTER, RAW / month, folder], check=True
            )
        table = pq.read_table(
            folder / "recordings.parquet", columns=["source_path", "sha256"]
        )
        found = {r["source_path"]: r["sha256"] for r in table.to_pylist()}
        if table.num_rows != len(expected) or found != expected:
            raise ValueError(f"Parsed source mismatch: {month}")


def main():
    """Allow split downloads to arrive separately without claiming completion."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archives", nargs="*", type=Path)
    args = parser.parse_args()
    sizes = targets(read_csv(DEST / "drive_files.csv"))
    for archive in args.archives:
        extract(archive, sizes, RAW)
    rows = list(reconcile(sizes, RAW))
    write_csv("ucla_files.csv", rows, DEST)
    convert(rows)
    missing = sum(not row["sha256"] for row in rows)
    if missing:
        raise SystemExit(f"Missing {missing} of {len(rows)} expected Drive files")


if __name__ == "__main__":
    main()
