"""Reconcile V3.1 text, dates and dispositions against the released V3.0 files."""

import csv
from pathlib import Path

import pyarrow.parquet as pq


def pages(folder, tables):
    """Use the web URL as a key across both releases."""
    cols = [
        "url",
        "release",
        "source_sha256",
        "text_id",
        "decision",
        "air_date",
        "words",
    ]
    result = {}
    for name in tables:
        for row in pq.read_table(folder / f"{name}.parquet", columns=cols).to_pylist():
            key = row.pop("url")
            if key in result:
                raise ValueError(key)
            result[key] = row
    return result


def main():
    """Fail on lost sources, unexplained edits or replacements of known dates."""
    root = Path("data/pile")
    old = pages(Path("data/v3.0"), ["transcripts", "additional"])
    new = pages(root, ["transcripts", "additional", "recaps"])
    if old.keys() != new.keys() or len(new) != 46722:
        raise ValueError("The candidate URL population changed")
    fields = ["decision", "air_date", "words", "text_id"]
    changes = []
    for url, prior in sorted(old.items()):
        row = new[url]
        if row == prior:
            continue
        if any(row[k] != prior[k] for k in ["release", "source_sha256"]):
            raise ValueError(url)
        if prior["air_date"] and row["air_date"] != prior["air_date"]:
            raise ValueError(url)
        if prior["decision"] == "dialogue" and row["text_id"] != prior["text_id"]:
            raise ValueError(url)
        changes.append([url] + [r[k] for k in fields for r in (prior, row)])
    with (root / "changes.csv").open("w") as file:
        writer = csv.writer(file)
        writer.writerow(["url"] + [k + "_" + v for k in fields for v in ("30", "31")])
        writer.writerows(changes)


if __name__ == "__main__":
    main()
