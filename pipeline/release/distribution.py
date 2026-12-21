"""Assemble the 2003-2022 text pile and its outcome-free schedule."""

from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from pipeline.coverage.tables import build_calendar
from pipeline.release.classify import scope
from pipeline.release.prepare import DEST, SCAN, read_csv, write_csv

OUT = Path("data/audit/fox_2003_2022")


def build_pages():
    """Join by normalized text ID and preserve every page, including off-days."""
    pages = {r["text_id"]: r for r in read_csv(DEST / "pages.csv")}
    matches = {r["text_id"]: r for r in read_csv(DEST / "caption_pages.csv")}
    target = OUT / "dialogue.parquet"
    tmp = target.with_suffix(".part")
    source = pq.ParquetFile(SCAN / "dated_dialogue.parquet")
    result = []
    with pq.ParquetWriter(tmp, source.schema_arrow, compression="zstd") as writer:
        for batch in source.iter_batches(128):
            retained = []
            for r in batch.to_pylist():
                tid = r["text_id"]
                if tid not in pages:
                    continue
                p = pages.pop(tid)
                if p["url"] != r["url"] or int(p["words"]) != len(r["text"].split()):
                    raise ValueError(tid)
                p.pop("catalog")
                p.update(scope(p, r["text"], matches.pop(tid, {})))
                retained.append(r)
                result.append(p)
            if retained:
                writer.write_table(
                    pa.Table.from_pylist(retained, schema=source.schema_arrow)
                )
    if pages or matches:
        raise ValueError("Unmatched page or caption ID")
    tmp.replace(target)
    write_csv("pages.csv", result, OUT)
    return result


def main():
    """Recreate text and metadata tables from the audit intermediates."""
    OUT.mkdir(exist_ok=True, parents=True)
    tables = build_calendar(
        read_csv(DEST / "calendar.csv"),
        build_pages(),
        read_csv(DEST / "caption_dates.csv"),
    )
    for name, rows in tables.items():
        write_csv(name + ".csv", rows, OUT)
    for name in ("periods", "recordings", "caption_pages", "caption_dates"):
        write_csv(name + ".csv", read_csv(DEST / (name + ".csv")), OUT)


if __name__ == "__main__":
    main()
