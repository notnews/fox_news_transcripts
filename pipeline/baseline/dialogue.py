"""Build a conservative analysis table and account for all retained website pages."""

import csv
import hashlib
import re
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path("data/pile")
PROMO = re.compile(
    r"^(?:•\s*)?click here to (?:watch|read|visit|see|view|listen|get)\b.{0,180}$",
    re.IGNORECASE,
)
NOTICE = re.compile(
    r"this is a rush transcript(?: from .{1,140}?)?\. this copy may not "
    r"be in its final form and may be updated\.",
    re.IGNORECASE,
)
SCHEMA = pa.schema(
    [
        ("url", pa.string()),
        ("notice_show", pa.string()),
        ("comparison", pa.string()),
        ("air_date", pa.date32()),
        ("published", pa.string()),
        ("publication_lag_days", pa.int32()),
        ("show_tag", pa.string()),
        ("evidence", pa.string()),
        ("notice", pa.string()),
        ("words", pa.int32()),
        ("text_id", pa.string()),
        ("text", pa.string()),
    ]
)


def screen(text, quality):
    """Remove complete website-only lines. Retain spoken references to websites."""
    lines = []
    for line in text.splitlines():
        if PROMO.fullmatch(line.strip()) or NOTICE.fullmatch(line.strip()):
            if lines and lines[-1].strip() == "•":
                lines.pop()
            continue
        lines.append(line)
    result = "\n".join(lines).strip()
    reasons = []
    if float(quality["repeated_fraction"]) >= 0.1:
        reasons.append("internal_repetition")
    if float(quality["overlap_fraction"] or 0) >= 0.8:
        reasons.append("cross_page_overlap")
    if "this is a rush transcript" in result.lower():
        reasons.append("embedded_notice")
    if "Copyright 2013 CQ-Roll Call" in result:
        reasons.append("copyright_footer")
    return result, reasons


def main(out=ROOT, restore=(), withhold=()):
    """Join by URL and fail if any diagnostic is missing or any source goes unused."""
    with (ROOT / "text_quality.csv").open() as f:
        flags = {r["url"]: r for r in csv.DictReader(f)}
    shows = {r["url"]: r for r in pq.read_table(ROOT / "programs.parquet").to_pylist()}
    seen = set()
    with (
        (out / "screen.csv").open("w") as f,
        pq.ParquetWriter(
            out / "dialogue.parquet", SCHEMA, compression="zstd"
        ) as writer,
    ):
        ledger = csv.writer(f)
        ledger.writerow(["url", "included", "reasons", "removed_words", "dialogue_id"])
        for b in pq.ParquetFile(ROOT / "transcripts.parquet").iter_batches(
            256, columns=SCHEMA.names[:1] + SCHEMA.names[3:]
        ):
            rows = []
            for r in b.to_pylist():
                url = r["url"]
                info = shows.pop(url)
                clean, reasons = screen(r["text"], flags.pop(url))
                if url in restore and reasons == ["cross_page_overlap"]:
                    reasons.clear()
                if url in withhold and "cross_page_overlap" not in reasons:
                    reasons.append("cross_page_overlap")
                words = clean.split()
                key = hashlib.sha256(" ".join(words).encode()).hexdigest()
                if key in seen:
                    reasons.append("duplicate_after_cleanup")
                ledger.writerow(
                    [
                        url,
                        not reasons,
                        "|".join(reasons),
                        r["words"] - len(words),
                        key if not reasons else None,
                    ]
                )
                if reasons:
                    continue
                seen.add(key)
                r.update(
                    text=clean,
                    text_id=key,
                    words=len(words),
                    notice_show=info["notice_show"],
                    comparison=info["comparison"],
                )
                rows.append(r)
            writer.write_table(pa.Table.from_pylist(rows, schema=SCHEMA))
    if flags or shows:
        raise ValueError("Unmatched diagnostics")


if __name__ == "__main__":
    main()
