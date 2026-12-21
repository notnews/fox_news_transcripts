"""Build a local analysis table from the caption review and historical recovery."""

import csv
import json
from collections import Counter
from datetime import date

import pyarrow as pa
import pyarrow.parquet as pq

from pipeline.baseline.pile import digest
from pipeline.coverage.selection import ROOT, file_hash
from pipeline.duplicates.resolve_duplicates import OUT as DUPLICATES
from pipeline.recovery.recovery import OUT
from pipeline.recovery.search_markers import strip_markers

SCHEMA = pa.schema(
    [
        ("url", pa.string()),
        ("source", pa.string()),
        ("notice_show", pa.string()),
        ("air_date", pa.date32()),
        ("published_date", pa.date32()),
        ("comparison", pa.string()),
        ("search_markers", pa.int32()),
        ("words", pa.int32()),
        ("text_id", pa.string()),
        ("text", pa.string()),
    ]
)


def main(out=OUT):
    """Retain all origins and fail on duplicate content or duplicate URLs."""
    with (ROOT / "screen.csv").open() as f:
        baseline = {r["url"] for r in csv.DictReader(f) if r["included"] == "True"}
    seen = set()
    ids = set()
    counts = Counter()
    monthly = Counter()
    words = Counter()
    paths = [DUPLICATES / "dialogue.parquet", OUT / "recovered.parquet"]
    if out != OUT:
        paths.append(out / "recovered.parquet")
    tmp = out / "analysis.parquet.part"
    with pq.ParquetWriter(tmp, SCHEMA, compression="zstd") as w:
        for path in paths:
            for batch in pq.ParquetFile(path).iter_batches(128):
                rows = []
                for row in batch.to_pylist():
                    url = row["url"]
                    if path == paths[1]:
                        source = "sitemap"
                    elif path != paths[0]:
                        source = row["retrieval"]
                    elif url in baseline:
                        source = "v3.1"
                    else:
                        source = "caption_restored"
                    text, n = strip_markers(row["text"])
                    key = digest(text) if n else row["text_id"]
                    if url in seen or key in ids or not text:
                        raise ValueError(url)
                    seen.add(url)
                    ids.add(key)
                    published = date.fromisoformat(str(row["published"])[:10])
                    row.update(
                        source=source,
                        published_date=published,
                        search_markers=n + row.get("search_markers", 0),
                        words=len(text.split()),
                        text=text,
                        text_id=key,
                    )
                    rows.append(row)
                    counts[source] += 1
                    group = (
                        published.strftime("%Y-%m"),
                        row["notice_show"] or "",
                        source,
                    )
                    monthly[group] += 1
                    words[group] += row["words"]
                w.write_table(pa.Table.from_pylist(rows, schema=SCHEMA))
    if baseline - seen:
        raise ValueError("Missing published URLs")
    final = out / "analysis.parquet"
    tmp.replace(final)
    summary = out / "publication_month.csv"
    with summary.open("w") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["month", "notice_show", "source", "n_transcripts", "words", "mean_words"]
        )
        for group, n in sorted(monthly.items()):
            writer.writerow([*group, n, words[group], words[group] / n])
    report = {
        "rows": counts,
        "words": sum(words.values()),
        "sha256": {
            str(p): file_hash(p) for p in [*paths, ROOT / "screen.csv", final, summary]
        },
    }
    (out / "analysis.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
