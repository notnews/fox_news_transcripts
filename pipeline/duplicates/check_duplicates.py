"""Regression checks on known Fox overlaps outside and inside the inclusive pile."""

import json
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import pyarrow as pa
import pyarrow.parquet as pq

from pipeline.duplicates.duplicates import retrieve, tokens, verify
from pipeline.duplicates.resolve_duplicates import OUT, ROOT, read


def main():
    """Check retrieval on removed pages, old flags and original retained text IDs."""
    removed = pq.read_table(
        ROOT / "additional.parquet",
        columns=["url", "text", "parent", "decision"],
        filters=[("decision", "in", ["identical", "overlap"])],
    ).to_pylist()
    docs = {r["url"]: r["text"] for r in removed}
    parents = {r["parent"] for r in removed}
    for batch in pq.ParquetFile(ROOT / "transcripts.parquet").iter_batches(
        128, columns=["url", "text"]
    ):
        for r in batch.to_pylist():
            if len(docs) < len(removed) + 1000 or r["url"] in parents:
                docs[r["url"]] = r["text"]
    with TemporaryDirectory(dir=OUT) as tmp:
        path = Path(tmp) / "sample.parquet"
        pq.write_table(pa.table({"url": list(docs), "text": list(docs.values())}), path)
        hits = {frozenset([a, b]) for a, b, _ in retrieve(path)}
    checks = Counter()
    for row in removed:
        a, b = row["url"], row["parent"]
        if frozenset([a, b]) not in hits:
            raise ValueError(f"Missed prior exclusion {a}")
        kind = verify(tokens(docs[a]), tokens(docs[b]))[0][0]
        checks[row["decision"] + "_" + kind] += 1
    old = {
        frozenset([r["url"], r["overlap_url"]])
        for r in read(ROOT / "text_quality.csv")
        if r["overlap_url"]
    }
    new = {
        frozenset([r["url_a"], r["url_b"]])
        for r in read(OUT / "pairs.csv")
        if r["kind"] != "weak"
    }
    if old - new:
        raise ValueError("Lost earlier overlap pairs")

    def index(folder):
        rows = pq.read_table(folder / "dialogue.parquet", columns=["url", "text_id"])
        return {r["url"]: r["text_id"] for r in rows.to_pylist()}

    before, after = index(ROOT), index(OUT)
    if not before.items() <= after.items():
        raise ValueError("Inspect changes to previously retained text")
    report = {
        "sample": len(docs),
        "prior_exclusions": checks,
        "previous_pairs": len(old),
        "restored": sorted(after.keys() - before.keys()),
    }
    (OUT / "regression.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
