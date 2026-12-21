"""Apply the recovery rules to ordinary titles and audit selection independently."""

import argparse

import pyarrow as pa
import pyarrow.parquet as pq

from pipeline.recovery import (
    classify_recovery,
    combine_recovery,
    extract_recovery,
    recovery_results,
)
from pipeline.recovery.recovery_results import read_csv
from pipeline.recovery.replay_sources import archived
from pipeline.recovery.story_frame import STORIES


def main():
    """Keep the previous recovery as a frozen reference."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["parse", "resolve"])
    args = parser.parse_args()
    paths = [r["path"] for r in read_csv(STORIES / "frame.csv")]
    if args.stage == "parse":
        extract_recovery.main(STORIES, paths)
        snapshots = archived(paths)
        rows = pq.read_table(STORIES / "sources.parquet").to_pylist()
        if [row["url"] for row in rows] != paths:
            raise ValueError("Incomplete live retrieval ledger")
        combined = {r["url"]: r for r in rows}
        combined.update(snapshots)
        classified = [
            {
                **classify_recovery.classify(row),
                "retrieval": "wayback" if url in snapshots else "ordinary_story",
            }
            for url, row in combined.items()
        ]
        pq.write_table(pa.Table.from_pylist(classified), STORIES / "classified.parquet")
    else:
        originals = set(paths)
        paths.extend(
            p
            for p in pq.read_table(STORIES / "replays.parquet", columns=["url"])[
                "url"
            ].to_pylist()
            if p not in originals
        )
        recovery_results.main(STORIES, paths)
        combine_recovery.main(STORIES)


if __name__ == "__main__":
    main()
