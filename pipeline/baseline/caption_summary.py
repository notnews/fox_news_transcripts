"""Show the match evidence by program and flag weak pairs for inspection."""

import csv
from collections import defaultdict
from pathlib import Path
from statistics import median

import pyarrow.parquet as pq

ROOT = Path("data/pile")


def main():
    """Use one page-recording pair per comparison. Keep ties and missing controls."""
    pages = {r["url"]: r for r in pq.read_table(ROOT / "programs.parquet").to_pylist()}
    stats = defaultdict(list)
    with (ROOT / "caption_dates.csv").open() as f:
        targets = {r["identifier"]: r for r in csv.DictReader(f)}
    expected = {
        (key, url)
        for key, r in targets.items()
        if int(r["words"]) > 0
        for url in r["urls"].split("|")
        if url
    }
    with (ROOT / "caption_pairs.csv").open() as f:
        for r in csv.DictReader(f):
            key = r["identifier"]
            url = r["url"]
            expected.remove((key, url))
            show = r["notice_show"]
            hit = int(r["same_day"])
            size = int(r["web_phrases"])
            control = None
            if r["control_id"]:
                alt = targets[r["control_id"]]
                if alt["date"] == r["air_date"] or alt["notice_show"] != show:
                    raise ValueError(key)
                control = int(r["control"])
            if not 0 <= hit <= size or (
                control is not None and not 0 <= control <= size
            ):
                raise ValueError(url)
            wins = control is not None and hit > control
            values = (hit / size, wins, control is None)
            stats[show, "all"].append(values)
            stats[show, pages[url]["comparison"]].append(values)
    if expected:
        raise ValueError("Missing caption comparisons")
    with (ROOT / "caption_summary.csv").open("w") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "notice_show",
                "comparison",
                "pairs",
                "no_control",
                "same_day_wins",
                "wins_at_least_10_percent",
                "median_fraction",
            ]
        )
        for k, group in sorted(stats.items()):
            writer.writerow(
                [
                    *k,
                    len(group),
                    sum(m for _, _, m in group),
                    sum(w for _, w, _ in group),
                    sum(w and frac >= 0.1 for frac, w, _ in group),
                    median(frac for frac, _, _ in group),
                ]
            )


if __name__ == "__main__":
    main()
