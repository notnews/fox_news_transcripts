"""Sensitivity of mean page length to changes in show and slot composition."""

import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean

import pyarrow.parquet as pq

ROOT = Path("data/pile")
YEARS = (2016, 2017, 2018)


def main():
    """Compare fixed groups with fixed 2016 weights across three air years."""
    slots = defaultdict(set)
    for r in pq.read_table(ROOT / "recordings.parquet").to_pylist():
        if r["show_tag"] and r["time_eastern"] >= "06:00:00":
            slots[r["show_tag"], r["date_eastern"]].add(r["time_eastern"])
    columns = ["notice_show", "air_date", "words", "comparison", "publication_lag_days"]
    data = pq.read_table(ROOT / "dialogue.parquet", columns=columns).to_pylist()
    with (ROOT / "mix.csv").open("w") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "screen",
                "grouping",
                "minimum",
                "year",
                "groups",
                "pages",
                "observed_mean",
                "fixed_mean",
                "members",
            ]
        )
        for strict in (False, True):
            for use_time in (False, True):
                cells = defaultdict(lambda: defaultdict(list))
                for r in data:
                    day, show = r["air_date"], r["notice_show"]
                    if not day or day.year not in YEARS or not show:
                        continue
                    if strict and (
                        r["comparison"] != "agree"
                        or not -1 <= r["publication_lag_days"] <= 30
                    ):
                        continue
                    key = show
                    if use_time:
                        times = slots[show, day]
                        if len(times) != 1:
                            continue
                        key += "@" + next(iter(times))
                    cells[key][day.year].append(r["words"])
                for minimum in (0, 1, 30, 50):
                    members = sorted(
                        k
                        for k, v in cells.items()
                        if all(len(v[y]) >= minimum for y in YEARS)
                    )
                    weights = {k: len(cells[k][2016]) for k in members}
                    for y in YEARS:
                        observed = [n for k in members for n in cells[k][y]]
                        fixed = None
                        if minimum and observed:
                            fixed = sum(
                                mean(cells[k][y]) * weights[k] for k in members
                            ) / sum(weights.values())
                        if observed:
                            writer.writerow(
                                [
                                    "agreement_and_lag" if strict else "all",
                                    "show_slot" if use_time else "show",
                                    minimum,
                                    y,
                                    sum(bool(cells[k][y]) for k in members),
                                    len(observed),
                                    mean(observed),
                                    fixed,
                                    "|".join(k for k in members if cells[k][y]),
                                ]
                            )


if __name__ == "__main__":
    main()
