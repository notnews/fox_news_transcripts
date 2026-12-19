"""Compare each candidate page with actual captions and other dates of that show."""

import csv
import re
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import pyarrow.parquet as pq

ROOT = Path("data/pile")


def grams(text):
    """Five-word phrases ignore punctuation, case and line breaks."""
    tokens = re.findall("[a-z0-9]+", text.lower())
    return set(zip(*(tokens[i:] for i in range(5)), strict=False))


def schedule():
    """Check the collection against the complete Stanford list."""
    records = {
        r["identifier"]: r
        for r in pq.read_table(ROOT / "recordings.parquet").to_pylist()
    }
    expected = {
        key
        for key, r in records.items()
        if r["show"] == "The Five"
        and r["date_eastern"].weekday() < 5
        and (
            r["time_eastern"] == "17:00:00"
            or (r["date_eastern"].year == 2017 and r["time_eastern"] == "21:00:00")
        )
    }
    caps = {}
    for name in ["captions", "show_sample"]:
        rows = pq.read_table(ROOT / f"{name}.parquet").to_pylist()
        if name == "captions" and {r["identifier"] for r in rows} != expected:
            raise ValueError("Incomplete collection schedule")
        for r in rows:
            key = r["identifier"]
            rec = records[key]
            if (
                key in caps
                or rec["date_eastern"] != r["date"]
                or len(r["text"].split()) != r["words"]
                or bool(r["words"]) == bool(r["error"])
            ):
                raise ValueError(key)
            r.update(show=rec["show_tag"], time=rec["time_eastern"])
            caps[key] = r
    return caps


def main():
    """Never use tag agreement or page length to select the winning match."""
    caps = schedule()
    by_show = defaultdict(list)
    pages = defaultdict(list)
    for r in pq.read_table(ROOT / "programs.parquet").to_pylist():
        for key in r["recording_ids"]:
            if key in caps:
                if (r["notice_show"], r["air_date"]) != (
                    caps[key]["show"],
                    caps[key]["date"],
                ):
                    raise ValueError(key)
                pages[key].append(r["url"])
    urls = {u for group in pages.values() for u in group}
    web = {}
    for b in pq.ParquetFile(ROOT / "transcripts.parquet").iter_batches(
        128, columns=["url", "text"]
    ):
        for r in b.to_pylist():
            if r["url"] in urls:
                web[r["url"]] = r["text"]
    for key, r in caps.items():
        if r["words"]:
            by_show[r["show"]].append(key)

    @lru_cache(maxsize=12)
    def phrases(key):
        return grams(caps[key]["text"])

    with (
        (ROOT / "caption_dates.csv").open("w") as f,
        (ROOT / "caption_pairs.csv").open("w") as g,
    ):
        dates = csv.writer(f)
        pairs = csv.writer(g)
        dates.writerow(
            [
                "date",
                "identifier",
                "notice_show",
                "time_eastern",
                "words",
                "error",
                "matches",
                "urls",
            ]
        )
        pairs.writerow(
            [
                "air_date",
                "identifier",
                "notice_show",
                "url",
                "web_phrases",
                "same_day",
                "control_id",
                "control",
            ]
        )
        for key, r in sorted(
            caps.items(), key=lambda t: (t[1]["show"], t[1]["date"], t[0])
        ):
            day = r["date"]
            show = r["show"]
            dates.writerow(
                [
                    day,
                    key,
                    show,
                    r["time"],
                    r["words"],
                    r["error"],
                    len(pages[key]),
                    "|".join(sorted(pages[key])),
                ]
            )
            if not r["words"] or not pages[key]:
                continue
            # Compare to the nearest four different dates in the same program.
            others = {}
            for k in sorted(
                by_show[show], key=lambda k: (abs(caps[k]["date"] - day), k)
            ):
                d = caps[k]["date"]
                if d != day:
                    others.setdefault(d, k)
                if len(others) == 4:
                    break
            for url in sorted(pages[key]):
                tokens = grams(web[url])
                hits = len(tokens & phrases(key))
                score, control = max(
                    ((len(tokens & phrases(k)), k) for k in others.values()),
                    default=(None, None),
                )
                pairs.writerow([day, key, show, url, len(tokens), hits, control, score])


if __name__ == "__main__":
    main()
