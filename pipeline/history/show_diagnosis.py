"""Disentangle missing sources, screening, reruns and conflicting notices."""

import json
import re
import sys
from collections import Counter, defaultdict
from datetime import date
from statistics import mean, median

import pyarrow as pa
import pyarrow.parquet as pq

from pipeline.coverage.selection import file_hash
from pipeline.recovery import classify_recovery, extract_recovery
from pipeline.recovery.recovery_results import read_csv, resolve, write_csv
from pipeline.recovery.show_search import DIR, OUT, paths
from pipeline.recovery.story_frame import STORIES

KELLY = "the-kelly-file"
REPORT = "fox-report"


def core(row):
    """Use common start hours as sensitivity checks, without inferring premieres."""
    hours = {t[:2] for t in row["times_et"].split("|") if t}
    weekday = date.fromisoformat(row["date"]).weekday()
    if row["show"] == REPORT:
        return bool(int(row["vanderbilt_segments"]) or hours & {"18", "19"})
    if row["show"] == "fox-news-watch":
        return weekday == 5 and bool(hours & {"14", "15"})
    return weekday < 5 and ("21" if row["show"] == KELLY else "17") in hours


def parse():
    """Require a complete fetch frame before the duplicate pass."""
    keys = paths()
    extract_recovery.main(DIR, keys)
    if (
        pq.read_table(DIR / "sources.parquet", columns=["url"])["url"].to_pylist()
        != keys
    ):
        raise ValueError("Missing Fox responses")
    classify_recovery.main(DIR)
    table = pq.read_table(DIR / "classified.parquet")
    known = {
        r["url"]: r["text_id"]
        for r in pq.read_table(
            OUT / "analysis.parquet", columns=["url", "text_id"]
        ).to_pylist()
    }
    mask = []
    for r in table.select(["url", "text_id"]).to_pylist():
        if r["url"] in known and known[r["url"]] != r["text_id"]:
            raise ValueError("Changed text at a previously recovered URL")
        mask.append(r["url"] not in known)
    pq.write_table(table.filter(pa.array(mask)), DIR / "novel.parquet")


def conflicts():
    """Report the actual speakers for all prior Kelly notices."""
    records = []
    for batch in pq.ParquetFile(OUT / "analysis.parquet").iter_batches(128):
        for r in batch.to_pylist():
            if r["notice_show"] != KELLY:
                continue
            text = r["text"]
            if r["comparison"] == "conflict" and "NEIL CAVUTO, HOST:" in text[:600]:
                status = "cavuto_conflict"
            elif r["comparison"] == "conflict" and text.startswith(
                "SEAN HANNITY, HOST:"
            ):
                status = "hannity_conflict"
            elif text.startswith("MEGYN KELLY, HOST") and "KELLY FILE" in text[:100]:
                status = "supported"
            else:
                raise ValueError(r["url"])
            records.append(
                {
                    "url": r["url"],
                    "air_date": r["air_date"],
                    "status": status,
                    "opening": text[:550],
                    "closing": text[-140:],
                }
            )
    write_csv("old_kelly.csv", records, DIR)
    return {str(r["air_date"]) for r in records if r["status"] != "supported"}


def supported(text):
    """Require an opening Kelly host credit or a guest host naming the show."""
    intro = text.upper()[:2400]
    if re.search(r"(?m)^(NEIL CAVUTO|SEAN HANNITY), HOST:", intro):
        return False
    return bool(
        re.search(r"(?m)^MEGYN KELLY, (?:FOX (?:NEWS )?)?(?:HOST|ANCHOR)\b", intro)
        or ("GUEST HOST" in intro and "KELLY FILE" in intro)
    )


def assess():
    """Check page identity and named program in addition to the retrieval tag."""
    pages = pq.read_table(DIR / "classified.parquet").to_pylist()
    if [r["url"] for r in pages] != paths():
        raise ValueError("Check retrieval frame")
    base = pq.read_table(OUT / "analysis.parquet", columns=["url", "text_id"])
    old = set(base["text_id"].to_pylist())
    prior = set(base["url"].to_pylist())
    links = defaultdict(list)
    for r in read_csv(DIR / "pairs.csv"):
        if r["kind"] in {"normalized_copy", "contained", "near_copy"}:
            links[r["url_a"]].append(r["url_b"])
            links[r["url_b"]].append(r["url_a"])
    results = resolve(pages, links, old)
    kept = []
    ledger = []
    for r in pages:
        url = r["url"]
        if url in prior:
            decision, parent = "already_present", ""
        else:
            decision, parent = results.get(url, (r["state"], ""))
        if decision == "retain":
            if r["notice_show"] != KELLY or not supported(r["text"]):
                decision = "program_review"
            elif r["text_id"] in old:
                raise ValueError(url)
            else:
                kept.append(r)
                old.add(r["text_id"])
        ledger.append(
            {
                "url": url,
                "decision": decision,
                "parent": parent,
                "show": r["notice_show"],
                "air_date": r["air_date"],
                "published": r["published"],
                "words": r["words"],
                "notice": r["prefix"][:190],
                "opening": r["text"][:200],
                "matches": "|".join(links[url]),
            }
        )
    write_csv("decisions.csv", ledger, DIR)
    pq.write_table(
        pa.Table.from_pylist(kept, schema=pq.read_schema(DIR / "classified.parquet")),
        DIR / "supplement.parquet",
    )
    return Counter(str(r["air_date"]) for r in kept)


def coverage(added, disputed, prefix=""):
    """Retain all catalog dates and separate earlier screening exclusions."""
    previous = defaultdict(Counter)
    for folder in (STORIES.parent, STORIES):
        for r in read_csv(folder / "decisions.csv"):
            if r["show"] in {"glenn-beck", "fox-news-watch"}:
                previous[r["show"], r["air_date"]][r["decision"]] += 1
    rows = read_csv(OUT / "additional_days.csv")
    groups = defaultdict(Counter)
    for row in rows:
        show, day = row["show"], row["date"]
        labels = previous[show, day]
        n = int(row["n_transcripts"])
        if show in {"glenn-beck", "fox-news-watch"} and labels["retain"] != n:
            raise ValueError(day)
        conflict = int(show == KELLY and day in disputed)
        extra = added[day] if show == KELLY else 0
        corrected = n - conflict + extra
        if corrected < 0:
            raise ValueError(day)
        if show == REPORT:
            status = "unmeasured"
        elif corrected:
            status = "matched"
        elif labels["host_or_clips"]:
            status = "host_or_clips"
        elif labels["boundary_review"]:
            status = "boundary_review"
        else:
            status = "no_qualifying_page"
        row.update(
            common_slot=int(core(row)),
            conflict=conflict,
            new_pages=extra,
            reviewed_pages="" if show == REPORT else corrected,
            host_or_clips=labels["host_or_clips"],
            boundary_review=labels["boundary_review"],
            status=status,
        )
        for scope in ["all", "common"] if core(row) else ["all"]:
            for year in ("all", day[:4]):
                group = groups[show, year, scope]
                group["dates"] += 1
                group["previous"] += int(n > 0)
                group["disputed"] += conflict
                group[status] += 1
    write_csv(prefix + "dates.csv", rows, DIR)
    summary = []
    for (show, year, scope), c in sorted(groups.items()):
        summary.append(
            {
                "show": show,
                "year": year,
                "scope": scope,
                "dates": c["dates"],
                "previous": c["previous"],
                "disputed": c["disputed"],
                "matched": "" if show == REPORT else c["matched"],
                "host_or_clips": c["host_or_clips"],
                "boundary": c["boundary_review"],
                "absent": c["no_qualifying_page"],
                "unmeasured": c["unmeasured"],
            }
        )
    write_csv(prefix + "summary.csv", summary, DIR)


def passes(shared, size, runner_up):
    """Require substantial phrase overlap and separation from alternatives."""
    return (
        shared >= 100 and shared * 5 >= size and (shared - runner_up) * 100 >= 15 * size
    )


def lengths():
    """Compare new pages before and after screening by notice month."""
    groups = defaultdict(list)
    for r in read_csv(DIR / "decisions.csv"):
        if (
            r["show"] != KELLY
            or not r["air_date"]
            or r["decision"] == "already_present"
        ):
            continue
        for stage in (
            ["notice", "retained"] if r["decision"] == "retain" else ["notice"]
        ):
            groups[r["air_date"][:7], stage].append(int(r["words"]))
    rows = []
    for (month, stage), words in sorted(groups.items()):
        rows.append(
            {
                "air_month": month,
                "stage": stage,
                "pages": len(words),
                "mean_words": mean(words),
                "median_words": median(words),
                "at_least_5000": sum(n >= 5000 for n in words),
            }
        )
    write_csv("kelly_month.csv", rows, DIR)


def manifest():
    """Fingerprint the web inputs, reference and reviewed outputs."""
    files = [
        OUT / "analysis.parquet",
        OUT / "additional_days.csv",
        STORIES / "decisions.csv",
        STORIES.parent / "decisions.csv",
    ]
    files.extend(
        DIR / name
        for name in (
            "queries.csv",
            "sources.parquet",
            "classified.parquet",
            "pairs.csv",
            "old_kelly.csv",
            "decisions.csv",
            "dates.csv",
            "summary.csv",
            "kelly_month.csv",
            "supplement.parquet",
        )
    )
    (DIR / "hashes.json").write_text(
        json.dumps({str(f): file_hash(f) for f in files}, indent=2) + "\n"
    )


def main():
    """Leave the prior analysis file and release untouched."""
    if sys.argv[1] == "parse":
        parse()
    elif sys.argv[1] == "resolve":
        coverage(assess(), conflicts())
        lengths()
        manifest()
    else:
        raise ValueError(sys.argv[1])


if __name__ == "__main__":
    main()
