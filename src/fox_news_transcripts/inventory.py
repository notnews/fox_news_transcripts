"""Reconcile saved caption observations without changing the website release."""

import argparse
import csv
import gzip
import hashlib
import io
import re
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile
from zoneinfo import ZoneInfo

import pyarrow.parquet as pq

from fox_news_transcripts.recordings import local_time
from fox_news_transcripts.sources import OUT, ROOT, SCAN, file_hash, read_csv, write_csv

FILES = (
    ROOT / "captions.parquet",
    ROOT / "show_sample.parquet",
    SCAN / "network_2014.csv.gz",
    *[SCAN / f"captions_{year}.csv.gz" for year in (2014, 2017, 2022, 2023)],
)
DEST = Path("data/inventory")


def observations(path):
    """Include empty extracts and errors that a text comparison would skip."""
    if path.suffix == ".parquet":
        for batch in pq.ParquetFile(path).iter_batches(
            128, columns=["identifier", "text", "error"]
        ):
            yield from batch.to_pylist()
    else:
        csv.field_size_limit(32 * 1024**2)
        with gzip.open(path, "rt", newline="") as f:
            yield from csv.DictReader(f)


def fingerprint(row):
    """Hash the original decoded string. Disclose errors without copying logs."""
    text = row["text"] or ""
    words = len(text.split())
    status = "error" if row.get("error") else "text" if words else "empty"
    digest = hashlib.sha256(text.encode()).hexdigest() if words else ""
    return status, words, digest


def index_file(path, out):
    """Checkpoint a source only after all observations have been read."""
    checksum = file_hash(path)
    dest = out / f"{path.name}.{checksum}.csv"
    if dest.exists():
        return dest
    tmp = dest.with_suffix(".part")
    with tmp.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["identifier", "source", "row_number", "status", "words", "sha256"]
        )
        for number, row in enumerate(observations(path), 1):
            key = row["identifier"]
            if not key.startswith(("FOXNEWS_", "FOXNEWSW_")):
                raise ValueError(key)
            if 2003 <= local_time(key).year <= 2022:
                writer.writerow([key, path.name, number, *fingerprint(row)])
    tmp.replace(dest)
    return dest


LACC = Path("../lacc/coverage/show_day.parquet")
ALIASES = Path("data/program_aliases.csv")
CHANGES = Path("data/schedule_changes.csv")


def names(aliases, catalog):
    """Accept only exact labels with a single program assignment per source."""
    lookup = {}
    for row in aliases:
        key = row["source"], row["label"]
        if key in lookup or not row["show"] or key[0] not in {"lacc", "archive"}:
            raise ValueError(key)
        lookup[key] = row["show"]
    for row in catalog:
        key = "archive", row["label"]
        if row["show"] and lookup.setdefault(key, row["show"]) != row["show"]:
            raise ValueError(key)
    return lookup


def schedule(calendar, changes):
    """Keep every existing date and replace hours only for sourced exceptions."""
    slots = {}
    for row in calendar:
        key = row["show"], row["date"]
        if key in slots:
            raise ValueError(key)
        slots[key] = {
            "show": key[0],
            "date": key[1],
            "period_start": row["period_start"],
            "evidence": row["evidence"],
            "expected_hours_et": row["expected_hours_et"],
            "duration_minutes": "",
            "change_source": "",
            "n_transcripts": int(row["n_transcripts"]),
        }
    for change in changes:
        matched = False
        for (show, day), slot in slots.items():
            if show == change["show"] and change["start"] <= day <= change["end"]:
                if slot["change_source"] or not change["source"]:
                    raise ValueError(change)
                slot.update(
                    expected_hours_et=change["hour_et"],
                    duration_minutes=int(change["duration_minutes"]),
                    change_source=change["source"],
                )
                matched = True
        if not matched:
            raise ValueError(change)
    return slots


def recordings(catalog, observations, lookup, slots):
    """Union by identifier before matching starts to the Eastern schedule."""
    original = {row["identifier"]: row for row in catalog}
    if len(original) != len(catalog):
        raise ValueError("Duplicate catalog identifier")
    groups = defaultdict(list)
    for row in observations:
        groups[row["identifier"]].append(row)
    for key in sorted(original.keys() | groups.keys()):
        source = original.get(key, {})
        local = local_time(key)
        day, time = local.date().isoformat(), local.strftime("%H:%M:%S")
        if source and (source["date"], source["time_et"]) != (day, time):
            raise ValueError(key)
        label = source.get("label", " ".join(key.split("_")[3:]))
        show = lookup.get(("archive", label), "")
        slot = slots.get((show, day))
        hours = slot["expected_hours_et"] if slot else ""
        items = groups[key]
        versions = {x["sha256"] for x in items if x["status"] == "text"}
        yield {
            "identifier": key,
            "date": day,
            "time_et": time,
            "label": label,
            "show": show,
            "in_release": int(bool(source)),
            "stanford": int(source.get("stanford", 0)),
            "scheduled_date": int(bool(slot)),
            "in_slot": int(time[:2] in hours.split("|")) if hours else "",
            "observations": len(items),
            "empty": sum(x["status"] == "empty" for x in items),
            "errors": sum(x["status"] == "error" for x in items),
            "versions": len(versions) if items else "",
        }


def historical(rows, lookup, slots):
    """Keep LACC label-day counts separate from accessible recording text."""
    seen = set()
    for row in rows:
        label, day = row["show"], row["day"].isoformat()
        if (label, day) in seen:
            raise ValueError((label, day))
        seen.add((label, day))
        show = lookup.get(("lacc", label), "")
        yield {
            "date": day,
            "label": label,
            "show": show,
            "scheduled_date": int((show, day) in slots),
            "with_text": row["with_text"],
            "empty": row["empty"],
        }


PACIFIC = ZoneInfo("America/Los_Angeles")
EASTERN = ZoneInfo("America/New_York")


def clock_check(local, header, top):
    """Check the named Pacific start against both original header clocks."""
    if not header or not top:
        return "missing"
    if header[:16] != local.strftime("%Y-%m-%d %H:%M") or not header.endswith(
        local.tzname()
    ):
        return "conflict"
    start = datetime.strptime(top[:14], "%Y%m%d%H%M%S").replace(tzinfo=UTC)
    observed = start.astimezone(EASTERN)
    expected = local.astimezone(EASTERN)
    if (observed.date(), observed.hour) != (expected.date(), expected.hour):
        return "conflict"
    return "same_minute" if observed.minute == expected.minute else "same_hour"


def ucla_recordings(files, parsed, lookup, slots):
    """Retain all Drive names, including months awaiting conversion."""
    expected = {row["filename"]: row["sha256"] for row in files}
    if len(expected) != len(files):
        raise ValueError("Duplicate UCLA filename")
    rows = {}
    for path in parsed:
        columns = [k for k in pq.read_schema(path).names if k != "raw_file"]
        for row in pq.read_table(path, columns=columns).to_pylist():
            name = row["source_path"]
            if name in rows or expected.get(name) != row["sha256"]:
                raise ValueError(f"Duplicate or stale UCLA recording: {name}")
            rows[name] = row
    for name, digest in sorted(expected.items()):
        r = rows.get(name, {})
        local = datetime.strptime(name[:15], "%Y-%m-%d_%H%M").replace(tzinfo=PACIFIC)
        east = local.astimezone(EASTERN)
        day = east.date().isoformat()
        label = Path(name).stem.split("_", 3)[3]
        show = lookup.get(("lacc", re.sub("[^A-Z0-9]", "", label.upper())), "")
        hours = slots.get((show, day), {}).get("expected_hours_et")
        clock = clock_check(local, r.get("local_start"), r.get("top"))
        state = "unparsed" if digest else "pending"
        if r:
            state = "text" if r["nonempty_cues"] else "empty"
        yield {
            "filename": name,
            "sha256": digest,
            "uid": r.get("uid"),
            "label": label,
            "show": show,
            "date": day,
            "time_et": east.strftime("%H:%M"),
            "local_start": r.get("local_start"),
            "top": r.get("top"),
            "clock_check": clock,
            "scheduled_date": int((show, day) in slots),
            "in_slot": int(east.strftime("%H") in hours.split("|")) if hours else "",
            "status": state,
            "duration_raw": r.get("duration_raw"),
            "nonempty_cues": r.get("nonempty_cues"),
            "unparsed_cues": r.get("unparsed_cues"),
            "decode_error": int(r["decode_error"]) if r else "",
        }


def broadcasts(slots, records, lacc, originals=()):
    """Aggregate each source independently to avoid multiplying pages or IDs."""
    by_date = defaultdict(list)
    counts = Counter()
    for row in records:
        by_date[row["show"], row["date"]].append(row)
    for row in lacc:
        counts[row["show"], row["date"]] += row["with_text"]
    ucla = defaultdict(Counter)
    for row in originals:
        if row["in_slot"] == 1:
            state = row["status"]
            if state == "text" and row["clock_check"] not in {
                "same_hour",
                "same_minute",
            }:
                state = "uncertain"
            ucla[row["show"], row["date"]][state] += 1
    for key, slot in slots.items():
        group = by_date[key]
        matches = [r for r in group if r["in_slot"] == 1]
        captions = [r for r in matches if r["versions"]]
        new_ids = sum(not r["in_release"] for r in captions)
        timed = bool(slot["expected_hours_et"])
        evidence = ucla[key]
        pending = evidence["pending"] + evidence["unparsed"]
        yield {
            **slot,
            "recordings": len(group),
            "slot_recordings": len(matches) if timed else "",
            "slot_with_text": len(captions) if timed else "",
            "slot_new_with_text": new_ids if timed else "",
            "lacc_rows_with_text": counts.get(key, ""),
            "ucla_slot_text": evidence["text"] if timed and originals else "",
            "ucla_slot_empty": evidence["empty"] if timed and originals else "",
            "ucla_slot_pending": pending if timed and originals else "",
            "ucla_slot_uncertain": evidence["uncertain"] if timed and originals else "",
        }


def gap_tables(dates, records):
    """Separate source windows from evidence about individual missing dates."""
    pending = defaultdict(list)
    for record in records:
        if record["in_slot"] == "1" and int(record["observations"]) == 0:
            pending[record["show"], record["date"]].append(record)
    windows = (
        ("2003-01-01", "2006-09-28", "neither"),
        ("2006-09-29", "2009-07-01", "ucla"),
        ("2009-07-02", "2012-02-29", "both"),
        ("2012-03-01", "2022-12-31", "archive"),
    )
    groups = defaultdict(Counter)
    targets = []
    seen = set()
    for row in dates:
        key = row["show"], row["date"]
        if key in seen:
            raise ValueError(f"Duplicate schedule key {key}")
        seen.add(key)
        for period in windows:
            if period[0] <= row["date"] <= period[1]:
                break
        else:
            raise ValueError(f"Outside release window {key}")
        counts = groups[period]
        counts["expected"] += 1
        if any(
            int(row[col] or 0)
            for col in ("n_transcripts", "slot_with_text", "ucla_slot_text")
        ):
            counts["with_text"] += 1
            continue
        counts["missing"] += 1
        if pending.get(key):
            counts["unsearched"] += 1
            targets.extend(pending[key])
        elif period[2] == "neither":
            counts["before_captions"] += 1
        elif not row["expected_hours_et"]:
            counts["unknown_hour"] += 1
        elif int(row["slot_recordings"]) or int(row["ucla_slot_empty"] or 0):
            counts["no_usable_text"] += 1
        elif int(row["recordings"]):
            counts["other_hour"] += 1
        else:
            counts["unresolved"] += 1
    columns = (
        "expected",
        "with_text",
        "missing",
        "before_captions",
        "unsearched",
        "no_usable_text",
        "unknown_hour",
        "other_hour",
        "unresolved",
    )
    summary = [
        {
            "start": start,
            "end": end,
            "caption_sources": window,
            **{name: counts[name] for name in columns},
        }
        for (start, end, window), counts in sorted(groups.items())
    ]
    return summary, targets


def anonymous_tables(originals, pairs):
    """Keep joins within the release without distributing private source identifiers."""
    ids = {r["filename"]: i for i, r in enumerate(originals, 1)}
    if len(ids) != len(originals):
        raise ValueError("Duplicate UCLA file")
    fields = [
        "label",
        "show",
        "date",
        "time_et",
        "clock_check",
        "scheduled_date",
        "in_slot",
        "status",
        "duration_raw",
        "nonempty_cues",
        "unparsed_cues",
        "decode_error",
    ]
    recordings = [
        {"ucla_row": ids[r["filename"]], **{k: r[k] for k in fields}} for r in originals
    ]
    comparisons = []
    for row in pairs:
        item = row.copy()
        item["ucla_row"] = ids[item.pop("filename")]
        prior = item.pop("prior_filename")
        item["prior_ucla_row"] = ids[prior] if prior else ""
        comparisons.append(item)
    return recordings, comparisons


def package():
    """Freeze the saved comparisons alongside the exact calendar they summarize."""
    originals = read_csv(DEST / "ucla_recordings.csv")
    pairs = read_csv(DEST / "caption_pairs.csv")
    tables = {}
    tables["ucla_recordings.csv"], tables["caption_pairs.csv"] = anonymous_tables(
        originals, pairs
    )
    extra = read_csv(DEST / "caption_pairs_2011.csv")
    baseline = {(r["identifier"], r["sha256"]): r for r in pairs}
    if any(
        not baseline[r["identifier"], r["sha256"]].items() <= r.items() for r in extra
    ):
        raise ValueError("Mismatched caption comparisons")
    tables["caption_pairs_2011.csv"] = anonymous_tables(originals, extra)[1]
    files = [
        DEST / name
        for name in (
            "broadcasts.csv",
            "gaps.csv",
            "retrieval.csv",
            "recordings.csv",
            "observations.csv",
            "lacc.csv",
            "inputs.csv",
        )
    ]
    files.extend([ALIASES, CHANGES, Path("data/transcription_metadata.csv")])
    path = DEST / "fox-inventory.zip"
    tmp = path.with_suffix(".part")
    with ZipFile(tmp, "w", compression=ZIP_DEFLATED) as archive:
        for source in files:
            archive.write(source, "inventory/" + source.name)
        for name, rows in tables.items():
            stream = io.StringIO(newline="")
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
            archive.writestr("inventory/" + name, stream.getvalue())
        guide = Path("data/README.md").read_text().split("## Transcript coverage")[0]
        archive.writestr("inventory/README.md", guide)
        sums = [
            f"{hashlib.sha256(archive.read(n)).hexdigest()}  {Path(n).name}\n"
            for n in archive.namelist()
        ]
        archive.writestr("inventory/SHA256SUMS.txt", "".join(sums))
    tmp.replace(path)


def main():
    """Build local metadata from release inputs and cached per-source indices."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gaps", action="store_true", help="Use saved inventory only")
    parser.add_argument("--package", action="store_true", help="Package saved tables")
    args = parser.parse_args()
    if args.gaps or args.package:
        dates = read_csv(DEST / "broadcasts.csv")
        records = read_csv(DEST / "recordings.csv")
        summary, targets = gap_tables(dates, records)
        write_csv("gaps.csv", summary, DEST)
        with (DEST / "retrieval.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(targets)
        if args.package:
            package()
        return
    DEST.mkdir(exist_ok=True)
    catalog = read_csv(OUT / "recordings.csv")
    lookup = names(read_csv(ALIASES), catalog)
    slots = schedule(read_csv(OUT / "coverage.csv"), read_csv(CHANGES))
    raw = pq.read_table(LACC, filters=[("channel", "=", "FOXNEWS")])
    lacc = list(historical(raw.to_pylist(), lookup, slots))
    paths = [index_file(path, DEST) for path in FILES]
    items = [row for path in paths for row in read_csv(path)]
    records = list(recordings(catalog, items, lookup, slots))
    inputs = [OUT / "recordings.csv", OUT / "coverage.csv", LACC, ALIASES, CHANGES]
    originals = []
    manifest = DEST / "ucla_files.csv"
    if manifest.exists():
        parsed = sorted((DEST / "parsed").glob("????-??/recordings.parquet"))
        if not parsed and (DEST / "ucla_recordings.csv").exists():
            raise ValueError("Restore the UCLA inputs before rebuilding the inventory")
        originals = list(ucla_recordings(read_csv(manifest), parsed, lookup, slots))
        inputs.extend([manifest, *parsed])
        write_csv("ucla_recordings.csv", originals, DEST)
    dates = list(broadcasts(slots, records, lacc, originals))
    for name, rows in [
        ("observations", items),
        ("recordings", records),
        ("lacc", lacc),
        ("broadcasts", dates),
    ]:
        write_csv(f"{name}.csv", rows, DEST)
    hashes = [{"path": str(p), "sha256": file_hash(p)} for p in inputs]
    hashes.extend(
        {"path": str(p), "sha256": cache.stem.rsplit(".", 1)[1]}
        for p, cache in zip(FILES, paths, strict=True)
    )
    write_csv("inputs.csv", hashes, DEST)


if __name__ == "__main__":
    main()
