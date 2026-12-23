import csv
import gzip
from datetime import date
from hashlib import sha256

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from fox_news_transcripts.inventory import (
    anonymous_tables,
    broadcasts,
    fingerprint,
    gap_tables,
    historical,
    index_file,
    names,
    recordings,
    schedule,
    ucla_recordings,
)
from fox_news_transcripts.sources import read_csv


def test_release_links_prior_week_without_original_names_or_private_ids():
    original = dict.fromkeys(
        [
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
        ],
        "",
    )
    files = [dict(original, filename=name, uid="private") for name in ("a", "b")]
    pairs = [{"filename": "b", "prior_filename": "a", "shared": 4}]
    recordings, comparisons = anonymous_tables(files, pairs)
    assert comparisons == [{"shared": 4, "ucla_row": 2, "prior_ucla_row": 1}]
    assert recordings == [dict(original, ucla_row=i) for i in (1, 2)]
    with pytest.raises(KeyError):
        anonymous_tables(files[1:], pairs)


def test_gap_counts_use_dates_but_retrieval_keeps_every_unobserved_id():
    date_row = {
        "show": "a",
        "date": "2011-10-10",
        "n_transcripts": "0",
        "expected_hours_et": "19",
        "slot_with_text": "0",
        "ucla_slot_text": "0",
        "recordings": "2",
        "slot_recordings": "2",
        "ucla_slot_empty": "0",
    }
    ids = [
        {
            "show": "a",
            "date": "2011-10-10",
            "identifier": i,
            "in_slot": "1",
            "observations": "0",
        }
        for i in ("east", "west")
    ]
    summary, targets = gap_tables([date_row], ids)
    assert targets == ids
    assert summary[0]["missing"] == summary[0]["unsearched"] == 1
    covered = dict(date_row, n_transcripts="2", ucla_slot_text="1")
    summary, targets = gap_tables([covered], ids)
    assert summary[0]["with_text"] == 1
    assert not targets
    summary, targets = gap_tables([date_row], [dict(r, observations="1") for r in ids])
    assert summary[0]["no_usable_text"] == 1
    assert not targets
    with pytest.raises(ValueError, match="Duplicate schedule"):
        gap_tables([date_row, date_row], ids)


def test_raw_text_and_errors():
    text = "  Hello\nworld!  "
    assert fingerprint({"text": text}) == (
        "text",
        2,
        sha256(text.encode()).hexdigest(),
    )
    assert fingerprint({"text": "  "}) == ("empty", 0, "")
    assert fingerprint({"text": None, "error": "timeout"}) == ("error", 0, "")
    assert fingerprint({"text": "partial", "error": "timeout"})[0] == "error"


def test_eastern_cutoff_and_multiple_observations(tmp_path):
    source = tmp_path / "sample.csv.gz"
    kept = "FOXNEWSW_20230101_040000_Test"
    with gzip.open(source, "wt", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["identifier", "text"])
        writer.writerow(["FOXNEWSW_20230101_050000_Test", "outside"])
        writer.writerow([kept, "first\nversion"])
        writer.writerow([kept, "second"])
        writer.writerow([kept, ""])
    rows = read_csv(index_file(source, tmp_path))
    assert [x["identifier"] for x in rows] == [kept] * 3
    assert [x["row_number"] for x in rows] == ["2", "3", "4"]
    assert [x["words"] for x in rows] == ["2", "1", "0"]
    assert rows[0]["sha256"] != rows[1]["sha256"]


def test_changed_extract_cannot_reuse_index(tmp_path):
    source = tmp_path / "sample.parquet"
    item = {"identifier": "FOXNEWS_20110810_200000_Test", "text": None, "error": "bad"}
    pq.write_table(pa.Table.from_pylist([item]), source)
    earlier = index_file(source, tmp_path)
    assert read_csv(earlier)[0]["status"] == "error"
    pq.write_table(
        pa.Table.from_pylist([{**item, "text": "ok", "error": None}]), source
    )
    later = index_file(source, tmp_path)
    assert earlier != later
    assert read_csv(later)[0]["status"] == "text"


def test_sources_do_not_multiply_dates():
    slots = {
        ("fox-report", "2013-06-17"): {"expected_hours_et": "19", "n_transcripts": 2},
        ("other", "2013-06-17"): {"expected_hours_et": "", "n_transcripts": 0},
    }
    key = "FOXNEWS_20130617_230000_FOX_Report"
    other = key.replace("FOXNEWS_", "FOXNEWSW_")
    catalog = [
        {
            "identifier": key,
            "label": "FOX Report",
            "show": "fox-report",
            "date": "2013-06-17",
            "time_et": "19:00:00",
            "stanford": "1",
        }
    ]
    observations = [
        {"identifier": i, "status": "text", "sha256": digest}
        for i, digest in [(key, "a"), (key, "a"), (key, "b"), (other, "c")]
    ]
    lookup = names(
        [{"source": "lacc", "label": "REPORT", "show": "fox-report"}], catalog
    )
    rows = list(recordings(catalog, observations, lookup, slots))
    assert sorted(x["versions"] for x in rows) == [1, 2]
    early = [{"day": date(2013, 6, 17), "show": "REPORT", "with_text": 3, "empty": 1}]
    lacc = list(historical(early, lookup, slots))
    first, second = broadcasts(slots, rows, lacc)
    assert first["slot_with_text"] == first["recordings"] == 2
    assert first["slot_new_with_text"] == 1
    assert first["n_transcripts"] == 2
    assert first["lacc_rows_with_text"] == 3
    assert second["slot_with_text"] == second["lacc_rows_with_text"] == ""
    assert second["recordings"] == 0


def test_change_and_out_of_slot():
    row = {
        "show": "special-report",
        "date": "2017-04-24",
        "expected_hours_et": "18",
        "period_start": "2003-01-01",
        "evidence": "proxy",
        "n_transcripts": "0",
    }
    change = {
        "show": "special-report",
        "start": "2017-04-24",
        "end": "2017-04-28",
        "hour_et": "17",
        "source": "Fox",
        "duration_minutes": "120",
    }
    slots = schedule([row], [change])
    items = [
        {
            "identifier": f"FOXNEWSW_20170424_{hour}0000_Special_Report",
            "status": status,
            "sha256": digest,
        }
        for hour, status, digest in [(21, "empty", ""), (22, "text", "b")]
    ]
    records = list(
        recordings([], items, {("archive", "Special Report"): "special-report"}, slots)
    )
    day = next(broadcasts(slots, records, []))
    assert day["recordings"] == 2
    assert day["slot_recordings"] == 1
    assert day["slot_with_text"] == 0
    assert day["duration_minutes"] == 120
    assert row["expected_hours_et"] == "18"
    with pytest.raises(ValueError, match="special-report"):
        schedule([row], [change, change])


def test_unchecked_and_unknown():
    row = {
        "identifier": "FOXNEWS_20130617_230000_Unknown",
        "label": "Unknown",
        "date": "2013-06-17",
        "time_et": "19:00:00",
        "show": "",
    }
    record = next(recordings([row], [], {}, {}))
    assert record["versions"] == record["in_slot"] == record["show"] == ""
    assert record["observations"] == 0
    with pytest.raises(ValueError, match="Duplicate"):
        list(recordings([row, row], [], {}, {}))
    with pytest.raises(ValueError, match="Unknown"):
        names([], [{**row, "show": "one"}, {**row, "show": "two"}])


def test_ucla_preserves_pending_empty_conflicts_and_rollover(tmp_path):
    files = [
        {
            "filename": f"2007-08-{day}_1700_FOX-News_The_OReilly_Factor.txt",
            "sha256": str(day),
        }
        for day in (22, 23, 24, 25)
    ]
    files[3]["sha256"] = ""
    files.append(
        {
            "filename": "2007-08-24_2200_FOX-News_The_OReilly_Factor.txt",
            "sha256": "later",
        }
    )
    parquet = tmp_path / "recordings.parquet"
    data = [
        {
            "source_path": f["filename"],
            "sha256": f["sha256"],
            "local_start": f"2007-08-{day} 17:00 PDT",
            "top": stamp,
            "nonempty_cues": count,
            "decode_error": False,
        }
        for f, day, stamp, count in zip(
            files[:3],
            (22, 23, 24),
            ("20070823000101", "20070824000002", "20070825030001"),
            (1, 0, 3),
            strict=True,
        )
    ]
    pq.write_table(pa.Table.from_pylist(data), parquet)
    slots = {
        ("oreilly-factor", f"2007-08-{day}"): {"expected_hours_et": "20"}
        for day in range(22, 26)
    }
    lookup = {("lacc", "THEOREILLYFACTOR"): "oreilly-factor"}
    rows = list(ucla_recordings(files, [parquet], lookup, slots))
    assert [r["status"] for r in rows] == [
        "text",
        "empty",
        "text",
        "unparsed",
        "pending",
    ]
    assert (rows[3]["date"], rows[3]["time_et"], rows[3]["in_slot"]) == (
        "2007-08-25",
        "01:00",
        0,
    )
    assert [r["clock_check"] for r in rows[:3]] == [
        "same_hour",
        "same_minute",
        "conflict",
    ]
    dates = list(broadcasts(slots, [], [], rows))
    assert [d["ucla_slot_text"] for d in dates] == [1, 0, 0, 0]
    assert dates[1]["ucla_slot_empty"] == 1
    assert dates[2]["ucla_slot_uncertain"] == 1
    assert dates[3]["ucla_slot_pending"] == 1
    files[0]["sha256"] = "changed"
    with pytest.raises(ValueError, match="stale"):
        list(ucla_recordings(files, [parquet], lookup, slots))
