import csv
import gzip
from hashlib import sha256

import pytest

from fox_news_transcripts import compare_captions as compare


def test_alignment_survives_broken_phrases_but_respects_order_and_repeats():
    current = "The red car is here"
    counts = compare.comparison(current, "here is car red the", "THE red van is here!")
    assert counts["shared"] == 0
    assert counts["ordered_matches"] == 4
    assert counts["prior_ordered_matches"] == 1
    assert counts["archive_common"] == counts["ucla_common"] == 2
    repeated = compare.alignment("go go", None, "go")
    assert repeated["ordered_matches"] == 1
    assert repeated["prior_ordered_matches"] == ""
    assert repeated["prior_tokens"] == ""


def test_overlap_uses_unique_phrases_and_retains_missing_controls():
    text = "one two three four five six"
    counts = compare.comparison(text, "one two three four five", text.upper())
    assert counts["shared"] == 2
    assert counts["prior_shared"] == 1
    assert compare.comparison(text, None, text)["prior_shared"] == ""
    assert compare.comparison(text, text, "different")["shared"] == 0


def test_ambiguous_dates_are_not_assigned():
    sample = {
        "filename": "a",
        "show": "fox-report",
        "date": "2008-08-16",
        "clock_check": "same_hour",
        "status": "text",
        "in_slot": "1",
    }
    rows = [sample, {**sample, "filename": "b", "clock_check": "conflict"}]
    assert compare.linked(rows) == {("fox-report", "2008-08-16"): "a"}
    assert not compare.linked([*rows, {**sample, "filename": "c"}])


def test_versions_and_stale_index(tmp_path, monkeypatch):
    source = tmp_path / "sample.csv.gz"
    monkeypatch.setattr(compare, "FILES", [source])
    monkeypatch.setattr(compare, "DEST", tmp_path)
    with gzip.open(source, "wt", newline="") as stream:
        stream.write("identifier,text\na,first\na,first\na,second\n")
    with (tmp_path / "observations.csv").open("w", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(["identifier", "source", "row_number", "status", "sha256"])
        for n, body in enumerate((b"first", b"first", b"second"), 1):
            writer.writerow(["a", source.name, n, "text", sha256(body).hexdigest()])
    assert [x[2] for x in compare.versions({"a"})] == ["first", "second"]
    with gzip.open(source, "wt", newline="") as stream:
        stream.write("identifier,text\na,changed\n")
    with pytest.raises(ValueError, match="Stale"):
        list(compare.versions({"a"}))
