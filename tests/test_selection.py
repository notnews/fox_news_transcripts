from datetime import date

import pytest

from fox_news_transcripts.comparisons import classify, recording_days, schedule


def test_calendar():
    rows = list(schedule())
    assert len(dict(rows)) == len(rows) == 9493
    assert sum(day.year == 2003 for (day, _), _ in rows) == 1357
    assert sum(bool(info["example"]) for _, info in rows) == 4
    assert (date(2009, 1, 12), "hannity") in dict(rows)
    assert (date(2009, 1, 9), "hannity") not in dict(rows)
    assert (date(2009, 1, 9), "hannity-colmes") not in dict(rows)


def test_aliases_and_unknowns():
    row = {
        "show_tag": "x",
        "show": "First",
        "identifier": "a",
        "time_eastern": "22:00",
        "date_eastern": date(2011, 1, 3),
    }
    records = [
        row,
        dict(row, show="Second", identifier="b", time_eastern="01:00"),
        dict(row, show_tag=None, identifier="c"),
    ]
    mapped, unknown = recording_days(records)
    assert len(mapped) == len(unknown) == 1
    assert next(iter(mapped.values()))["identifiers"] == "b|a"
    with pytest.raises(ValueError, match="Repeated"):
        recording_days([row, row])


def test_absence_vs_selection():
    row = {
        "partial": True,
        "publication_lag_days": 30,
        "words": 100,
        "comparison": "agree",
        "included": True,
    }
    assert classify([], None)["status"] == "no_page"
    assert classify([], "source")["status"] == "documented_omission"
    assert (
        classify([dict(row, publication_lag_days=31)], None)["status"] == "date_review"
    )
    assert classify([dict(row, included=False)], None)["status"] == "screened_out"
    assert classify([row, row], None)["status"] == "represented"
    assert classify([row, row], None)["notice_pages"] == 2
