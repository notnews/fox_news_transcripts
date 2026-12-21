"""Checks for the show-date inventory and its transcript counts."""

from datetime import date
from functools import partial
from pathlib import Path

import pytest

from fox_news_transcripts import comparisons as report_days
from fox_news_transcripts.coverage import period_index
from fox_news_transcripts.coverage import regular as lookup
from fox_news_transcripts.recordings import archival_label, local_time
from fox_news_transcripts.sources import read_csv

PERIODS = read_csv(Path("data/program_periods.csv"))
INDEX = period_index(PERIODS)
regular = partial(lookup, index=INDEX)


def test_utc_midnight_is_previous_evening():
    name = "FOXNEWS_20120810_000000_FOX_Report_With_Shepard_Smith"
    assert local_time(name).date() == date(2012, 8, 9)
    assert local_time(name).hour == 20
    assert archival_label(name) == "fox-report"
    assert archival_label(name.replace("FOX_Report", "Special_Report")) == "unmapped"


def test_duplicate_show_date_across_sources(monkeypatch):
    row = {"date": "2011-01-02", "show": "fox-report", "overnight_only": "False"}
    monkeypatch.setattr(report_days, "read_csv", lambda path: [row])
    with pytest.raises(ValueError, match="fox-report"):
        list(report_days.inventory([]))


def test_pages_are_not_dates():
    rows = [
        {"basis": "recorded", "show": "fox-news-sunday", "date": day, "web_pages": n}
        for day, n in [("2023-01-01", 4), ("2023-01-02", 0)]
    ]
    summary = report_days.summarize(rows)[0]
    assert (summary["dates"], summary["represented"], summary["pages"]) == (2, 1, 4)


def test_repeated_starts_in_hour_and_weekend():
    rows = [
        {
            "basis": "recorded",
            "show": "test",
            "date": day,
            "times_et": "18:00|18:30",
            "web_words": 300,
            "web_pages": 2,
        }
        for day in ("2023-01-01", "2023-01-02")
    ]
    result = report_days.weekday_slots(rows)
    assert len(result) == 1
    assert result[0]["dates"] == 1
    assert result[0]["mean_words"] == 150


def test_telecast_boundaries():

    assert regular("the-five", "2017-04-21") == ("regular", "17")
    assert regular("the-five", "2017-04-24") == ("regular", "21")
    assert regular("the-five", "2017-09-25") == ("regular", "17")
    assert regular("fox-report", "2013-10-07")[0] == "off_day"
    assert regular("the-kelly-file", "2017-02-21")[0] == "outside_window"
    assert regular("glenn-beck", "2011-06-30")[0] == "regular"


def test_calendar_distinguishes_schedule_from_recordings():
    from fox_news_transcripts.coverage import calendar

    source = [
        {
            "date": "2017-01-30",
            "show": "",
            "identifier": "other",
            "time_et": "17:00:00",
            "stanford": 1,
            "cc_export": 0,
            "cc_words": "",
        }
    ]
    data = {
        r["date"]: r for r in calendar(source, {}, INDEX) if r["show"] == "the-five"
    }
    assert data["2017-01-30"]["catalog"] == 0
    assert data["2017-01-30"]["slot_evidence"] == "other_label"
    assert data["2017-01-31"]["slot_evidence"] == "no_stanford_day"


def test_midnight_and_overlap():

    assert regular("fox-news-night", "2021-05-01") == ("regular", "00")
    assert regular("fox-news-night", "2021-05-03")[0] == "off_day"
    with pytest.raises(ValueError, match=PERIODS[0]["show"]):
        period_index([PERIODS[0], PERIODS[0]])
