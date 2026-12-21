"""Guard against false matches and changes in the observation window."""

from fox_news_transcripts.captions import check, metadata
from fox_news_transcripts.classify import notice_info
from fox_news_transcripts.comparisons import changes


def test_named_program_not_passing_reference():
    assert (
        notice_info(
            'This is a rush transcript from "The First 100 Days," March 1, 2017.'
        )[0]
        == "the-first-100-days"
    )
    assert (
        notice_info(
            "This is a rush transcript from a discussion about the first 100 days."
        )[0]
        is None
    )


def test_local_day_and_year():
    assert metadata("Copyright 2010", '"uploadDate":"2010-01-09T01:00:00Z"') == (
        "2010-01-08",
        "2010",
    )


def test_independent_dates():
    row = {
        "show": "special-report",
        "published": "2012-04-05",
        "air_date": "2010-01-08",
        "overlaps": "",
        "phrases": 1000,
        "same": 300,
        "other": 11,
        "upload": "",
        "copyright": "2010",
    }
    assert check(row) == "caption_supported"
    assert check({**row, "other": 300}) == "nearby_review"
    assert check({**row, "overlaps": "/story/alias"}) == "overlap"
    assert check({**row, "other": None}) == "year_only"


def test_compare_only_observed_common_slots():
    def group(year, hour):
        return [
            {
                "date": f"{year}-01-{day:02}",
                "expected_hours_et": hour,
                "web_pages": "1",
                "web_words": "100",
                "catalog": "1",
                "recorded_in_slot": "1",
            }
            for day in range(1, 12)
        ]

    prior = group(2016, "17")
    current = group(2017, "21")
    assert not list(changes({("a", 2016): prior, ("a", 2017): current}))
    panel = {("a", 2016): prior, ("a", 2017): group(2017, "17")}
    assert next(changes(panel))["length_ratio"] == 1
