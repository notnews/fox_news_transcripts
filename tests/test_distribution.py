"""Failure cases for matching, speech extent and denominator validation."""

import pytest

from pipeline.release.classify import scope
from pipeline.release.extent import blocks, evidence
from pipeline.release.summarize_archive import summarize
from pipeline.release.verify_distribution import opportunities


def test_competing_date_withholds_extent():
    pieces = [set(range(i * 120, (i + 1) * 120)) for i in range(20)]
    phrases = pieces[5] | pieces[6]
    result = evidence(phrases, pieces, [set()] * 20)
    assert result["caption_coverage"] == 0.1
    assert result["blocks"] == "00000110000000000000"
    assert evidence(phrases, pieces, pieces)["caption_coverage"] is None
    assert evidence(phrases, [set()] * 20, [set()] * 20)["match"] == "weak"
    assert blocks("the and a to " * 1000) is None


def test_rush_is_not_a_length_label():
    p = {"notice_opening": "A rush transcript", "explicit_excerpt": "0"}
    text = "Good evening. " + "words " * 5000 + "Good night."
    assert scope(p, text, {})["extent"] == "unknown"
    match = {"blocks": "1" * 20, "caption_words": "7000", "caption_coverage": "1"}
    assert scope(p, text, match)["extent"] == "substantially_complete"
    assert scope({**p, "explicit_excerpt": "1"}, text, match)["extent"] == "segment"
    interview = {**p, "notice_opening": "Full transcript of an interview."}
    assert scope(interview, text, match)["extent"] == "interview"


def test_schedule_is_independent_of_web_and_catalog():
    p = {"show": "sample", "start": "2021-01-01", "end": "2021-01-04", "days": "wd"}
    assert opportunities([p]) == {("sample", "2021-01-01"), ("sample", "2021-01-04")}
    with pytest.raises(ValueError, match="sample"):
        opportunities([p, p])
    days = [{"recorded_in_slot": "0", "n_transcripts": "0"}]
    summary = summarize(days, [])
    assert summary["zero_page_dates"] == 1
    assert summary["recorded_in_slot"] == 0
    assert summary["mean_words"] is None
