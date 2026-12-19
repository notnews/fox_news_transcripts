"""Regression checks for show attribution independent of the Fox tag."""

from audit.caption_matches import grams
from audit.dialogue import screen
from audit.shows import identify
from audit.text_quality import windows


def test_hannity_and_colmes_is_distinct():
    assert identify("A transcript from Hannity & Colmes") == "hannity-colmes"
    assert identify('A transcript from "Hannity"') == "hannity"
    assert identify('A transcript from "Hannity" and "The Five"') is None


def test_aliases_and_unrecognized_notices():
    assert identify("A transcript of The Greg Gutfeld Show") == "the-greg-gutfeld-show"
    assert identify("A transcript of Gutfeld!") == "gutfeld"
    assert identify("A transcript of The O\u2019Reilly Factor") == "oreilly-factor"
    assert identify("A transcript of The Story with Martha MacCallum") == "the-story"
    assert identify("No mention of a show") is None
    assert identify("This transcript is from a special edition") is None


def test_matching_requires_contiguous_phrases():
    phrase = "these are five consecutive words"
    assert grams(phrase) == grams("These are five, consecutive words!")
    assert not grams(phrase) & grams("these are five unrelated consecutive words")
    assert len(list(windows("one two three four five six seven eight nine"))) == 2


def test_promotion_cleanup_and_repetition():

    flags = {"repeated_fraction": "0.01", "overlap_fraction": ""}
    text = "HOST: Click here to watch.\n•\nClick here to watch the interview!"
    assert screen(text, flags) == ("HOST: Click here to watch.", [])
    flags["overlap_fraction"] = "0.9"
    assert screen(text, flags)[1] == ["cross_page_overlap"]
