import pytest

from fox_news_transcripts.credits import credit, metadata


def test_stale_rights_and_repeated_notice():
    text = "Transcription Copyright 2008 ASC LLC ... and Voxant Inc.'s copyrights."
    assert credit(text + " " + text) == ("ASC LLC", "transcription_copyright")


def test_generic_copyright():
    assert credit("Copyright 2021 VIQ Media Transcription, Inc.") == (
        "VIQ Media Transcription",
        "copyright_only",
    )
    assert credit("According to CQ-Roll Call. Copyright 2012 Fox News") == (
        "",
        "unmatched",
    )


def test_accuracy_and_variant():
    assert credit(
        "Copyright 2006 Voxant, Inc., which takes sole responsibility "
        "for the accuracy of the transcription."
    ) == ("Voxant", "accuracy_statement")
    assert credit("Transcription Copyright\n2005 FDCH e—Media, Inc.")[0] == (
        "FDCH e-Media"
    )


def test_conflict():
    with pytest.raises(ValueError, match="Conflicting"):
        credit("Copyright 2010 CQ-Roll Call. Copyright 2010 Roll Call.")


def test_release_keys_and_edit_disclosure():
    page = {
        "text_id": "abc",
        "notice_label": "partial",
        "notice_opening": "Edited for clarity",
    }
    item = (page, "Copyright 2010 Roll Call, Inc.")
    assert metadata([page], [item])[0]["edited_for_clarity"] == 1
    with pytest.raises(ValueError, match="repeated"):
        metadata([page], [item, item])
    with pytest.raises(ValueError, match="differ"):
        metadata([page], [])
