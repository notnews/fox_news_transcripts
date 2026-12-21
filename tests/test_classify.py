"""Source labels and calendar denominators measure different quantities."""

from pipeline.release.classify import notice
from pipeline.release.summarize_archive import summarize


def test_notices():
    assert notice("This is a\npartial\ntranscript of a segment.")[0] == "partial"
    assert notice("The following is a transcribed excerpt of a show.")[0] == "excerpt"
    assert notice("This is a rush transcript from Hannity.")[0] == "rush"
    assert notice("A full transcript of an interview.")[0] == "full"
    assert notice("A transcription of a debate.")[0] == "unspecified"


def test_pages_and_dates():
    dates = [
        {
            "recorded_in_slot": "1",
            "n_transcripts": n,
        }
        for n in [4, 0]
    ]
    page = {
        "words": 200,
        "extent": "segment",
        "caption_coverage": "",
        "schedule_status": "regular",
        "explicit_excerpt": 1,
        "date_basis": "within_30_days",
    }
    result = summarize(dates, [page] * 4)
    assert result["n_transcripts"] == 4
    assert result["represented_in_slot"] == 1
    assert result["zero_page_dates"] == 1
    assert summarize(dates, [])["mean_words"] is None
