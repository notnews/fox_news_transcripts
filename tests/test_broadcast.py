from collections import Counter
from datetime import date

from pipeline.coverage.extended_days import expand, usual_slot
from pipeline.history.interviews import queue, repeated
from pipeline.history.sunday import excerpt


def test_slot_conflicts_and_aliases():
    assert not usual_slot(Counter({17: 1, 18: 1}))
    assert not usual_slot(Counter({17: 1}))
    assert usual_slot(Counter({18: 2, 19: 1}))
    day = date(2010, 1, 1)
    records = [
        {
            "date_eastern": day,
            "time_eastern": "19:00:00",
            "show": "FOX Report",
            "identifier": "abc",
            "show_tag": "",
        }
    ]
    pages = [{"air_date": day, "notice_show": "special-report", "published_date": day}]
    rows = list(expand(records, Counter({(day, "fox-report"): 40}), pages))
    assert len(rows) == 1
    assert rows[0]["n_transcripts"] == 0
    assert rows[0]["stanford_recordings"] == 1


def test_undated_and_clip():
    assert queue({"matches": "passage"}) == "overlap"
    assert repeated("HOST: Hi\n(BEGIN VIDEO CLIP)\nSMITH: Hi\nSMITH: Hi") == ""
    assert (
        excerpt(
            {
                "text": "CHRIS WALLACE: Hi",
                "tag": "fox-news-sunday",
                "published": "2005-09-25",
            }
        )
        is None
    )
    assert (
        excerpt(
            {
                "text": "The following is a transcribed excerpt of "
                "FOX News Sunday, Sept. 24, 2005.\nCHRIS WALLACE, HOST: Hi",
                "tag": "fox-news-sunday",
                "published": "2005-09-25",
            }
        )
        is None
    )
