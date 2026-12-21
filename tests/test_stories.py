import pytest

from fox_news_transcripts import scrape as fetch_recovery
from fox_news_transcripts.classify import beck_exchange, classify
from fox_news_transcripts.comparisons import stages
from fox_news_transcripts.discover import select


def test_hash_sample_independent_of_order():
    paths = [f"/story/other-{i}" for i in range(500)]
    paths += ["/story/glenn-beck-show", "/story/hannity-interviews"]
    rows = select(paths)
    assert rows == select(paths[::-1])
    assert sum(r["random"] for r in rows) == 300
    assert sum(r["named"] for r in rows) == 1
    assert sum(r["follow_up"] for r in rows) == 1


def test_host_and_clips():
    text = (
        "GLENN BECK, HOST: Hello.\n(BEGIN VIDEO CLIP)\n"
        "PRESIDENT: Welcome.\n(END VIDEO CLIP)\nBECK: Indeed."
    )
    assert not beck_exchange(text)
    assert beck_exchange(text + "\nGUEST: Thank you.")


@pytest.mark.parametrize("footer", ["C ontent", "( Content", "<Copy: Content"])
def test_split_footer(footer):
    from datetime import date

    url = "/story/test"
    row = classify(
        {
            "url": url,
            "canonical": "https://www.foxnews.com" + url,
            "published": date(2008, 4, 11),
            "status": 200,
            "sha256": "test",
            "raw": 'This is a rush transcript of "Special Report" from April 10 2008.\n'
            + "HOST: "
            + "question " * 24
            + "\nGUEST: "
            + "answer " * 26
            + "\n"
            + footer
            + " and Programming Copyright 2008 FOX News Network",
        }
    )
    assert row["air_date"] == date(2008, 4, 10)
    assert row["text"].endswith("answer")


def test_first_source():
    assert stages(0, 0, 0, 2) == "ordinary_story"
    assert stages(0, 0, 1, 2) == "sitemap"
    assert stages(0, 0, 0, 0) == "unrepresented"


def test_stop_after_rejection(tmp_path, monkeypatch):
    import threading
    from types import SimpleNamespace

    response = SimpleNamespace(status_code=406, url="example", content=b"")
    session = SimpleNamespace(get=lambda *args, **kwargs: response)
    monkeypatch.setattr(fetch_recovery, "LOCAL", SimpleNamespace(session=session))
    monkeypatch.setattr(fetch_recovery, "RAW", tmp_path)
    monkeypatch.setattr(fetch_recovery, "PAUSED", threading.Event())
    with pytest.raises(RuntimeError, match="406"):
        fetch_recovery.fetch("/story/a")
    fetch_recovery.fetch("/story/b")
    assert fetch_recovery.read("/story/a")["status"] == 406
    assert not fetch_recovery.checkpoint("/story/b").exists()


def test_recorded_interview_is_still_an_exchange():
    from fox_news_transcripts.classify import evidence

    row = evidence(
        "GRETA VAN SUSTEREN, HOST: Welcome.\n(BEGIN VIDEOTAPE)\n"
        "VAN SUSTEREN: Good morning.\nGUEST NAME: Hello.\n"
        "VAN SUSTEREN: Thanks.\n(END VIDEOTAPE)"
    )
    assert row["status"] == "changes_with_recordings_only"
    assert row["all_changes"] == 2
    assert row["outside_changes"] == 0
    assert (
        evidence("BILL O'REILLY: Good evening.\nO'REILLY: Thanks.")["status"]
        == "no_name_change"
    )


def test_printing_variants():
    from fox_news_transcripts.classify import evidence

    assert evidence("O`REILLY: Hello.\nHUCKABEE: Good evening.")["all_changes"] == 1
    assert evidence('HANNITY: Hi.\n"TIFFANY": Hello.')["all_changes"] == 1
