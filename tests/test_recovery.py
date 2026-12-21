import csv
import gzip

from pipeline.recovery import recovery


def test_discovery_and_pilot(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(recovery, "OUT", tmp_path)
    monkeypatch.setattr(recovery, "PAGES", [204, 205])
    (tmp_path / "data/pile").mkdir(parents=True)
    with gzip.open("data/pile/manifest.csv.gz", "wt") as f:
        f.write("url\n/transcript/transcript-example\n")
    sources = [
        "/story/transcript-example",
        "/story/transcript-new",
        "/story/a-heated-debate",
        "/video/excluded",
    ]
    for page in recovery.PAGES:
        (tmp_path / f"{page}.xml").write_text(
            "".join(f"<loc>https://www.foxnews.com{path}</loc>" for path in sources)
        )
    recovery.inventory()
    with (tmp_path / "inventory.csv").open() as f:
        rows = {row["path"]: row for row in csv.DictReader(f)}
    assert len(rows) == 3
    assert rows[sources[0]]["known_slug"] == "True"
    assert rows[sources[0]]["known_url"] == "False"
    assert rows[sources[1]]["pages"] == "204|205"
    assert rows[sources[2]]["control"] == "True"
    assert recovery.pilot() == [sources[1]]
    recovery.inspect()
    with (tmp_path / "pilot.csv").open() as f:
        assert next(csv.DictReader(f))["kind"] == "missing"


def test_historical_layout():
    from pipeline.recovery.classify_recovery import classify
    from pipeline.recovery.extract_recovery import parse

    url = "/story/example"
    html = """
    <link rel="canonical" href="https://www.foxnews.com/story/example">
    <time datetime="2003-09-15T06:00:00-04:00"></time>
    <div class="article-body">
    <p>The following is a transcribed excerpt from FOX News Sunday, Sept. 14, 2003.</p>
    <p>A question before we begin.</p>
    <p>TONY SNOW, HOST: What do you think about this event in Washington today?</p>
    <p>GUEST: It is a good day for us and for everyone who worked on the project.</p>
    <p>SNOW: I thank you for joining us and hope to see you soon.</p>
    <p>Click here to order the complete transcript.</p>
    </div>
    """
    row = dict(parse(html), sha256="example")
    item = classify(dict(row, url=url, status=200))
    assert item["state"] == "candidate"
    assert item["publication_lag_days"] == 1
    assert item["notice_show"] == "fox-news-sunday"
    assert item["text"].startswith("A question")
    assert "Click here" not in item["text"]
    row["raw"] = row["raw"].replace("FOX News Sunday", "a campaign event")
    assert classify(dict(row, url=url, status=200))["state"] == "no_program"


def test_date_and_link_variants():
    from pipeline.recovery.classify_recovery import notice_info
    from pipeline.recovery.search_markers import strip_markers

    show, day = notice_info(
        "This is a partial transcript from Hannity & Colmes, July, 8 2003"
    )
    assert show == "hannity-colmes"
    assert day.isoformat() == "2003-07-08"
    assert (
        notice_info("Following is an excerpt from FOX News Sunday, Jan. 4, 2004.")[0]
        == "fox-news-sunday"
    )
    assert (
        notice_info("Following is an excerpt from FOX News Sunday, Jan. 4.")[1] is None
    )
    assert strip_markers("Baker ( search ), the search began.") == (
        "Baker, the search began.",
        1,
    )
    assert strip_markers("Iraq\n(search) today") == ("Iraq today", 1)
    assert strip_markers("NATO (search)in 1972") == ("NATO in 1972", 1)


def test_prefer_direct_same_day_only():
    from pipeline.recovery.recovery_results import resolve

    rows = [
        {
            "state": "candidate",
            "notice_show": "show",
            "url": key,
            "words": n,
            "air_date": day,
            "text_id": key,
        }
        for key, n, day in [("a", 100, 1), ("b", 50, 1), ("c", 40, 2)]
    ]
    matches = {"a": ["b"], "b": ["a"]}
    assert resolve(rows, matches, set())["b"] == ("same_day_copy", "a")
    assert resolve(rows, matches, {"a"})["b"][0] == "overlap_review"
    assert resolve(rows, {"a": ["c"], "c": ["a"]}, set())["a"][0] == "overlap_review"
