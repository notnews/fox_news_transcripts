from datetime import date

from audit.pile import clean, digest

DIALOGUE = "\nSam Jones: " + "some words " * 13 + "\nHOST: " + "more words " * 13


def test_article_and_commentary():
    assert clean("Reporter: A quote" + DIALOGUE, "media", "")[0] == "other"
    assert clean("My views", "transcript", "/gregs-monologue")[0] == "commentary"
    assert clean("Local air times", "transcript", "")[0] == "review"


def test_intro_and_footer():
    header = 'This is a rush transcript from "Test," April 10, 2018. '
    raw = header + "This copy may be updated.\nOpening remarks." + DIALOGUE
    raw += "\n<Copy: Content and Programming Copyright 2018 Fox News"
    kind, text, prefix, footer, day, notice = clean(raw, "media", "")
    assert (kind, notice, day) == ("dialogue", "rush", date(2018, 4, 10))
    assert text.startswith("Opening remarks.")
    assert "Copyright" in footer
    assert "Copyright" not in text
    assert "transcript" in prefix


def test_partial_and_no_day():
    raw = 'This is a\npartial\ntranscript from "Test".\nWatch next week.'
    assert clean(raw, "transcript", "")[0] == "review"
    result = clean(raw + DIALOGUE, "transcript", "")
    assert result[-2:] == (None, "partial")
    assert digest(result[1]) == digest(DIALOGUE.replace("\n", " "))


def test_interview_requires_independent_evidence():
    tag = "/category/shows/your-world-cavuto/interviews"
    body = 'NEIL CAVUTO, HOST OF "YOUR WORLD": Hello.\n' + DIALOGUE
    body += "\nCAVUTO: Welcome.\nGUEST: Thanks.\nCAVUTO: Goodbye."
    assert clean(body, "transcript", tag)[0] == "review"
    body += "\nContent and Programming Copyright 2011 Fox News"
    assert clean(body, "transcript", tag)[0] == "dialogue"
    assert clean(body, "media", tag)[0] == "other"


def test_lowercase_camera_direction():
    raw = 'This is a rush transcript of "The Five." This copy may be updated.\n'
    raw += "DANA PERINO, HOST (on camera): Hello.\nGUEST: " + "word " * 42
    assert clean(raw, "transcript", "")[0] == "dialogue"
