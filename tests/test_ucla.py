from hashlib import sha256
from zipfile import ZipFile

import pytest

from fox_news_transcripts.ucla import extract, reconcile, targets

NAME = "2007-01-02_1600_FOX-News_Report.txt"


def test_zip_members_and_missing_files(tmp_path):
    other = NAME.replace("1600", "1700")
    blank = NAME.replace("1600", "1800")
    sizes = targets(
        [
            {"filename": NAME, "bytes": "2"},
            {"filename": other, "bytes": "3"},
            {"filename": blank, "bytes": "0"},
            {"filename": NAME.replace("FOX-News", "KTTV-FOX"), "bytes": "2"},
        ]
    )
    archive = tmp_path / "test.zip"
    with ZipFile(archive, "w") as z:
        z.writestr(f"2007/2007-01/{NAME}", b"\xffa")
        z.writestr(blank, b"")
        z.writestr("unrelated.txt", b"nothing")
    for _ in range(2):
        extract(archive, sizes, tmp_path)
    rows = list(reconcile(sizes, tmp_path))
    assert [r["sha256"] for r in rows] == [
        sha256(b"\xffa").hexdigest(),
        "",
        sha256(b"").hexdigest(),
    ]
    assert len(list(tmp_path.rglob("*.txt"))) == 2


def test_zip_conflict(tmp_path):
    archive = tmp_path / "test.zip"
    with ZipFile(archive, "w") as z:
        z.writestr(NAME, b"xx")
        z.writestr(f"other/{NAME}", b"yy")
    with pytest.raises(ValueError, match="Conflicting"):
        extract(archive, {NAME: 2}, tmp_path)
    with pytest.raises(ValueError, match="size mismatch"):
        extract(archive, {NAME: 3}, tmp_path)
