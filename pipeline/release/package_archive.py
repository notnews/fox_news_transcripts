"""Package metadata and reproducible scripts without embedding dialogue or captions."""

import hashlib
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from pipeline.release.distribution import OUT


def checksum(path):
    """Return the SHA-256 of a file without reading it all into memory."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def bundle(path, files):
    """Write stable member timestamps and verify before replacing the destination."""
    temp = path.with_suffix(".part")
    with ZipFile(temp, "w") as archive:
        for name, source in sorted(files.items()):
            archive.writestr(
                ZipInfo(name), source.read_bytes(), compress_type=ZIP_DEFLATED
            )
    with ZipFile(temp) as archive:
        if archive.testzip() or set(archive.namelist()) != set(files):
            raise ValueError(path)
    temp.replace(path)


def main():
    """Produce two archives and a checksum for each deliverable."""
    files = {
        name + ".csv": OUT / (name + ".csv")
        for name in (
            "pages",
            "calendar",
            "coverage",
            "periods",
            "recordings",
            "exceptions",
            "fox_report_check",
            "caption_pages",
            "caption_dates",
            "year",
            "month",
            "show_year",
            "show_month",
        )
    }
    files["README.md"] = Path("pipeline/release/guide.md")
    for name in ("summarize_archive.py", "verify_distribution.py"):
        files[name] = Path("pipeline/release") / name
    bundle(OUT / "metadata.zip", files)
    # Release only the portable downstream steps. The collection history
    # and its restricted intermediate files stay in the research checkout.
    scripts = {
        "README.md": Path("pipeline/release/scripts.md"),
        "LICENSE": Path("LICENSE"),
    }
    for path in (
        "pipeline/coverage/schedule.py",
        "pipeline/coverage/tables.py",
        "pipeline/duplicates/duplicates.py",
        "pipeline/release/classify.py",
        "pipeline/release/rebuild.py",
        "pipeline/release/summarize_archive.py",
        "pipeline/release/verify_distribution.py",
    ):
        scripts[path] = Path(path)
    bundle(OUT / "scripts.zip", scripts)
    with (OUT / "SHA256SUMS.txt").open("w") as f:
        for name in ("dialogue.parquet", "metadata.zip", "scripts.zip"):
            f.write(f"{checksum(OUT / name)}  {name}\n")


if __name__ == "__main__":
    main()
