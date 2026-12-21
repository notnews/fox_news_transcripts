# Building the 2003–2022 archive

Start with the [release guide](release/guide.md) for the units and assumptions. Readers with the downloads can [rebuild eight tables](release/scripts.md) offline. The repository also keeps the upstream work needed to explain how the pages were selected.

| Task | Where to look | Decision |
|---|---|---|
| Select dialogue | [Baseline](baseline/) and [collection notes](../audit/build.md) | Separate spoken text, recaps and other web pages. |
| Recover missing pages | [Recovery](recovery/) and [history](history/) | Keep source URLs and date evidence for additions. |
| Detect reuse | [Pair detector](duplicates/duplicates.py) | Retrieve likely pairs, then compare passages before deciding whether to exclude a page. |
| Define coverage | [Program periods](coverage/program_periods.csv), [schedule](coverage/schedule.py) and [date counts](coverage/tables.py) | Generate expected show dates before joining pages. Keep dates with zero pages. Track in-slot recording evidence separately. |
| Classify pages | [Rules](release/classify.py) | Preserve explicit excerpt notices separately from estimates based on caption matches and program boundaries. |
| Export | [Packaging](release/package_archive.py) | Include only the named files. Keep historical reports and local source data out of both ZIPs. |

For example, four Fox News Sunday interviews on September 25, 2005 contribute four pages and one represented date. A date with no page can reflect a preemption, missing publication or failed collection.

## Maintainer commands

Run from the repository root with uv. The [historical targets](history.mk) document upstream work, including network collection. The [saved history inputs](../audit/history.md) and local captions are prerequisites for a full build. The published V3.1 files alone are insufficient.

* `make check` runs lint, formatting checks and tests.
* `make duplicates` scores the V3.1 transcript pile. See [pair review](../audit/duplicates.md) for the separate decisions.
* `make archive` prepares the four input tables, measures caption overlap, builds the tables, validates them and packages the candidate offline.
* `make archive-check` validates existing tables without rerunning collection or matching.

The ignored data/audit/ directory holds local inputs, checkpoints and results. Only dialogue.parquet, metadata.zip, scripts.zip and SHA256SUMS.txt under data/audit/fox_2003_2022/ are release files. Keep dialogue.parquet restricted. The [historical reports](../audit/README.md) explain earlier counts and corrections.
