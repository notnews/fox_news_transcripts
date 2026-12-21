# Additional interviews and independent show dates

Run `make broadcast-audit` after `make stories`. Files go to `data/audit/broadcast/`. This local extension preserves the earlier data. It requires the restricted historical Vanderbilt export in the adjacent notwork_news checkout. The public [Dataverse record](https://doi.org/10.7910/DVN/BP2JXU) gives the checksum for file 3654192. Keep the source private.

## Interviews

The original parser in `pipeline/baseline/pile.py` looked for “transcript” near the start and expected a recognized first speaker. A dated “transcribed excerpt” could go to review. A guest host credited with the show name before the host's name can also evade the speaker pattern. Retaining review pages made recovery possible without another scrape.

Start with additional pages labeled other, review or commentary and recovery pages lacking a program. Require six colons and at least five apparent speaker changes outside marked clips. Compare these 854 leads with one another and with all 23,686 retained texts using the [duplicate pipeline](duplicates.md). In `interviews.csv`, 276 have shared passages or stronger matches, 177 need speaker review, 387 lack the complete show and date evidence required here, and 14 pass to notice review. Shared passages can occur in distinct interviews. The 387 include commentary quoting other people. These counts measure screening outcomes, not the number of interviews missed. Short exchanges and unrecognized speaker formats can still be missed.

For the 14, check the first line separately for a Fox News Sunday notice, agreement with the show tag, Sunday air date, publication within 0–30 days, and Wallace or guest host Hume opening the exchange. Recheck speaker changes, recurring speakers, clip boundaries and text quality after stripping the first line and search links. No publication date substitutes for an air date. All 14 passed. The September 25, 2005 interviews with Jefferson County Judge Carl Griffith, David Vitter, Rick Perry and Thad Allen illustrate why four texts can close just one gap.

`sunday.parquet` contains the 14 additions. `analysis.parquet` already includes them. The combined table holds 23,700 texts and 89,542,998 whitespace-delimited words. The new source is additional. The comparison field is null for these rows. Use `publication_month.csv` for publication months. Join `coverage.csv` to the earlier ordinary coverage on basis, date and show for the change in scheduled or recorded dates.

## Additional show dates

**Superseded for coverage estimates.** See the [four-show diagnosis](show_diagnosis.md) for corrected credits, additional transcript discovery and caption checks. The original Fox Report zero reflects missing parser support.

`additional_days.csv` is a separate extension. It keeps one row per Eastern date and program across two sources. Zero in a source count means no accepted entry here. Zero transcripts means no qualifying notice matched the show and day with the same publication rule. A rerun may supply the recording. Neither recording nor match proves full episode coverage.

* Stanford supplies previously unmapped labels for Glenn Beck, FOX News Watch, The Kelly File and a Fox Report family including the Saturday, Sunday and Jon Scott labels. The table preserves the source identifiers and Eastern start times.
* [Vanderbilt describes its Fox evening series](https://researchguides.library.vanderbilt.edu/tvnews/collection-details) as Fox Report. Collapse FNC Evening News segments by printed date. Require a strict majority of segment starts in the printed 6 p.m. hour. Keep 26 anomalous dates in `slot_review.csv` including ambiguous ties. The historical export includes January 2004 entries before the guide's March start. Treat these as catalog evidence only. A single preliminary entry can represent an entire date. A missing entry cannot establish that nothing aired.
* Of 4,760 Fox Report dates, 1,038 appear in both sources, 2,167 only in Vanderbilt and 1,555 only in Stanford. The sources cover different periods. No Fox Report date matched a retained notice. Fox Report and Special Report are distinct shows. Additional matched dates were 56 of 479 for Glenn Beck, 19 of 290 for FOX News Watch and 4 of 1,046 for The Kelly File.

The added shows were selected because their labels could be interpreted. Keep this extension separate when estimating changes over time. It supplies no new evidence for 2003. `hashes.json` records input and output SHA-256 values for the local build. The Vanderbilt checksum is in `pipeline/coverage/extended_days.py`.
