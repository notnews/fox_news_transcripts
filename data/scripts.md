# Reproduce the 2003–2022 tables

Extract scripts.zip into a clean directory. In that directory, extract metadata.zip into data/ and place the restricted dialogue.parquet alongside data/pages.csv. Use Python 3.12 or newer in a fresh environment.

```sh
python -m pip install 'pyarrow>=21'
python data/validate.py data
python -m fox_news_transcripts.rebuild data rebuilt
for file in rebuilt/*.csv; do
    cmp "$file" "data/$(basename "$file")" || exit 1
done
```

The comparison should print nothing. The rebuild reads program periods and recording references, generates expected dates, and checks each dialogue record against its page metadata. It classifies notices and estimates how much of the broadcast each page covers. It writes pages, calendar, coverage, exceptions, year, month, show_year and show_month as CSVs.

Source selection, show and date assignments, notice openings, caption comparisons and the program periods are supplied inputs. The separate Fox Report check uses Vanderbilt evidence and is outside this rebuild. Agreement tests reproducibility. It cannot establish whether a scheduled episode aired or whether a show assignment was correct.

## Caption inventory

The [V3.4 guide](README.md#caption-inventory) describes the distributed files. Run `uv run --frozen python -m fox_news_transcripts.inventory --package` to recompute the gap tables and package the frozen local CSVs, including the separate 2011 alignment results. The source files below are required only for rebuilding from scratch. Restore the private originals and parsed months before a full rebuild.

From the project checkout, run `make inventory` with the seven [saved extracts](../src/fox_news_transcripts/inventory.py), V3.3 website tables under `data/fox_2003_2022/` and the sibling [LACC checkout](https://github.com/notnews/lacc) at `../lacc`. The extracts include two Parquet samples, a network extract from the 2014 collection and four selected program extracts. Collection years are file labels. A recording from 2022 may appear in the 2023 collection. The website release alone cannot reproduce these inputs.

Start with **`data/inventory/broadcasts.csv`**. The left table retains all 46,744 expected show-dates for 30 programs. It can include preemptions and misses shows outside the original schedule. Use `show` and `date` together as the key. Filter to `n_transcripts = 0` and `slot_with_text > 0` to investigate the 5,540 dates with potential caption substitutes. Neither the identity of the episode nor the accuracy of the text has been verified by that filter.

| File | Row and key | What to read |
|---|---|---|
| `broadcasts.csv` | One scheduled program-date | `period_start` and `evidence` identify the base rule in V3.3 `periods.csv`. `expected_hours_et` gives acceptable start hours after overrides. `duration_minutes` and `change_source` apply only to overrides. `n_transcripts` counts website pages. |
| `recordings.csv` | 106,416 distinct Archive `identifier` values | `date` and `time_et` use Eastern civil time. `in_release` indicates membership in V3.3 recordings and `stanford` indicates a match in its Stanford inventory. Newly included labels come from the filename after station and UTC start, with underscores replaced by spaces. |
| `observations.csv` | 48,838 rows keyed by source and row number | Join many to one to recordings by `identifier`. Use the original extract to retrieve text. Multiple extracts can contain the same recording. |
| `lacc.csv` | 12,314 FOXNEWS label-date pairs | `with_text` and `empty` count historical export rows. Dates are as supplied. A label can be stale. Even a positive count does not provide access to the underlying text. |
| `inputs.csv` | One row per input path | SHA-256 of each source file used for this build. |

In recordings and LACC, `label` preserves the source title and `show` gives its exact-label mapping, blank when unresolved. `scheduled_date` indicates a match to the calendar. In recordings, `in_slot` additionally requires a matching start hour. It is blank when no hour can be tested. `observations`, `empty` and `errors` count extract rows. `versions` counts distinct text hashes from successful observations, zero when none succeeded and blank when the extracts have no observation.

In broadcasts, `recordings` counts matching IDs at any hour. `slot_recordings` counts those in the expected hours and `slot_with_text` counts those with at least one nonempty successful observation. `slot_new_with_text` counts the subset of those IDs absent from the V3.3 recording list. All three slot counts are blank without an expected hour. Zero describes the available files only. `lacc_rows_with_text` sums historical records for matching labels, blank without a matching LACC row.

For example, Fox Report on June 17, 2013 has zero website pages and two recording IDs at 7 p.m. Eastern. Each occurs in two extracts. The four observations represent one candidate show-date. Aggregate before joining to individual website pages on `show` and `air_date = date`. An hour match cannot distinguish an original from a repeat.

The script writes one local CSV per extract in `data/inventory/`. Each filename includes the SHA-256 of the input file. Each row represents one source observation whose recording starts in 2003–2022 Eastern time, using the UTC timestamp embedded in the Archive ID. The same recording may appear repeatedly. Only use the checkpoint for the current input hash. Rebuild in a fresh output directory if the extraction rules change.

| Column | Definition |
|---|---|
| `source`, `row_number` | Source filename and one-based data row within that file, excluding any header. This pair identifies an observation within a build. |
| `identifier` | Internet Archive recording ID. Join to Stanford by archive ID. Keep IDs absent from the released recording list. |
| `status` | `error` if the source reports a failure, otherwise `text` for at least one whitespace-delimited token or `empty` for blank or missing text. |
| `words` | Integer token count including ads, credits and any neighboring program material. Zero for blank or missing text. |
| `sha256` | Digest of the decoded text encoded as UTF-8, blank for zero tokens. Even a spacing change can produce another digest. |

The [program aliases](program_aliases.csv) supplement mappings from the V3.3 catalog with exact (source, label) pairs. Preserve internal spaces. An alias alone cannot establish that a program aired. LACC labels refer to historical counts in [show_day.parquet](https://github.com/notnews/lacc/blob/fffcd99162bab4eb4714981c354e7d1c2ba2fa0e/coverage/show_day.parquet), filtered to FOXNEWS. [Schedule changes](schedule_changes.csv) records sourced exceptions by program, inclusive dates, Eastern start hour and scheduled duration in minutes. Neither input changes V3.3.

### Expected dates and gaps

Run `.venv/bin/python -m fox_news_transcripts.inventory --gaps` on the saved `broadcasts.csv` and `recordings.csv` without restoring raw captions. The four rows of `gaps.csv` split 2003–2022 at the first and last UCLA Fox dates and the first Internet Archive Fox date in this inventory. These windows describe when sources could contribute. They do not guarantee coverage of any program. The website is eligible in every period.

Each expected show-date counts once. `with_text` includes website excerpts and matching in-slot caption candidates. The remaining dates form `missing`. Read the following columns as mutually exclusive reasons for review, in priority order.

1. `unsearched` means at least one matching Archive ID has no observation in the saved extracts. The full export may still lack text. `retrieval.csv` lists each such ID on missing dates, so its row count can exceed the number of dates.
2. `before_captions` precedes both caption collections. This explains why captions cannot fill the gap here. Website publication remains unknown.
3. `unknown_hour` lacks a schedule hour for matching.
4. `no_usable_text` has a matching Archive observation or an empty UCLA file and no eligible text.
5. `other_hour` has an Archive recording under the same show and date outside the expected hour.
6. `unresolved` includes possible preemptions, label changes and source omissions.

### Import private UCLA originals

The [restricted LACC draft](https://zenodo.org/uploads/25542940) is the location for the annual TV archives across all networks. The Fox inventory uses only the Fox News Channel files. After removing local originals and parsed tables, restore the annual ZIPs before rerunning the importer, `make inventory` or the caption comparison. Running the importer without restored inputs would mark previously recovered files as missing. The saved CSVs can be read without restoring the captions.

For a full rebuild with authorized access, download `lacc-2005.zip` through `lacc-2012.zip` into one directory and supply them together. No monthly ZIPs are needed.

With the private Drive inventory at `data/inventory/drive_files.csv` (columns `filename` and `bytes` required), run `.venv/bin/python -m fox_news_transcripts.ucla /path/to/part1.zip /path/to/part2.zip` from this checkout. Pass the actual Drive ZIP paths. Keep the sibling [LACC converter](https://github.com/notnews/lacc/blob/895970dd3e06c8aee0e47855b520cef8b5336603/lacc.py) at `../lacc/lacc.py`.

The importer reads only listed FOX-News files, checks ZIP integrity and expected sizes, and rejects conflicting copies. It records local SHA-256 values in `data/inventory/ucla_files.csv`. A blank hash means missing. A zero-byte original has a hash. An independent Drive checksum is checked only when a local checksum sidecar exists.

Under `data/inventory/`, `ucla/YYYY-MM/` contains originals and `parsed/YYYY-MM/` contains verified recording and cue tables for complete months. Pass subsequent archives to the same command as they arrive. A missing-file exit leaves complete months in place. A failed conversion leaves a `.partial` directory for inspection. This step leaves historical LACC counts and website coverage unchanged. Keep originals, private IDs and parsed text out of Git.

Run `make inventory` after each import, even if some months are pending. With the manifest present, `ucla_recordings.csv` keeps one row per listed filename. The importer preserves the original label. The inventory uppercases it, removes characters outside A–Z and 0–9 and looks up the resulting LACC alias. Unmatched shows stay blank. The filename supplies Pacific time, converted to Eastern `date` and `time_et` before testing the scheduled day and start hour.

Check `clock_check` alongside `in_slot`. The local header must agree with the filename to the minute, including PST or PDT. We interpret the first 14 digits of the TOP header as UTC and compare the Eastern date and hour. A different minute within that hour gives `same_hour`. Missing headers or conflicting times leave the match uncertain. Inspect `duration_raw`, `nonempty_cues`, `unparsed_cues` and `decode_error` before using the text.

In `broadcasts.csv`, the four UCLA columns count files in the expected slot. They are blank without a manifest or an expected hour.

| Column | What qualifies |
|---|---|
| `ucla_slot_text` | At least one nonblank caption cue and clocks agreeing to the hour or minute |
| `ucla_slot_uncertain` | Text present with missing or conflicting clocks |
| `ucla_slot_empty` | Parsed without any nonblank cues |
| `ucla_slot_pending` | Missing from disk or awaiting conversion |

For candidate text availability, count each expected show-date once if any of `n_transcripts`, `slot_with_text` or `ucla_slot_text` is positive. Divide by all expected show-dates, retaining rows without known hours. Historical `lacc_rows_with_text` contributes no extra dates. Website excerpts qualify and a mislabeled recording can pass the hour check. This measure cannot establish how many complete episodes are available.

### Compare caption sources

After importing UCLA originals and running `make inventory`, run `uv run --frozen --group duplicates python -m fox_news_transcripts.compare_captions`. In private `data/inventory/caption_pairs.csv`, each Archive recording ID and distinct text hash appears once if its show-date has exactly one eligible UCLA file. Both sources must match a scheduled start hour. The script checks the Archive text hash against the inventory before comparing.

Divide `shared` by `ucla_phrases` to find the fraction of distinct UCLA five-word sequences also present in the Archive version. Words are lowercase runs of ASCII letters or digits. Compare with `prior_shared / prior_phrases`, holding the Archive version fixed and using the same UCLA show seven days earlier. Leave ratios undefined for missing or zero denominators. This comparison helps detect wrong dates, programs or partial recordings. Shared captions can contain the same errors, so agreement cannot measure accuracy against speech.

One garbled word can break five consecutive phrases. As a second check, `ordered_matches` counts the longest sequence of matching words in the same order, allowing gaps on either side. Divide twice this count by `ucla_tokens + archive_tokens`. Repeat with `prior_ordered_matches`, `prior_tokens` and the same `archive_tokens`. Scores range from zero to one. Repeated words, ads and show introductions can match across episodes.

The `ucla_common` and `archive_common` counts use the same 20 frequent English words defined in [captions.py](../src/fox_news_transcripts/captions.py). Divide each count by that source's token count. A low share can help locate damaged text. It cannot establish which words were spoken.

For example, on October 1, 2009, the Archive recording labeled *Fox Report* shares only 2 of 7,054 UCLA phrases. Its captions contain *Cops*. Review both texts before excluding a version. The comparison leaves the inventory intact.

## Review possible duplicates separately

```sh
python -m pip install 'scipy>=1.15' 'rapidfuzz>=3.10'
python -m fox_news_transcripts.deduplicate --input data/dialogue.parquet --out reuse
```

The detector retrieves candidate URL pairs using shared word sequences, then measures overlap in both directions and aligns the texts. Inspect candidates.csv, pairs.csv and passages.csv. A shared interview can appear in two distinct programs. Review the word spans before excluding either page. This step never changes the input or the coverage tables.
