# How reliable is Fox News Transcripts V3.0?

**Use [V3.0](https://doi.org/10.5281/zenodo.25396628) for the dialogue Fox posted.** Treat each row as a web text. It can be an excerpt. The screen misses real interviews and programs, some source dates conflict, and website coverage changes over time. The archive alone cannot establish how language changed across all broadcasts.

## Where the screen fails

- **Missed dialogue.** The [September 18, 2020 Story page](https://www.foxnews.com/transcript/bret-baier-on-the-death-of-justice-ginsburg-she-was-quite-a-figure) opens with a rush notice and “Good evening, everybody. I'm Martha MacCallum”. The first recognizable label, Joe Biden, begins at character offset 759. The limit is 650. All 10,517 words went to `additional.parquet` as `review`. A future revision should evaluate longer openings after explicit notices and preserve the unlabeled opening speech.
- **Conflicting dates.** The [Rand Paul interview](https://www.foxnews.com/transcript/sen-paul-politicization-of-russia-investigation-concerning) has an index publication date of March 20, 2007. Its notice gives March 20, 2018. V3 preserves both. Of 21,859 dated rows, 19 appear published more than a day before airing and 217 more than 30 days after. Late posting can be legitimate. Flag these 236 for review before assigning years. A further 564 lack air dates, including 120 from the earlier source and 444 from the refresh. Of those 564, 286 were published in 2004–05.
- **Incomplete coverage.** Among Stanford recordings of The Five starting at 5 p.m. Eastern on weekdays, the table shows how many have at least one V3 candidate by show tag and air date. A missing link can mean a missing page, date or tag. A link can be wrong. Stanford's recorded slots are the denominator, so the table cannot detect broadcasts Stanford missed.

| Year | Linked | Recorded |
|---|---:|---:|
| 2016 | 228 | 259 |
| 2017 | 134 | 149 |
| 2018 | 209 | 257 |
| 2020 | 128 | 262 |
| 2022 | 56 | 260 |
| 2023 | 0 | 260 |
| 2024 | 0 | 166 |

## What the checks establish

An isolated offline rebuild from the released code, the four historical input files, the Stanford index and cached Internet Archive pages reproduced all seven released tables byte for byte. This tests reproducibility with fixed inputs. A fresh download could change the captions.

1. **Trace the raw material.** The two indexes have 112,148 rows. The manifest accounts for 43,587 empty texts, 218 missing files, 8 ambiguous filename matches and 21,613 alternate copies. The remaining 46,722 URLs split into 22,423 retained and 24,299 additional pages. The [build verification](verify_pile.py) compares source hashes against a separate reading of both archives and checks parent links and known examples.
2. **Try to break the classification.** [Laura: Biden is spiraling downward](https://www.foxnews.com/media/laura-biden-is-spiraling-downward) is a 320-word article. [Fox News Sunday, August 25, 2024](https://www.foxnews.com/media/fox-news-sunday-august-25-2024) has 9,857 cleaned words starting with Shannon Bream's introduction. Both have media URLs. Only the second qualifies. For a stricter sample, exclude the 104 Cavuto interviews without transcript notices.
3. **Search the exclusions.** Look for two distinct uppercase labels, each repeated at least three times at the start of lines. This finds 815 review pages, 292 tagged commentaries and 115 other pages. Of the 815, 85 mention “transcript” in the first 180 characters and 591 others open with a Cost of Freedom recap warning. Treat recaps separately. Commentary can quote exchanges from clips. These counts identify candidates for inspection, not confirmed mistakes. The same narrow pattern finds no simple label in 103 retained pages. Title case such as “Tucker Carlson” can explain this. This targeted review cannot estimate overall precision or recall.
4. **Look for double counting.** After lowercasing each text and keeping only ASCII letters and digits, all 22,423 texts remained distinct. Partial overlaps and revised copies can survive. Recounting words and regrouping all retained pages by publication year reproduced every entry in coverage.csv. These checks can detect duplicated text and aggregation mistakes but cannot establish correct classification.
5. **Check an independent source.** Seven long web pages mentioning The Five in their opening material had same-day captions among the 101 nonempty Internet Archive samples. For each page, count distinct five-word phrases shared with each caption text. All seven scored highest on the correct day. Each had 1,310–3,064 same-day matches. No other date scored above 46. For February 24, 2016, the counts were 3,064 versus 46 for the closest other date. This supports the pairing for those seven pages. The caption sample targeted gaps, so it cannot measure accuracy across the archive.

## Reproduce the audit

Place the seven released tables in `data/pile/`. Run `uv run python audit/validate_release.py` from the current GitHub checkout. This post-release check uses the published tables directly. Under `data/audit/`, `flags.csv` gives review URLs and diagnostic values, `flag_counts.csv` summarizes flags, `filled.csv` counts populated fields by table, source and publication year, and `five_coverage.csv` and `five_unlinked.csv` show coverage and unmatched identifiers. Flags can overlap. Keep row-level results under the source access terms.

See the [build guide](build.md) for input hashes and rebuild commands and the [historical audit](README.md) for the 2016–18 selection change.
