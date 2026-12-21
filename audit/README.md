# Historical reports

This directory preserves the evidence behind earlier decisions. Counts here reflect different collections and date ranges. Use the [pipeline](../pipeline/README.md) and [release guide](../pipeline/release/guide.md) for the 2003–2022 candidate. These reports stay out of its downloads.

| Question | Evidence |
|---|---|
| How did the earlier collections differ? | [Original scraper](provenance.md), comparison below, [combined corpus](build.md), [V3.1 checks](validity.md) |
| How did we find additional pages? | [Sitemaps](recovery.md), [ordinary titles](ordinary.md), [interviews](broadcast.md) |
| How did we distinguish copies from shared passages? | [Pair review](duplicates.md) |
| Which dates might be missing? | [Initial selection](selection.md), [corrected show matches](show_diagnosis.md), [schedule and recording checks](report.md) |
| Why do counts differ across builds? | [Full history](history.md), [intermediate preview](preview.md) |

## What changed in the Fox archive?

**Scope.** This audit describes the two historical collections in [Harvard Dataverse V2.1](https://doi.org/10.7910/DVN/Q2KIES). [Version 3.0](build.md) provides a combined corpus and a source manifest. The refresh changes which pages enter the sample, even for years already collected. Treat a row as a discovered web URL. It can represent a program, an excerpt, an article, or a video with no extracted text.

See [the original scraper and log reconstruction](provenance.md) for the query history, extraction replay and decoding failures.

## The result depends on the collection

Each mean counts whitespace-separated words per nonempty URL, grouped by the year printed in the index publication timestamp. Counts include repeated content and boilerplate. Years can differ from air years. The earlier index ends in 2022.

| Year | Earlier rows | Earlier mean | Refresh rows | Refresh mean | Refresh share ≥5,000 words | Refresh nonempty /transcript/ rows | Mean on that path |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2016 | 931 | 5,642 | 1,481 | 3,129 | 28.6% | 1,444 | 3,201 |
| 2017 | 1,331 | 4,556 | 1,822 | 4,434 | 48.3% | 1,660 | 4,840 |
| 2018 | 1,665 | 5,640 | 2,042 | 5,577 | 64.2% | 1,890 | 5,974 |
| 2023 | — | — | 2,157 | 773 | 1.3% | 27 | 9,515 |
| 2024 | — | — | 1,316 | 719 | 1.5% | 19 | 9,698 |
| 2025 (partial) | — | — | 250 | 565 | 0% | 0 | — |

**The 78% rise disappears in the earlier collection.** Of 931 earlier 2016 URLs, 214 are absent in the refresh. Of the remaining 717, 715 have identical text. The absent group includes 202 of 218 Hannity URLs, averaging 7,742 words. The refresh adds 185 O'Reilly interviews averaging 1,399 words, 168 Talking Points pages averaging 646, and 148 On the Record interviews averaging 1,073. By 2018 only one earlier URL is absent. This is selection at the index stage. The deposited files cannot distinguish changes in Fox indexing, query coverage, or collector limits.

One missing [January 4, 2016 Hannity page](https://www.foxnews.com/transcript/cruz-the-washington-cartel-is-panicking-gingrich-political-outsiders-represent-end-of-an-era) has 7,663 words in the earlier deposit. Its HTML identifies the date and opens with Hannity welcoming viewers. Its absence from the later index cannot be fixed by improving text extraction.

The refresh mean within the long group fell from 8,583 to 8,121. The shorter group rose from 948 to 1,024. Holding the 2016 group shares fixed gives about 3,051 words in 2018. Moving the cutoff to 4,000 or 6,000 still gives roughly 29% long in 2016 and 63–65% in 2018. This describes the distribution. Length alone cannot identify a full episode or explain a language score.

**In 2023, 1,737 nonempty rows are media articles and 229 are opinion pages.** All 27 nonempty transcript paths carry the Fox News Sunday tag. Compare the [December 22 Ingraham article](https://www.foxnews.com/media/laura-biden-is-spiraling-downward) (320 words, reporter introduction followed by selected remarks) with [December 10 Fox News Sunday](https://www.foxnews.com/transcript/fox-news-sunday-december-10-2023) (8,999 words). In both, the deposited text matched the saved HTML paragraphs after excluding the featured video caption and normalizing spaces. Short text can be a faithful extraction of a different product.

## One broadcast can enter twice

| Date and 5 p.m. Eastern recording | Long page | Separate Gutfeld page | Share of clip phrases found in long page |
|---|---:|---:|---:|
| [June 1, 2016](https://archive.org/details/FOXNEWSW_20160601_210000_The_Five) | [9,082 words](https://www.foxnews.com/transcript/trump-clinton-getting-fair-and-balanced-media-coverage) | [277 words](https://www.foxnews.com/transcript/gutfelds-lessons-from-the-bachelorette) | 100% |
| [June 4, 2018](https://archive.org/details/FOXNEWSW_20180604_210000_The_Five) | [8,412 words](https://www.foxnews.com/transcript/russia-probe-clouds-trumps-500-days-of-american-greatness) | [376 words](https://www.foxnews.com/transcript/gutfeld-on-the-medias-obsession-with-melanias-whereabouts) | 93.7% |

The 2016 pages both say “the show that has 26 men vying for the hand of one woman.” The caption says “the show who has 26 men.” In 2018 both pages name Gladys from Bewitched. The captions retain the neighbor reference but omit Gladys. Both recordings have 61 caption blocks and start with material from the preceding show. Trim boundaries and commercials before comparing language. These checks use the [archive_news_cc](https://github.com/notnews/archive_news_cc) details-page method. The four page texts also matched their saved body paragraphs.

Using [Stanford video metadata](https://github.com/notnews/stanford_tv_news/blob/main/data/videos.csv.gz), convert Internet Archive timestamps to New York time. Keep weekday starts at exactly 5 p.m. for The Five. Match to pages tagged for the show with at least 5,000 words, “The Five” in the first 75 characters, and a date in the first 190. A missing match can reflect the rule or a missing page. The 2017 slot itself occurs less often in the metadata.

| Year | Recording dates | No match | Multiple | One match | Mean words on unique matches | Monologues with ≥80% overlap |
|---|---:|---:|---:|---:|---:|---:|
| 2016 | 259 | 33 | 5 | 221 | 8,729 | 134/151 |
| 2017 | 149 | 16 | 0 | 133 | 8,364 | 94/166 |
| 2018 | 257 | 53 | 1 | 203 | 8,225 | 99/116 |

Overlap is the largest share of distinct eight-word sequences from each tagged monologue found in a long page dated to the clip's publication day, across all slots. Lowercase ASCII letters and digits define words. Missing matches score zero. Delayed posting can hide overlap. A tag alone admitted MediaBuzz and Special Report pages. One February 24, 2016 text file starts with XHTML markup, which also defeats opening-line rules.

## Release checks and repairs

All nine files matched Dataverse MD5 checksums. The earlier index has 24,530 unique URLs and 24,526 positive joins. The refresh has 87,618 unique URLs. The following are URL counts, including shared filenames.

| Path | Nonempty | Empty | Missing file |
|---|---:|---:|---:|
| video | 0 | 43,533 | 79 |
| transcript | 27,472 | 52 | 3 |
| other | 16,345 | 2 | 132 |
| Total | 43,817 | 43,587 | 214 |

1. **Separate discovery from publication.** Publish the full index with status, a reviewed transcript table with episode/segment/unknown labels, and separate related articles. Preserve the original text. The pre-V3 legacy converter labeled every non-video URL a transcript. That would mislabel 16,345 positive rows by path. The converter postdates this deposit. V3 corrects that URL classification and withholds ambiguous filename joins. Fail a release if an article enters the transcript view without review.
2. **Reconcile both vintages.** Review the 2,905 earlier positive URLs absent from the refresh and five others without usable refresh text. Use full URL plus collection as the key. Keep redirects and aliases. Three refresh filename collisions map six URLs to three files. For example, both opinion and transcript URLs ending in `tucker-carlson-price-us-gas-now-qualifies-catastrophe` join to 7,611 words. The saved canonical link points to the transcript. Require every join to be unique or flagged.
3. **Repair recoverable losses.** Inspecting all 55 failed transcript joins found 54 saved HTML pages. Two missing text files have substantial dialogue. The April 10, 2018 [Dershowitz page](https://www.foxnews.com/transcript/alan-dershowitz-on-white-house-dinner-cohen-raid) has 292 direct body paragraphs and the June 26, 2021 [Watters page](https://www.foxnews.com/transcript/watters-world-on-the-fight-against-critical-race-theory) has 338. The parser used in this audit recovered 8,187 and 7,330 words. Earlier text files have 8,210 and 7,354. Compare notice handling before replacing anything. The failure lies between saved HTML and packaged text. The original notebook logged UTF-8 decoding errors on both pages, reproduced at the same byte offsets.
4. **Reject caption-only successes.** Of 52 empty transcript files, 49 saved bodies contain no visible text and three yield only video captions of 3, 6 and 15 words. The [Gutfeld example](https://www.foxnews.com/transcript/gutfeld-on-trumps-critics-and-comics) has zero direct body paragraphs. Exclude featured-video captions before testing for dialogue. Retry empty bodies and the one missing HTML separately. Test these cases plus the XHTML example before releasing.
5. **Keep air date and publication time separate.** Preserve the program, slot, recording ID, overlapping segment links, date source and confidence. Report missing dates against an external schedule. For instance, the October 20, 2024 Sunday page was posted October 27. Publish coverage by show and year for each vintage and require a reason for every loss.

## Reproduction and scope

Place the two original URL CSV gzip files and two text tarballs in `data/v2/`. Put Stanford's `videos.csv.gz` in `data/audit/`. Run from the repository root.

```sh
uv run python pipeline/baseline/release.py data/v2 data/audit
uv run python pipeline/baseline/five.py data/v2 data/audit
```

The scripts produce the URL ledger, annual counts, slot matches and phrase overlaps. Keep row-level files private. The HTML and live caption inspections above were separate checks. To inspect HTML, concatenate the four refresh parts in order and read the inner gzip files by the index filename. The earlier tar contains plain HTML. Live links identify sources and may change.

The [paper abstract](https://doi.org/10.1177/14648849261511320) reports a language shift. The refresh means approximate the reported supplement figures of 3,106, 5,548 and 772. The supplement and full methods were unavailable for independent verification. These comparisons do not identify the exact study sample, measure formality, audit CNN or MSNBC, or test the Biden comparison. To test the language claim, score matched broadcast captions with the authors' measure, hold show and slot weights fixed, and compare all recorded dates with the subset Fox posted. Report unmatched dates and repeat with speaker labels and commercials excluded.
