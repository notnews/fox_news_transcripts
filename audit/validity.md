# What survives the V3.1 consistency checks?

**Use [dialogue.parquet](https://doi.org/10.5281/zenodo.25403767) for text analysis and keep show selection explicit.** Website coverage and article length vary greatly across programs. A recorded show can have no web page, one excerpt, several segments or a full transcript. The tests below measure page length and coverage. They do not test the paper's language measure.

## How much does the mix of programs matter?

Restrict to screened pages with a show identified in the opening notice and an air date. The unrestricted row weights every page equally. For the next two rows, first calculate the mean within each group for each year. Then apply the group's share of 2016 pages to all three years. Each group must have at least 30 pages in each year.

| Sample | 2016 words | 2017 words | 2018 words | Change, 2016–18 |
|---|---:|---:|---:|---:|
| All identified and dated pages | 5,063 | 5,851 | 6,621 | +30.8% |
| Seven recurring shows at 2016 weights | 6,734 | 6,750 | 7,130 | +5.9% |
| Three recurring shows and slots at 2016 weights | 5,963 | 5,965 | 6,405 | +7.4% |

The seven programs are Fox News Sunday, Hannity, Journal Editorial Report, MediaBuzz, Sunday Morning Futures, The Five and Your World. The slot comparison requires a single distinct Stanford start at or after 6 a.m. Eastern on the matching date. It retains Sunday Morning Futures at 10 a.m., Your World at 4 p.m. and The Five at 5 p.m. The slot comparison excludes The Five's 9 p.m. run in 2017. A candidate time can still be a rerun.

The sample changes with the comparison. In the seven recurring shows alone, weighting pages as observed gives 6,734 words in 2016 and 7,027 in 2018. Fixing 2016 weights raises that latter number to 7,130. Much of the difference from the first row therefore arises when restricting which programs are compared. These rows cannot establish the causal contribution of scheduling or rule out changes within programs. See `mix.csv` for the full grid, including thresholds of 1 and 50 and a screen requiring tag agreement and a publication lag between −1 and 30 days.

### Individual programs

These are counts and medians from `dialogue_year.csv`, using the air year. A blank would indicate no usable observation. There is no minimum length requirement beyond the normal dialogue screen.

| Program | 2016 pages | 2017 pages | 2018 pages | Median words in 2016 | Median words in 2018 |
|---|---:|---:|---:|---:|---:|
| Hannity | 218 | 230 | 226 | 7,602 | 7,890 |
| The Five | 235 | 236 | 219 | 8,604 | 8,122 |
| Fox News Sunday | 52 | 53 | 52 | 9,295 | 9,098 |
| Special Report | 12 | 154 | 233 | 1,539 | 1,559 |
| Your World | 153 | 279 | 172 | 1,022 | 1,379 |

Special Report's many new pages tend to be short segments. The O'Reilly Factor contributes 184 pages in 2016, 37 in 2017 and none in 2018. The Ingraham Angle contributes 0, 30 and 215. A combined series changes even if every program's own language stays constant.

## Which label is right?

The 22,503 inclusive pages split into 21,106 tag agreements, 867 Hannity & Colmes pages sharing a Hannity tag, 341 conflicts, 48 missing tags and 141 unresolved notices. Treat the tag as discovery metadata. Of 237 dialogue pages carrying the Cost of Freedom tag, 235 name a different recognized show, including 34 Ingraham Angle, 33 Tucker Carlson Tonight, 32 Hannity, 32 Special Report and 30 The Five. These pages differ from the 1,293 edited recaps with a Cost of Freedom disclaimer.

For example, [this Fox page](https://www.foxnews.com/transcript/bret-baier-on-the-death-of-justice-ginsburg-she-was-quite-a-figure) concerns Bret Baier but opens with Martha MacCallum on The Story. A title can refer to a guest. The new program field uses an explicit vocabulary applied to the notice. It does not force a match to a show based on a host surname. Check conflict cases against the speech and captions before making host-level claims.

## What changed after V3.0?

- All 22,423 V3.0 dialogue texts survive unchanged in `transcripts.parquet`. All 80 additions came from review. They include 76 rush, three partial and one full notice. Their prefixes, speech and suffixes reassemble to the earlier text after ignoring whitespace. The MacCallum page above now preserves her greeting even though the first label begins at character 759. The change removes 95 words of non-dialogue material from that 10,517-word source.
- Abbreviated month parsing filled 384 air dates. A further 180 pages still lack dates. Of the dated pages, 19 are indexed more than a day before airing and 222 more than 30 days after. The [Rand Paul page](https://www.foxnews.com/transcript/sen-paul-politicization-of-russia-investigation-concerning) has a March 20, 2007 index date and a March 20, 2018 notice. Preserve this discrepancy. Do not assume either source is always right.
- Every inclusive dialogue text is unique after whitespace normalization. That misses near duplicates. The cross-date check found 26 pages where at least 80% of distinct eight-word phrases recur in another page, including the February 7 and 8, 2022 Five pages. The internal check flagged nine pages where at least 10% of eight-word windows repeat. The December 30, 2020 Special Report page contains a sign-off followed by a second rush notice and the anchor's opening again. All 35 flagged pages and one with a residual rights footer are outside the screened table. A legitimate excerpt or rebroadcast can fail this test. The [dictionary](build.md) explains where short overlaps can escape it.
- Among 46,722 candidate URLs there are 22,503 dialogue pages, 1,293 recaps and 22,926 additional pages. The manifest also accounts for 43,587 empty files, 218 missing files, eight ambiguous filename matches and 21,613 alternate copies. The [original audit](README.md) explains why source selection changed.

### Known omissions

Among excluded review pages, 147 have two simple uppercase speaker labels each appearing at least three times. Eight also mention “transcript” in the first 180 characters. Reading the openings and endings shows transcript material in all eight. They remain intact in `additional.parquet`. These URL suffixes identify them under `/transcript/`.

| Reason for review | URL suffix |
|---|---|
| Host credit uses C0-HOST with a zero | did-memogate-force-rathers-resignation |
| Correction before the program | exclusive-cia-director-john-brennan-provides-insight-into-agency-overhaul-to-face-modern-threats |
| Promotion and unlabeled introduction | kids-and-their-drug-questions |
| Promotion and editorial introduction | moore-bush-didnt-tell-the-truth |
| Guest host credit | transcript-judiciary-panel-senators-on-fox-news-sunday |
| Guest host credit | transcript-sen-arlen-specter-on-fns |
| Nonstandard host credit | transcript-william-jefferson-clinton-on-fox-news-sunday |
| Promotion and unlabeled introduction | will-pres-bush-support-a-constitutional-amendment-defining-marriage |

The same repeated-label check flags 292 commentaries and 115 other pages. Quoted clips can trigger it. The audit is targeted and does not yield population estimates of classification accuracy.

## Independent checks against broadcasts

All 3,944 titles agree with the expected program, station and date. The second extraction reproduced all 3,944 whitespace-token sequences, including empty results. That validates extraction from the saved pages. It cannot tell whether the source captions were accurate.

The Five panel has 3,318 nonempty recordings (23,657,770 words) out of 3,396. Of the 78 empty pages, 64 are in 2015. The other-show sample has 544 nonempty recordings (3,884,446 words) out of 548. A sample with no caption-quality flags includes 3,286 and 532 respectively. This is a screening recommendation, not a claim that every word is correct.

The [September 28, 2011 recording](https://archive.org/details/FOXNEWS_20110928_210000_The_Five) has 7,965 words but its opening is visibly garbled. Just 9.8% of its alphabetic tokens are in a list of 20 common English words, compared with a median of 30.3% across nonempty Five caption texts. All 22 low-share flags across shows occur in 2011. By contrast the [January 13, 2017 recording](https://archive.org/details/FOXNEWSW_20170113_220000_The_Five) contains 21,613 words because its listed duration exceeds three hours. Inspect the flags before treating recordings as single episodes.

### Do the words match?

For every available web page and sampled recording of the same program on the notice date, count shared five-word phrases. Compare the count with the largest count for up to four nearest other dates of that program. The same date wins 2,726 of 2,825 comparisons. In 2,698 it also matches at least 10% of distinct web phrases. That second criterion is a diagnostic threshold. The remaining comparisons can reflect anchor introductions, reruns, speech from adjacent programs, transcription differences, partial coverage or incorrect labels and dates.

| Program | Pairs | Same day wins | Wins with at least 10% overlap |
|---|---:|---:|---:|
| The Five | 2,232 | 2,173 | 2,170 |
| Special Report | 82 | 73 | 63 |
| Your World | 77 | 72 | 71 |
| Hannity | 71 | 65 | 63 |
| The Ingraham Angle | 59 | 51 | 50 |
| Tucker Carlson Tonight | 58 | 55 | 49 |
| Fox News Sunday | 36 | 32 | 32 |

The same date wins for 2,451 of 2,520 pairs where tag and notice agree and 275 of 305 where they conflict. All 20 program groups appear in `caption_summary.csv`. These are pair counts. The Five dominates, and other shows deliberately oversample disputed pages. A strong match supports the notice identification. These numbers cannot estimate archive-wide accuracy or prove that the tagged alternative never aired the segment.

For a concrete failure, the March 12 and March 13, 2018 Ingraham Angle pages share over 98% of their eight-word sequences. Of 7,737 distinct five-word phrases on the [March 12 page](https://www.foxnews.com/transcript/republicans-react-to-pa-18-special-election), only 12 match [March 12 captions](https://archive.org/details/FOXNEWSW_20180313_020000_The_Ingraham_Angle). The same page shares 5,815 with [March 13 captions](https://archive.org/details/FOXNEWSW_20180314_020000_The_Ingraham_Angle). The recording identifiers use UTC. Both pages are set aside in the conservative screen. The comparison preserves the evidence for choosing a date without rewriting Fox's notice.

## Reproduction

Follow the [build guide](build.md). The source check compares every manifest key and source hash against a separate archive scan. The independent checks recompute dates' publication lags, word counts, text hashes, recording links and annual counts. See [V3.0 checks](https://github.com/notnews/fox_news_transcripts/blob/b1ec61b/audit/validity.md) for the earlier seven-pair caption test and the historical release's isolated rebuild.
