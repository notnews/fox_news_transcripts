# Historical sitemap recovery pilot

On December 19, 2026 I compared pages 204–269 of the [Fox article sitemap](https://www.foxnews.com/sitemap.xml) with the complete V3.1 discovery manifest. Pages were chosen after looking at historical import batches. Modification dates do not identify publication dates. Sitemap pagination shifts, URLs repeat, and the slice is deliberately enriched for old material.

The 226,581 distinct paths under /story/ and /transcript/ include all four known missing examples from the selection table. None of the /story/ paths occur verbatim in the manifest. Of 1,549 /story/ paths starting with transcript-, 779 have a final URL component already present elsewhere and 770 do not. For /transcript/ the corresponding counts are 1,484 and 39. A matching URL component can indicate an alias. Neither match nor mismatch establishes text identity.

I sorted the 768 remaining unmatched transcript-title stories after excluding two positive controls by SHA-256 of their path and took the first 30. Two returned HTTP 404. On the 28 available pages the current cleaner marked ten as dialogue and 18 as other. The sample spans multiple years including years before 2003. These are provisional labels only.

- [Bush in Pennsylvania](https://www.foxnews.com/story/transcript-and-video-bush-in-pa) passed the notice and speaker checks, even though the notice identifies campaign remarks. A scan of the V3.1 inclusive prefixes found no matches for the narrow pattern `transcript of .{0,65}(remarks|speech|campaign event|address to|press conference)` ignoring case. That does not rule out other wording.
- [Gephardt on Fox News Sunday](https://www.foxnews.com/story/transcript-congressman-richard-gephardt-on-fox-news-sunday) identifies September 14, 2003 and Tony Snow. The opening uses “transcribed excerpt” and the current cleaner missed it.
- [Hannity & Colmes](https://www.foxnews.com/story/transcript-vice-admiral-thad-allen-talks-with-hannity-colmes) has the familiar partial transcript notice and passed.

Do not append these rows to the release. Require evidence of a Fox program or interview, reconcile dates, check page boundaries and compare the recovered text against the entire archive before counting additions. The two Hannity controls lack a transcript title, so this screen will also miss relevant stories.

## Reproduce

The cache is under `data/audit/recovery/`. Each numbered XML file comes from the matching URL in `sources.csv`. The HTML files use the last path component plus .html. Run `uv run python -m pipeline.recovery.recovery` to reconstruct the inventory and pilot from cached inputs. Absent HTML remains visible. For a fresh snapshot use a clean cache in a separate checkout because page numbers drift.

```sh
mkdir -p data/audit/recovery
for i in $(seq 204 269); do
  curl -fsSL --retry 2 "https://www.foxnews.com/sitemap.xml?type=articles&page=$i" -o "data/audit/recovery/$i.xml" || exit 1
done
uv run python -m pipeline.recovery.recovery
tail -n +2 data/audit/recovery/pilot.csv | cut -d, -f1 | while read -r item; do
  if [[ "$item" =~ ^/story/transcript-[a-z0-9-]+$ ]]; then
    curl -fsSL "https://www.foxnews.com$item" -o "data/audit/recovery/${item##*/}.html"
  fi
done
uv run python -m pipeline.recovery.recovery
```

## Full candidate pass

Run `make fetch-recovery` with the frozen inventory to fetch public pages. It stores one hashed gzip JSON per path in `data/audit/recovery/raw/`. The 809 unmatched title and path candidates include two positive controls. The other two controls bring the total to 811. The hash covers response bytes after HTTP decompression. Successful requests and HTTP 404 or 410 responses are checkpointed. To check availability again use a new cache. Never infer absence at publication from a later HTTP error.

With V3.1 in `data/pile/` and the selection tables built, run `make recovery` offline. The resulting files under `data/audit/recovery/` have the same research handling restrictions as the main data. Preserve the cache and inventory. Hashes in `manifest.json` identify the input and output snapshots.

1. `sources.parquet` records the requested path, fetch time, status, final and canonical URLs, hash, title, published date from the site's time element, and article paragraphs. The raw HTML remains in the cache. A blank article body or canonical mismatch goes to review.
2. `classified.parquet` retains the original opening and proposed text. A notice must name a single recognized program and an unambiguous full date. The opening can say “transcribed excerpt” or “excerpt from.” We accept the punctuation in “July, 8 2003” and leave absent years unresolved. Keep dated 2003–24 pages with 0–30 days of publication lag, at least 40 words and two distinct speaker labels. Labels are evidence of dialogue, not a count of distinct people. For Fox News Sunday require a Sunday. Other weekday anomalies remain visible. Preserve unlabeled introductions after the notice. Strip standalone promotional lines, transcription footers and parenthesized search markers. Flag unresolved boilerplate and internal repetition.
3. Run the [duplicate pipeline](duplicates.md) with the classified pages as queries and all 22,503 V3.1 inclusive texts as the reference. The reference option skips comparisons within the reference. For a whole copy or contained excerpt, withhold candidates linked to a reference page, an ineligible page or a different program or date. Among eligible pages for the same show and date prefer the longer page with a direct match. Break length ties by URL. The ledger records the retained parent. A shared passage alone does not remove a page.
4. `decisions.csv` has every URL. `no_program` means the rule did not recognize a unique program in a notice. This includes speeches and some real interviews. `recovered.parquet` includes only retained rows. `show_dates.csv` groups their URLs against the frozen coverage table. A day outside the frame does not fill a measured gap. The units are web texts and dates with at least one page, never complete episodes.

After `make duplicates` and `make recovery`, run `make combine-recovery` to create a local derivative. `analysis.parquet` keeps the original URL, source group, notice show, air date, published date, tag comparison where available, number of removed search markers, whitespace word count, normalized whitespace SHA-256 text ID and cleaned text. Follow each URL back to its source for full provenance. Source groups separate the released dialogue URLs, caption restorations and sitemap recoveries. Published dates take the calendar portion of each source timestamp without timezone conversion. `publication_month.csv` groups by publication month, show and source. Sum words and counts before dividing to pool means. `analysis.json` records counts and checksums. No original file is replaced.

## Results on the December 19 snapshot

Of 811 paths, 95 returned HTTP 404 and two returned empty article bodies. The classifier set aside 224 pages without a recognized program notice, 58 outside the target period, 16 for quality, ten for dates and one for boundaries. Among 405 candidates, eight were shorter or equivalent same-day versions and 17 were withheld for overlap review. The 380 retained texts add 947,521 words. They represent 333 show dates, including 114 previously unrepresented dates in the frozen frame, 14 dates already represented and 205 outside the frame.

The combined derivative has 22,856 texts and 87,604,488 words. It includes 22,467 released dialogue URLs and nine caption restorations. It removes 686 inline search markers from released dialogue and 382 from recoveries. Of the 380 additions, 145 are Fox News Sunday, 90 Fox News Watch, 81 The Big Story with John Gibson and 36 The Beltway Boys. A few shows dominate the gains. Comparing language over time still requires controlling for program composition.

Publication year 2003 rises from 358 to 392 pages. The notice air year count rises from 395 to 430, still subject to historical date errors. The six-program proxy gains 26 represented days, from 256 to 282 of 1,357. This sensitivity measure counts a day with one excerpt. It cannot estimate the fraction of airtime recovered.
