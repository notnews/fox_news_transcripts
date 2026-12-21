.PHONY: duplicates selection

duplicates:
	uv run --frozen --group duplicates python -m pipeline.duplicates.duplicates --input data/pile/transcripts.parquet --out data/audit/duplicates
	uv run --frozen --group duplicates python -m pipeline.duplicates.resolve_duplicates

.PHONY: check-duplicates
check-duplicates:
	uv run --frozen --group duplicates python -m pipeline.duplicates.check_duplicates

selection:
	uv run --frozen python -m pipeline.coverage.selection

.PHONY: fetch-recovery recovery
RECOVERY = data/audit/recovery

fetch-recovery:
	uv run --frozen python -m pipeline.recovery.fetch_recovery

recovery:
	uv run --frozen python -m pipeline.recovery.extract_recovery
	uv run --frozen python -m pipeline.recovery.classify_recovery
	uv run --frozen --group duplicates python -m pipeline.duplicates.duplicates --input $(RECOVERY)/classified.parquet --reference data/pile/transcripts.parquet --out $(RECOVERY)
	uv run --frozen python -m pipeline.recovery.recovery_results

.PHONY: combine-recovery
combine-recovery:
	uv run --frozen python -m pipeline.recovery.combine_recovery

.PHONY: fetch-stories stories
STORIES = $(RECOVERY)/ordinary

fetch-stories:
	uv run --frozen python -m pipeline.recovery.story_frame

stories:
	uv run --frozen python -m pipeline.recovery.story_results parse
	uv run --frozen --group duplicates python -m pipeline.duplicates.duplicates --input $(STORIES)/classified.parquet --reference data/pile/transcripts.parquet $(RECOVERY)/recovered.parquet --out $(STORIES)
	uv run --frozen python -m pipeline.recovery.story_results resolve
	uv run --frozen python -m pipeline.history.story_coverage
	uv run --frozen python -m pipeline.recovery.retry_ledger
	uv run --frozen python -m pipeline.history.speaker_evidence
	uv run --frozen python -m pipeline.history.verify_stories

.PHONY: fetch-wayback
fetch-wayback:
	uv run --frozen --group wayback python -m pipeline.recovery.wayback_recovery

.PHONY: broadcast-audit
broadcast-audit:
	uv run --frozen python -m pipeline.coverage.extended_days
	uv run --frozen python -m pipeline.history.interviews collect
	uv run --frozen --group duplicates python -m pipeline.duplicates.duplicates --input data/audit/broadcast/leads.parquet --reference $(STORIES)/analysis.parquet --out data/audit/broadcast
	uv run --frozen python -m pipeline.history.interviews review
	uv run --frozen python -m pipeline.history.sunday

.PHONY: fetch-show-tags diagnose-shows
fetch-show-tags:
	uv run --frozen python -m pipeline.recovery.show_search search
	uv run --frozen python -m pipeline.recovery.show_search collect

diagnose-shows:
	uv run --frozen python -m pipeline.history.show_diagnosis parse
	uv run --frozen --group duplicates python -m pipeline.duplicates.duplicates --input data/audit/broadcast/shows/novel.parquet --reference data/audit/broadcast/analysis.parquet --out data/audit/broadcast/shows
	uv run --frozen python -m pipeline.history.show_diagnosis resolve

.PHONY: check-show-slots
check-show-slots:
	uv run --frozen --with ../archive_news_cc python -m pipeline.coverage.slot_checks collect
	uv run --frozen --with ../archive_news_cc python -m pipeline.coverage.slot_checks compare

SCAN = data/audit/broadcast/shows/scan

.PHONY: scan-sitemaps scan-texts check-report
scan-sitemaps:
	uv run --frozen python -m pipeline.recovery.sitemap_scan scan
	uv run --frozen python -m pipeline.recovery.sitemap_scan tags
	uv run --frozen python -m pipeline.recovery.sitemap_scan inventory
	uv run --frozen python -m pipeline.recovery.sitemap_scan collect

scan-texts:
	uv run --frozen python -m pipeline.recovery.scan_results parse
	uv run --frozen --group duplicates python -m pipeline.duplicates.duplicates --input $(SCAN)/classified.parquet --reference data/audit/broadcast/analysis.parquet data/audit/broadcast/shows/reviewed_supplement.parquet --out $(SCAN)
	uv run --frozen python -m pipeline.recovery.scan_results review

check-report:
	uv run --frozen python -m pipeline.coverage.report_scan
	uv run --frozen --with ../archive_news_cc python -m pipeline.coverage.report_slots collect
	uv run --frozen --with ../archive_news_cc python -m pipeline.coverage.report_slots compare
	uv run --frozen python -m pipeline.coverage.report_matches
	uv run --frozen python -m pipeline.coverage.report_days
	uv run --frozen python -m pipeline.coverage.telecasts
	uv run --frozen python -m pipeline.coverage.calendar_bundle

.PHONY: calendar
calendar:
	uv run --frozen python -m pipeline.coverage.report_days
	uv run --frozen python -m pipeline.coverage.telecasts
	uv run --frozen python -m pipeline.coverage.calendar_bundle

.PHONY: history
history: calendar
	uv run --frozen python -m pipeline.history.history
	uv run --frozen python -m pipeline.history.date_evidence
	uv run --frozen python -m pipeline.history.history_texts
	uv run --frozen python -m pipeline.coverage.calendar_bundle --history
