"""Background daemon runner orchestrating StreetEasy-exclusive scraping, live link verification, Gemini Vision ranking, and Telegram alerts."""

from __future__ import annotations

import asyncio
import html
import json
import logging
import os
import signal
import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

import httpx

from src.bot import (
    NYC_TZ,
    TelegramAgentBot,
    format_nyc_timestamp,
    format_telegram_alert_html,
)
from src.config import AgentConfig
from src.evaluator import GeminiListingEvaluator
from src.filters import prefilter_listing
from src.health import HealthCheckServer, start_health_server_from_env
from src.models import EvaluatedListing, Listing
from src.scrapers import (
    BaseScraper,
    MockUESScraper,
    StreetEasyUESScraper,
)
from src.scrapers.base import canonicalize_nyc_address_key, infer_nyc_floor_from_unit
from src.storage import StorageBackend, create_storage_backend

logger = logging.getLogger(__name__)

MAX_CALIBRATION_GEMINI_EVALS = 20
DAILY_DIGEST_EARLIEST_HOUR_NYC = 8
FAILURE_ALERT_THRESHOLD = 2
FAILURE_ALERT_COOLDOWN_HOURS = 12


def _format_error_code(exc: Exception) -> str:
    """Return a compact, safe error code (including HTTP status when available) for /healthz."""
    if isinstance(exc, httpx.HTTPStatusError) and exc.response is not None:
        return f"HTTPStatusError:{exc.response.status_code}"
    return type(exc).__name__


def _calibration_candidate_priority(listing: Listing) -> tuple[int, ...]:
    """
    Pre-rank Stage-1 qualifying StreetEasy listings before detail enrichment & Gemini Vision
    so calibration evaluates the highest-potential UES family homes first while still
    marking 100% of active StreetEasy inventory as seen.
    """
    floor_num, _ = infer_nyc_floor_from_unit(listing.unit, listing.floor_info)
    eff_floor = floor_num if floor_num is not None else 8
    am_text = f"{' '.join(listing.amenities)} {listing.description}".lower()
    has_wd = 1 if ("washer" in am_text or "w/d" in am_text) else 0
    is_luxury = (
        1
        if ("condo" in am_text or "new development" in am_text or "doorman" in am_text)
        else 0
    )
    has_media = len(listing.floorplan_urls) * 2 + min(4, len(listing.image_urls))
    prime_hood = (
        1 if listing.neighborhood in ("Carnegie Hill", "Lenox Hill", "Yorkville") else 0
    )
    return (
        1 if eff_floor >= 10 else (0 if eff_floor >= 6 else -1),
        has_wd,
        int(round(listing.bathrooms * 10)),
        is_luxury,
        listing.sqft or 0,
        eff_floor,
        prime_hood,
        has_media,
    )


@dataclass
class ScanCycleReport:
    """Metrics produced by a single scrape-filter-evaluate-rank-notify cycle."""

    scraped_count: int = 0
    already_seen_count: int = 0
    prefilter_rejected_count: int = 0
    gemini_evaluated_count: int = 0
    below_threshold_count: int = 0
    high_conviction_alerts_sent: int = 0


class UESRentalAgentRunner:
    """Continuous background service coordinating StreetEasy scraper, link verifier, Gemini Vision evaluator, storage, and Telegram bot."""

    def __init__(
        self,
        config: AgentConfig,
        storage: StorageBackend | None = None,
        scrapers: list[BaseScraper] | None = None,
        health_server: HealthCheckServer | None = None,
    ) -> None:
        self.config = config
        self.storage = storage or create_storage_backend(config)
        self.evaluator = GeminiListingEvaluator(config=config, storage=self.storage)

        if scrapers is not None:
            self.scrapers = scrapers
        elif config.enable_demo_mode:
            self.scrapers = [MockUESScraper()]
        else:
            # StreetEasy-exclusive apartment sourcing (no Craigslist / secondary portals)
            self.scrapers = [StreetEasyUESScraper()]

        self.bot = TelegramAgentBot(
            config=config,
            storage=self.storage,
            evaluator=self.evaluator,
            on_manual_scan=self._manual_scan_From_telegram,
            on_calibrate=self._calibrate_from_telegram,
        )
        self._health_server = health_server
        self._scan_lock = asyncio.Lock()
        self._stop_event = asyncio.Event()
        self._last_scan_at: str | None = None
        self._last_scan_scraped: int = 0
        self._consecutive_failed_scans: int = 0
        self._last_provider_trace: str = ""
        self._last_error_code: str = ""
        self._last_failure_alert_mono: float = 0.0

    def _sync_health_state(self, startup_stage: str | None = None) -> None:
        if self._health_server is not None:
            self._health_server.update(
                startup_stage=startup_stage,
                last_scan_at=self._last_scan_at,
                last_scan_scraped=self._last_scan_scraped,
                consecutive_failed_scans=self._consecutive_failed_scans,
                last_provider_trace=self._last_provider_trace,
                last_error_code=self._last_error_code,
            )

    def _get_live_streeteasy_scraper(self) -> StreetEasyUESScraper | None:
        for scraper in self.scrapers:
            if isinstance(scraper, StreetEasyUESScraper):
                return scraper
        return None

    async def _manual_scan_From_telegram(self) -> dict[str, int]:
        report = await self.run_scan_cycle(is_automatic=False)
        return {
            "scraped_count": report.scraped_count,
            "already_seen_count": report.already_seen_count,
            "prefilter_rejected_count": report.prefilter_rejected_count,
            "gemini_evaluated_count": report.gemini_evaluated_count,
            "below_threshold_count": report.below_threshold_count,
            "high_conviction_alerts_sent": report.high_conviction_alerts_sent,
        }

    async def _calibrate_from_telegram(self) -> dict[str, int]:
        return await self.run_calibration_batch()

    async def collect_candidates(
        self,
        stop_if_seen_ids: set[str] | None = None,
        stop_if_seen_addr_keys: set[str] | None = None,
    ) -> list[Listing]:
        """Sync live criteria into StreetEasy scraper, fetch active listings, and deduplicate."""
        criteria = await asyncio.to_thread(self.storage.get_criteria_profile)
        tasks = []
        for scraper in self.scrapers:
            if isinstance(scraper, StreetEasyUESScraper):
                scraper.update_search_parameters(
                    min_bedrooms=criteria.min_bedrooms,
                    min_bathrooms=criteria.min_bathrooms,
                    max_monthly_rent=criteria.max_monthly_rent,
                )
                tasks.append(
                    scraper.fetch_listings(
                        stop_if_seen_ids=stop_if_seen_ids,
                        stop_if_seen_addr_keys=stop_if_seen_addr_keys,
                    )
                )
            else:
                tasks.append(scraper.fetch_listings())

        results = await asyncio.gather(*tasks, return_exceptions=True)

        merged: dict[str, Listing] = {}
        seen_batch_addr_keys: set[str] = set()
        for scraper, res in zip(self.scrapers, results):
            if isinstance(res, Exception):
                logger.error("[%s] Scraper raised exception: %s", scraper.source_name, res)
                continue
            for item in res:
                addr_key = canonicalize_nyc_address_key(item.address, item.unit, item.url)
                if item.listing_id in merged or (addr_key and addr_key in seen_batch_addr_keys):
                    continue
                merged[item.listing_id] = item
                if addr_key:
                    seen_batch_addr_keys.add(addr_key)

        return list(merged.values())

    async def _enrich_and_verify_batch(self, listings: list[Listing]) -> list[Listing]:
        """
        Verify each candidate URL is a live, active StreetEasy page (filtering out 404/off-market links)
        and enrich with full broker description, amenities, 1500px floorplan, and gallery photos.
        """
        se_scraper = self._get_live_streeteasy_scraper()
        if se_scraper is None or not listings:
            return listings

        sem = asyncio.Semaphore(4)
        verified: list[Listing | None] = [None] * len(listings)

        async with httpx.AsyncClient(timeout=20.0, follow_redirects=True) as client:
            async def _worker(idx: int, item: Listing) -> None:
                async with sem:
                    ok = await se_scraper.enrich_and_verify_listing(item, client=client)
                    if ok:
                        verified[idx] = item

            await asyncio.gather(*(_worker(i, l) for i, l in enumerate(listings)))

        return [item for item in verified if item is not None]

    async def run_calibration_batch(
        self, limit: int | None = None, dry_run: bool = False
    ) -> dict[str, int]:
        """
        StreetEasy-Exclusive Live-Verified Calibration Workflow (Startup v3 or on-demand /calibrate):
        1. Scrapes all currently active StreetEasy UES 3+ BR inventory via dual cloud providers.
        2. Aborts safely (without marking calibration complete) if < 5 live listings were fetched.
        3. Wipes stale/mock/legacy listing records while preserving 100% of user feedback memory.
        4. Verifies live detail links + enriches floorplans/photos/descriptions on top candidates,
           evaluates via Gemini 3.6 Vision, and baselines 100% of active StreetEasy inventory as SEEN.
        5. Sends ONLY the Top `limit` (default 10) highest-scoring active StreetEasy listings to Telegram
           for [ YES 👍 ] / [ NO 👎 ] calibration rating, then switches to New-Listings-Only mode.
        """
        async with self._scan_lock:
            criteria = await asyncio.to_thread(self.storage.get_criteria_profile)
            batch_limit = limit or criteria.calibration_batch_size

            if not dry_run:
                await self.bot.send_info_message(
                    f"🎯 <b>Starting StreetEasy Top-{batch_limit} Calibration</b>\n"
                    "Fetching all currently active <b>StreetEasy</b> UES 3+ BR listings, verifying live links "
                    "&amp; floorplans, scoring with Gemini 3.6 Vision, and selecting the "
                    f"<b>{batch_limit} best active apartments</b> for you to rate..."
                )

            candidates = await self.collect_candidates()
            if not dry_run and len(candidates) < 5:
                logger.warning(
                    "Calibration aborted: StreetEasy scrape returned only %d listings; will retry.",
                    len(candidates),
                )
                await self.bot.send_info_message(
                    f"⚠️ <b>StreetEasy Temporarily Rate-Limited ({len(candidates)} listings returned)</b>\n"
                    "Calibration was <b>not</b> marked complete so no partial/stale batch is sent. "
                    "Tap <b>/calibrate</b> in a minute or wait for the automatic retry."
                )
                return {
                    "scraped_count": len(candidates),
                    "newly_evaluated": 0,
                    "baselined_total": 0,
                    "calibration_sent": 0,
                }

            # Remove only non-StreetEasy / mock rows while preserving all existing StreetEasy seen records.
            purged = await asyncio.to_thread(self.storage.purge_non_streeteasy_listings)
            if purged > 0:
                logger.info(
                    "Purged %d non-StreetEasy/mock listing rows prior to calibration.",
                    purged,
                )

            seen_ids, seen_addr_keys = await asyncio.to_thread(
                self.storage.get_seen_identifiers
            )
            newly_evaluated = 0
            baselined_count = 0

            stage1_passed: list[Listing] = []
            for listing in candidates:
                addr_key = canonicalize_nyc_address_key(listing.address, listing.unit, listing.url)
                if listing.listing_id in seen_ids or (addr_key and addr_key in seen_addr_keys):
                    continue

                seen_ids.add(listing.listing_id)
                if addr_key:
                    seen_addr_keys.add(addr_key)

                verdict = prefilter_listing(
                    listing=listing,
                    min_bedrooms=criteria.min_bedrooms,
                    max_monthly_rent=criteria.max_monthly_rent,
                    criteria=criteria,
                )
                if not verdict.passed:
                    await asyncio.to_thread(
                        self.storage.save_baseline_seen_listing, listing, verdict.reason
                    )
                    baselined_count += 1
                    continue

                stage1_passed.append(listing)

            # Prioritize strongest StreetEasy candidates for live detail enrichment + Gemini Vision
            # while marking 100% of remaining active StreetEasy listings as baseline-seen.
            stage1_passed.sort(key=_calibration_candidate_priority, reverse=True)
            eval_cap = max(batch_limit * 2, MAX_CALIBRATION_GEMINI_EVALS)
            top_candidates = stage1_passed[:eval_cap]
            overflow_candidates = stage1_passed[eval_cap:]

            for overflow_listing in overflow_candidates:
                await asyncio.to_thread(
                    self.storage.save_baseline_seen_listing,
                    overflow_listing,
                    "Baselined active StreetEasy inventory during initial calibration",
                )
                baselined_count += 1

            # Verify live StreetEasy detail URLs & enrich with full floorplans, photos, and broker descriptions
            verified_candidates = await self._enrich_and_verify_batch(top_candidates)

            eval_sem = asyncio.Semaphore(2)
            eval_results: list[tuple[Listing, object] | None] = [None] * len(verified_candidates)

            async def _eval_worker(idx: int, item: Listing) -> None:
                async with eval_sem:
                    if idx > 0 and self.config.gemini_api_key:
                        await asyncio.sleep(0.8)
                    ev_res = await asyncio.to_thread(self.evaluator.evaluate_listing, item)
                    eval_results[idx] = (item, ev_res)

            if verified_candidates:
                await asyncio.gather(
                    *(_eval_worker(i, cand) for i, cand in enumerate(verified_candidates))
                )

            for pair in eval_results:
                if pair is None:
                    continue
                listing, evaluation = pair
                newly_evaluated += 1
                await asyncio.to_thread(
                    self.storage.save_evaluated_listing,
                    EvaluatedListing(listing=listing, evaluation=evaluation, alerted=False),
                )

            all_evaluated = await asyncio.to_thread(
                self.storage.get_top_evaluated_listings, 80
            )
            feedback_rows = await asyncio.to_thread(self.storage.get_all_feedback, 200)
            voted_ids = {f.listing_id for f in feedback_rows}
            unalerted_pool = [
                item
                for item in all_evaluated
                if not item.alerted and item.listing.listing_id not in voted_ids
            ]
            pool = (
                unalerted_pool
                if len(unalerted_pool) >= batch_limit
                else [item for item in all_evaluated if item.listing.listing_id not in voted_ids]
            )
            pool.sort(
                key=lambda item: (
                    item.evaluation.passes_qualifying_criteria(
                        require_open_island=criteria.require_open_island_kitchen,
                        require_high_light=criteria.require_high_natural_light,
                    ),
                    item.evaluation.overall_score,
                    item.evaluation.kitchen_points,
                    item.evaluation.light_points,
                ),
                reverse=True,
            )
            calibration_batch = pool[:batch_limit]
            total_to_send = len(calibration_batch)

            sent_count = 0
            for rank_idx, evaluated_record in enumerate(calibration_batch, start=1):
                if dry_run:
                    await asyncio.to_thread(
                        self.storage.mark_listing_alerted, evaluated_record.listing.listing_id
                    )
                    sent_count += 1
                else:
                    await self.bot.send_high_conviction_alert(
                        evaluated_record,
                        rank_index=rank_idx,
                        total_qualified=total_to_send,
                        is_calibration=True,
                    )
                    sent_count += 1

            if sent_count > 0:
                latest_criteria = await asyncio.to_thread(self.storage.get_criteria_profile)
                latest_criteria.calibration_completed = True
                latest_criteria.streeteasy_calibration_v2_completed = True
                latest_criteria.streeteasy_calibration_v3_completed = True
                await asyncio.to_thread(self.storage.save_criteria_profile, latest_criteria)

            total_seen_now = len(seen_ids)
            if not dry_run:
                if sent_count > 0:
                    await self.bot.send_info_message(
                        f"✅ <b>StreetEasy Calibration Complete — Top {sent_count} Verified Active Listings Sent</b>\n"
                        f"• 🏢 Active StreetEasy Inventory Baselined as Seen: <b>{total_seen_now} apartments</b>\n"
                        "• 👍/👎 Rate these cards at your pace using <b>[ YES 👍 ]</b> or <b>[ NO 👎 ]</b> to calibrate my scoring &amp; learned rules.\n"
                        "• 🔒 <b>StreetEasy New-Listings-Only Mode Active:</b> Going forward, all existing inventory is skipped and I will <b>only</b> send you brand-new StreetEasy listings!"
                    )
                else:
                    await self.bot.send_info_message(
                        "⚠️ <b>StreetEasy Calibration Warning:</b> No verified active listings could be scored on this run; will retry automatically."
                    )

            logger.info(
                "StreetEasy calibration batch finished: scraped=%d, verified_evaluated=%d, baselined=%d, calibration_sent=%d",
                len(candidates),
                newly_evaluated,
                baselined_count,
                sent_count,
            )
            return {
                "scraped_count": len(candidates),
                "newly_evaluated": newly_evaluated,
                "baselined_total": total_seen_now,
                "calibration_sent": sent_count,
            }

    async def run_scan_cycle(
        self,
        dry_run: bool = False,
        is_automatic: bool = False,
        now_utc: datetime | None = None,
    ) -> ScanCycleReport:
        """
        Execute a complete StreetEasy scan cycle (New-Listings-Only Mode):
        1. Scrape active StreetEasy UES candidates.
        2. Skip any listing already seen by ID or canonical NYC address+unit key.
        3. Filter brand-new listings against the user's live SearchCriteriaProfile (Stage 1).
        4. Verify live StreetEasy link & enrich detail page (floorplans, photos, description, amenities).
        5. Evaluate & score via Gemini Vision with dynamic feedback memory injection (Stage 2).
        6. Rank qualifying new apartments #1 to #N (capped at max_alerts_per_scan) and send in ranked order.
        7. Persist scan health telemetry and, on automatic scans, send a quiet 1x/day health check-in or outage warning.
        """
        async with self._scan_lock:
            report = ScanCycleReport()
            criteria = await asyncio.to_thread(self.storage.get_criteria_profile)
            seen_ids, seen_addr_keys = await asyncio.to_thread(
                self.storage.get_seen_identifiers
            )
            candidates = await self.collect_candidates(
                stop_if_seen_ids=seen_ids,
                stop_if_seen_addr_keys=seen_addr_keys,
            )
            report.scraped_count = len(candidates)
            logger.info(
                "StreetEasy scan cycle started: %d active UES listings checked", len(candidates)
            )

            new_stage1_passed: list[Listing] = []

            for listing in candidates:
                addr_key = canonicalize_nyc_address_key(listing.address, listing.unit, listing.url)
                if listing.listing_id in seen_ids or (addr_key and addr_key in seen_addr_keys):
                    report.already_seen_count += 1
                    continue

                verdict = prefilter_listing(
                    listing=listing,
                    min_bedrooms=criteria.min_bedrooms,
                    max_monthly_rent=criteria.max_monthly_rent,
                    criteria=criteria,
                )
                if not verdict.passed:
                    report.prefilter_rejected_count += 1
                    logger.info(
                        "[Stage-1 Rejected] %s (%s, %s BR, $%d): %s",
                        listing.display_title,
                        listing.neighborhood,
                        listing.bedrooms,
                        listing.price,
                        verdict.reason,
                    )
                    continue

                new_stage1_passed.append(listing)

            verified_new = await self._enrich_and_verify_batch(new_stage1_passed)
            qualifying_batch: list[EvaluatedListing] = []

            for listing in verified_new:
                addr_key = canonicalize_nyc_address_key(listing.address, listing.unit, listing.url)
                if report.gemini_evaluated_count > 0 and self.config.gemini_api_key:
                    await asyncio.sleep(1.8)

                evaluation = await asyncio.to_thread(self.evaluator.evaluate_listing, listing)
                report.gemini_evaluated_count += 1

                meets_criteria = evaluation.passes_qualifying_criteria(
                    require_open_island=criteria.require_open_island_kitchen,
                    require_high_light=criteria.require_high_natural_light,
                )
                evaluated_record = EvaluatedListing(
                    listing=listing,
                    evaluation=evaluation,
                    alerted=False,
                )
                await asyncio.to_thread(
                    self.storage.save_evaluated_listing, evaluated_record
                )
                seen_ids.add(listing.listing_id)
                if addr_key:
                    seen_addr_keys.add(addr_key)

                if not meets_criteria:
                    report.below_threshold_count += 1
                    logger.info(
                        "[Did Not Meet All Criteria - Score %d/100] %s (%s): %s",
                        evaluation.overall_score,
                        listing.display_title,
                        listing.neighborhood,
                        evaluation.reasoning_summary,
                    )
                    continue

                qualifying_batch.append(evaluated_record)

            qualifying_batch.sort(
                key=lambda item: (
                    item.evaluation.overall_score,
                    item.evaluation.kitchen_points,
                    item.evaluation.light_points,
                ),
                reverse=True,
            )
            capped_batch = qualifying_batch[: criteria.max_alerts_per_scan]

            total_qualifying = len(capped_batch)
            for rank_idx, evaluated_record in enumerate(capped_batch, start=1):
                logger.info(
                    "🏆 [QUALIFYING STREETEASY MATCH — RANK #%d/%d (%d/100 pts)] %s (%s) - $%d/mo",
                    rank_idx,
                    total_qualifying,
                    evaluated_record.evaluation.overall_score,
                    evaluated_record.listing.display_title,
                    evaluated_record.listing.neighborhood,
                    evaluated_record.listing.price,
                )
                if dry_run:
                    print("\n" + "=" * 78)
                    print(
                        format_telegram_alert_html(
                            evaluated_record,
                            rank_index=rank_idx,
                            total_qualified=total_qualifying,
                        )
                    )
                    print("INLINE BUTTONS: [ YES 👍 ]   [ NO 👎 ]")
                    print("=" * 78 + "\n")
                    report.high_conviction_alerts_sent += 1
                else:
                    await self.bot.send_high_conviction_alert(
                        evaluated_record,
                        rank_index=rank_idx,
                        total_qualified=total_qualifying,
                    )
                    report.high_conviction_alerts_sent += 1

            logger.info(
                "Scan cycle finished: scraped=%d, seen=%d, prefilter_rejected=%d, "
                "gemini_evaluated=%d, disqualified=%d, qualifying_ranked_alerts=%d",
                report.scraped_count,
                report.already_seen_count,
                report.prefilter_rejected_count,
                report.gemini_evaluated_count,
                report.below_threshold_count,
                report.high_conviction_alerts_sent,
            )
            await self._record_scan_outcome(
                report=report,
                seen_count=len(seen_ids),
                is_automatic=is_automatic,
                dry_run=dry_run,
                now_utc=now_utc,
            )
            return report

    def _format_interval_label(self) -> str:
        mins = self.config.scan_interval_minutes
        if mins >= 60 and mins % 60 == 0:
            hours = mins // 60
            return f"Every {hours} hour" if hours == 1 else f"Every {hours} hours"
        return f"Every {mins} mins"

    def _compute_next_sleep_seconds(self) -> float:
        """
        Return seconds to wait before the next automatic scan.
        When an automatic scan fails or scrapes 0 listings (e.g., transient shared-IP 429),
        retry quickly (3m -> 10m -> 30m) instead of waiting the full 6-hour interval.
        """
        normal_interval = float(self.config.scan_interval_minutes * 60)
        if self._consecutive_failed_scans <= 0:
            return normal_interval
        backoff_schedule = (180.0, 600.0, 1800.0)
        idx = self._consecutive_failed_scans - 1
        if idx < len(backoff_schedule):
            return min(normal_interval, backoff_schedule[idx])
        return normal_interval

    async def _record_scan_outcome(
        self,
        report: ScanCycleReport,
        seen_count: int,
        is_automatic: bool,
        dry_run: bool,
        now_utc: datetime | None = None,
    ) -> None:
        """Persist scan health telemetry and emit quiet daily check-in or outage warning on automatic scans."""
        now_dt = now_utc or datetime.now(timezone.utc)
        now_iso = now_dt.isoformat()
        now_nyc = now_dt.astimezone(NYC_TZ)
        today_nyc = now_nyc.date().isoformat()

        se_scraper = self._get_live_streeteasy_scraper()
        provider_trace = se_scraper.last_provider_trace if se_scraper else ""
        self._last_provider_trace = provider_trace

        criteria = await asyncio.to_thread(self.storage.get_criteria_profile)
        criteria.last_scan_at = now_iso
        criteria.last_scan_scraped = report.scraped_count
        criteria.last_scan_new_evaluated = report.gemini_evaluated_count
        criteria.last_scan_alerts_sent = report.high_conviction_alerts_sent

        if criteria.scans_today_date == today_nyc:
            criteria.scans_completed_today += 1
        else:
            criteria.scans_today_date = today_nyc
            criteria.scans_completed_today = 1

        if report.scraped_count > 0:
            criteria.consecutive_failed_scans = 0
            criteria.last_scan_error = ""
            self._last_error_code = ""
        else:
            criteria.consecutive_failed_scans += 1
            self._last_error_code = "ZeroListings"
            trace_suffix = f" [{provider_trace}]" if provider_trace else ""
            criteria.last_scan_error = (
                f"StreetEasy returned 0 listings (upstream rate-limit/cooldown){trace_suffix}"
            )

        self._last_scan_at = criteria.last_scan_at
        self._last_scan_scraped = criteria.last_scan_scraped
        self._consecutive_failed_scans = criteria.consecutive_failed_scans
        self._sync_health_state()

        should_send_daily_digest = False
        should_send_failure_alert = False

        if is_automatic and not dry_run:
            if report.scraped_count > 0:
                if report.high_conviction_alerts_sent > 0:
                    # Qualifying match alerts already proved the agent is alive today
                    criteria.last_health_digest_date = today_nyc
                elif (
                    criteria.daily_health_digest_enabled
                    and now_nyc.hour >= DAILY_DIGEST_EARLIEST_HOUR_NYC
                    and criteria.last_health_digest_date != today_nyc
                ):
                    criteria.last_health_digest_date = today_nyc
                    should_send_daily_digest = True
            elif criteria.consecutive_failed_scans >= FAILURE_ALERT_THRESHOLD:
                cooldown_ok = True
                if criteria.last_failure_alert_at:
                    try:
                        prev_dt = datetime.fromisoformat(
                            criteria.last_failure_alert_at.replace("Z", "+00:00")
                        )
                        cooldown_ok = (now_dt - prev_dt) >= timedelta(
                            hours=FAILURE_ALERT_COOLDOWN_HOURS
                        )
                    except Exception:
                        cooldown_ok = True
                if cooldown_ok:
                    criteria.last_failure_alert_at = now_iso
                    self._last_failure_alert_mono = time.monotonic()
                    should_send_failure_alert = True

        try:
            await asyncio.to_thread(self.storage.save_criteria_profile, criteria)
        except Exception as exc:
            logger.warning("Could not persist scan telemetry to storage: %s", exc)

        if should_send_daily_digest:
            ts_label = html.escape(format_nyc_timestamp(now_iso))
            interval_label = html.escape(self._format_interval_label())
            await self.bot.send_info_message(
                "💚 <b>Daily Health Check — Still Watching StreetEasy</b>\n"
                f"• <b>Last Auto Scan:</b> {ts_label}\n"
                f"• <b>Active UES Listings Checked:</b> <b>{report.scraped_count}</b> "
                f"(<b>{report.gemini_evaluated_count}</b> new evaluated, <b>0</b> matched all criteria)\n"
                f"• <b>Seen Inventory Tracked:</b> <b>{seen_count}</b> apartments\n"
                f"• <b>Schedule:</b> {interval_label} <i>(quiet 1×/day check-in; toggle in /criteria)</i>",
                disable_notification=True,
            )
        elif should_send_failure_alert:
            interval_label = html.escape(self._format_interval_label())
            safe_err = html.escape(criteria.last_scan_error)
            await self.bot.send_info_message(
                "⚠️ <b>Automatic Scan Health Warning</b>\n"
                f"• The last <b>{criteria.consecutive_failed_scans}</b> scheduled StreetEasy scans did not fetch live listings.\n"
                f"• <b>Status:</b> {safe_err}\n"
                f"• I will keep retrying automatically ({interval_label.lower()}). Send /status or /scan to inspect.",
                disable_notification=True,
            )

    async def _record_scan_exception(
        self,
        safe_error_summary: str,
        error_code: str = "",
        is_automatic: bool = True,
        now_utc: datetime | None = None,
    ) -> None:
        """
        Persist a safe generic failure state and notify on repeated automatic scan errors.
        Even if the storage backend (e.g., Supabase) is unreachable, still sends a rate-limited
        quiet Telegram outage warning using an in-memory cooldown fallback.
        """
        now_dt = now_utc or datetime.now(timezone.utc)
        now_iso = now_dt.isoformat()
        self._last_scan_at = now_iso
        self._last_scan_scraped = 0
        self._consecutive_failed_scans += 1
        self._last_error_code = error_code or "ScanError"
        self._sync_health_state()

        should_alert = False
        failure_count = self._consecutive_failed_scans
        persisted = False

        try:
            criteria = await asyncio.to_thread(self.storage.get_criteria_profile)
            criteria.last_scan_at = now_iso
            criteria.last_scan_scraped = 0
            criteria.last_scan_new_evaluated = 0
            criteria.last_scan_alerts_sent = 0
            criteria.consecutive_failed_scans += 1
            criteria.last_scan_error = safe_error_summary
            self._consecutive_failed_scans = criteria.consecutive_failed_scans
            self._sync_health_state()
            failure_count = criteria.consecutive_failed_scans

            if is_automatic and criteria.consecutive_failed_scans >= FAILURE_ALERT_THRESHOLD:
                cooldown_ok = True
                if criteria.last_failure_alert_at:
                    try:
                        prev_dt = datetime.fromisoformat(
                            criteria.last_failure_alert_at.replace("Z", "+00:00")
                        )
                        cooldown_ok = (now_dt - prev_dt) >= timedelta(
                            hours=FAILURE_ALERT_COOLDOWN_HOURS
                        )
                    except Exception:
                        cooldown_ok = True
                if cooldown_ok:
                    criteria.last_failure_alert_at = now_iso
                    self._last_failure_alert_mono = time.monotonic()
                    should_alert = True

            await asyncio.to_thread(self.storage.save_criteria_profile, criteria)
            persisted = True
        except Exception as exc:
            logger.warning("Could not persist scan exception telemetry: %s", exc)

        if not persisted and is_automatic and failure_count >= FAILURE_ALERT_THRESHOLD:
            now_mono = time.monotonic()
            if (
                self._last_failure_alert_mono == 0.0
                or (now_mono - self._last_failure_alert_mono)
                >= FAILURE_ALERT_COOLDOWN_HOURS * 3600.0
            ):
                self._last_failure_alert_mono = now_mono
                should_alert = True

        if should_alert:
            interval_label = html.escape(self._format_interval_label())
            await self.bot.send_info_message(
                "⚠️ <b>Automatic Scan Health Warning</b>\n"
                f"• The last <b>{failure_count}</b> scheduled scans encountered an error.\n"
                f"• <b>Status:</b> {html.escape(safe_error_summary)}\n"
                f"• I will keep retrying automatically ({interval_label.lower()}). Send /status to check health.",
                disable_notification=True,
            )

    def request_shutdown(self) -> None:
        """Signal the background daemon loop to exit cleanly."""
        logger.info("Shutdown signal received; stopping background agent...")
        self._stop_event.set()

    async def _handle_health_client(
        self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        """Minimal HTTP health-check responder with strict security headers for Render Free Web Tier."""
        try:
            request_line = await asyncio.wait_for(reader.readline(), timeout=5.0)
            parts = request_line.decode("utf-8", errors="ignore").strip().split(" ")
            method = parts[0].upper() if parts else ""
            raw_target = parts[1] if len(parts) > 1 else "/"
            path = raw_target.split("?", 1)[0]

            for _ in range(64):
                line = await asyncio.wait_for(reader.readline(), timeout=5.0)
                if not line or line in (b"\r\n", b"\n"):
                    break

            security_headers = (
                "X-Content-Type-Options: nosniff\r\n"
                "X-Frame-Options: DENY\r\n"
                "Content-Security-Policy: default-src 'none'; frame-ancestors 'none'\r\n"
                "Permissions-Policy: camera=(), microphone=(), geolocation=()\r\n"
                "Cache-Control: no-store\r\n"
                "Connection: close\r\n"
            )

            if method not in ("GET", "HEAD"):
                body = b'{"error":"Method Not Allowed"}'
                resp = (
                    "HTTP/1.1 405 Method Not Allowed\r\n"
                    "Allow: GET, HEAD\r\n"
                    "Content-Type: application/json\r\n"
                    f"Content-Length: {len(body)}\r\n"
                    f"{security_headers}\r\n"
                ).encode("utf-8") + body
                writer.write(resp)
                await writer.drain()
                return

            if path in ("/", "/health", "/healthz"):
                payload = {
                    "status": "ok",
                    "agent": "ues-family-rental-agent",
                    "source": "StreetEasy",
                    "last_scan_at": self._last_scan_at,
                    "last_scan_scraped": self._last_scan_scraped,
                    "consecutive_failed_scans": self._consecutive_failed_scans,
                    "last_provider_trace": self._last_provider_trace,
                    "last_error_code": self._last_error_code,
                }
                body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
                headers_bytes = (
                    "HTTP/1.1 200 OK\r\n"
                    "Content-Type: application/json\r\n"
                    f"Content-Length: {len(body)}\r\n"
                    f"{security_headers}\r\n"
                ).encode("utf-8")
                resp = headers_bytes if method == "HEAD" else headers_bytes + body
            else:
                body = b'{"error":"Not Found"}'
                headers_bytes = (
                    "HTTP/1.1 404 Not Found\r\n"
                    "Content-Type: application/json\r\n"
                    f"Content-Length: {len(body)}\r\n"
                    f"{security_headers}\r\n"
                ).encode("utf-8")
                resp = headers_bytes if method == "HEAD" else headers_bytes + body

            writer.write(resp)
            await writer.drain()
        except Exception:
            pass
        finally:
            try:
                writer.close()
                await writer.wait_closed()
            except Exception:
                pass

    async def run_forever(self) -> None:
        """
        Start the Telegram Bot listener (for [ YES 👍 ] / [ NO 👎 ] + /actions + /criteria),
        optional Render Free Tier thread-isolated health-check server, and periodic StreetEasy scraper loop.
        """
        loop = asyncio.get_running_loop()
        for sig in (signal.SIGINT, signal.SIGTERM):
            try:
                loop.add_signal_handler(sig, self.request_shutdown)
            except NotImplementedError:
                pass

        owns_health_server = False
        if self._health_server is None:
            started_server = start_health_server_from_env()
            if started_server is not None:
                self._health_server = started_server
                owns_health_server = True

        self._sync_health_state(startup_stage="booting")

        try:
            initial_criteria = await asyncio.to_thread(self.storage.get_criteria_profile)
            self._last_scan_at = initial_criteria.last_scan_at
            self._last_scan_scraped = initial_criteria.last_scan_scraped
            self._consecutive_failed_scans = initial_criteria.consecutive_failed_scans
            self._sync_health_state()
        except Exception as exc:
            logger.debug("Could not preload scan telemetry at startup: %s", exc)

        if self.bot.app is not None:
            logger.info("Starting Telegram Bot polling for inline feedback & training loop...")
            tg_retry_delays = (5.0, 8.0, 10.0, 12.0)
            for tg_attempt in range(len(tg_retry_delays) + 1):
                try:
                    await self.bot.app.initialize()
                    await self.bot.register_bot_commands_menu()
                    await self.bot.app.start()
                    if self.bot.app.updater:
                        await self.bot.app.updater.start_polling(drop_pending_updates=False)
                    break
                except Exception as tg_exc:
                    logger.warning(
                        "Telegram bot startup attempt %d/%d failed (%s); retrying...",
                        tg_attempt + 1,
                        len(tg_retry_delays) + 1,
                        type(tg_exc).__name__,
                    )
                    if tg_attempt < len(tg_retry_delays):
                        await asyncio.sleep(tg_retry_delays[tg_attempt])
        else:
            logger.warning(
                "TELEGRAM_BOT_TOKEN not set; running in headless background scan mode."
            )

        self._sync_health_state(startup_stage="running")

        try:
            while not self._stop_event.is_set():
                try:
                    criteria = await asyncio.to_thread(self.storage.get_criteria_profile)
                    is_calibrated = bool(
                        criteria.calibration_completed
                        and criteria.streeteasy_calibration_v3_completed
                    )
                    if not is_calibrated:
                        existing_seen_ids, _ = await asyncio.to_thread(
                            self.storage.get_seen_identifiers
                        )
                        if len(existing_seen_ids) >= 5:
                            logger.info(
                                "Found %d existing seen apartments in storage — locking New-Listings-Only mode without re-sending calibration.",
                                len(existing_seen_ids),
                            )
                            criteria.calibration_completed = True
                            criteria.streeteasy_calibration_v2_completed = True
                            criteria.streeteasy_calibration_v3_completed = True
                            try:
                                await asyncio.to_thread(
                                    self.storage.save_criteria_profile, criteria
                                )
                            except Exception as save_exc:
                                logger.warning(
                                    "Could not persist calibration lock to storage (%s); continuing scan.",
                                    save_exc,
                                )
                            await self.run_scan_cycle(is_automatic=True)
                        else:
                            logger.info(
                                "Empty baseline detected — running initial Top-%d StreetEasy calibration batch...",
                                criteria.calibration_batch_size,
                            )
                            await self.run_calibration_batch(limit=criteria.calibration_batch_size)
                    else:
                        await self.run_scan_cycle(is_automatic=True)
                except Exception as exc:
                    logger.error("Error in scan/calibration cycle: %s", exc, exc_info=True)
                    await self._record_scan_exception(
                        "Scheduled scan encountered a temporary network or storage error",
                        error_code=_format_error_code(exc),
                        is_automatic=True,
                    )

                sleep_seconds = self._compute_next_sleep_seconds()
                if self._consecutive_failed_scans > 0 and sleep_seconds < float(
                    self.config.scan_interval_minutes * 60
                ):
                    logger.info(
                        "Automatic scan returned 0 listings (consecutive=%d, trace=%s); scheduling quick retry in %.0fs...",
                        self._consecutive_failed_scans,
                        self._last_provider_trace or "none",
                        sleep_seconds,
                    )

                try:
                    await asyncio.wait_for(
                        self._stop_event.wait(), timeout=sleep_seconds
                    )
                except asyncio.TimeoutError:
                    continue
        finally:
            if owns_health_server and self._health_server is not None:
                self._health_server.close()
                self._health_server = None
            if self.bot.app is not None:
                logger.info("Stopping Telegram Bot polling...")
                try:
                    if self.bot.app.updater and self.bot.app.updater.running:
                        await self.bot.app.updater.stop()
                    if self.bot.app.running:
                        await self.bot.app.stop()
                    await self.bot.app.shutdown()
                except Exception as stop_exc:
                    logger.debug("Ignoring Telegram shutdown error: %s", stop_exc)
