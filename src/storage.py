"""Storage & active training memory persistence (Supabase PostgreSQL or Local JSON)."""

from __future__ import annotations

import json
import logging
import os
import tempfile
import threading
import time
import uuid
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Literal

import httpx

from src.config import AgentConfig
from src.models import (
    EvaluatedListing,
    EvaluationResult,
    FeedbackEntry,
    Listing,
    PendingFeedbackPrompt,
    SearchCriteriaProfile,
    utc_now_iso,
)
from src.scrapers.base import canonicalize_nyc_address_key
from src.scrapers.streeteasy import is_known_mock_streeteasy_url

logger = logging.getLogger(__name__)

SYSTEM_CRITERIA_ROW_ID = "__system_criteria_profile__"


def build_listing_snapshot(evaluated: EvaluatedListing) -> dict[str, Any]:
    """Create a compact snapshot of a listing and its evaluation for feedback memory context."""
    listing = evaluated.listing
    ev = evaluated.evaluation
    return {
        "address": listing.display_title,
        "neighborhood": listing.neighborhood,
        "price": listing.price,
        "bedrooms": listing.bedrooms,
        "bathrooms": listing.bathrooms,
        "floor_info": listing.floor_info,
        "overall_score": ev.overall_score,
        "light_score": ev.light_score,
        "kitchen_layout_score": ev.kitchen_layout_score,
        "kitchen_analysis": ev.kitchen_analysis,
        "light_analysis": ev.light_analysis,
        "url": listing.url,
    }


class StorageBackend(ABC):
    """Abstract interface for listing deduplication, score storage, dynamic criteria, and training memory."""

    @abstractmethod
    def is_listing_seen(self, listing_id: str) -> bool:
        """Return True if this listing_id has already been evaluated."""

    @abstractmethod
    def get_seen_identifiers(self) -> tuple[set[str], set[str]]:
        """Return (seen_listing_ids, seen_canonical_address_keys) for fast cross-portal deduplication."""

    @abstractmethod
    def purge_non_streeteasy_listings(self) -> int:
        """Delete any stored listings not sourced from StreetEasy and return count removed."""

    @abstractmethod
    def purge_all_listings_for_recalibration(self) -> int:
        """Clear all stored listing records prior to a fresh StreetEasy recalibration while preserving feedback memory."""

    def save_baseline_seen_listing(self, listing: Listing, reason: str) -> None:
        """
        Mark an existing active listing as baseline-seen without invoking Gemini so it
        will never re-appear as 'new' on future scans.
        """
        stub_eval = EvaluationResult(
            meets_all_criteria=False,
            has_open_island_or_breakfast_bar=False,
            has_high_natural_light=False,
            is_target_ues_location=False,
            passes_learned_feedback_rules=True,
            disqualifiers_detected=[reason],
            overall_score=0,
            kitchen_points=0,
            light_points=0,
            layout_points=0,
            learned_preference_points=0,
            light_analysis="Baselined during calibration pre-filter.",
            kitchen_analysis="Baselined during calibration pre-filter.",
            reasoning_summary=f"Baselined existing listing ({reason}).",
        )
        self.save_evaluated_listing(
            EvaluatedListing(listing=listing, evaluation=stub_eval, alerted=False)
        )

    @abstractmethod
    def save_evaluated_listing(self, evaluated: EvaluatedListing) -> None:
        """Persist an evaluated listing and its Gemini score breakdown."""

    @abstractmethod
    def mark_listing_alerted(
        self, listing_id: str, telegram_message_id: int | None = None
    ) -> None:
        """Mark a listing as having been sent to Telegram."""

    @abstractmethod
    def get_evaluated_listing(self, listing_id: str) -> EvaluatedListing | None:
        """Retrieve a previously evaluated listing by ID."""

    @abstractmethod
    def get_top_evaluated_listings(self, limit: int = 5) -> list[EvaluatedListing]:
        """Return the highest-scoring evaluated listings sorted by overall_score descending."""

    @abstractmethod
    def get_criteria_profile(self) -> SearchCriteriaProfile:
        """Retrieve the user's current active search criteria profile."""

    @abstractmethod
    def save_criteria_profile(self, profile: SearchCriteriaProfile) -> SearchCriteriaProfile:
        """Persist updated search criteria profile."""

    @abstractmethod
    def record_feedback(
        self,
        listing_id: str,
        vote: Literal["YES", "NO"],
        reason: str = "",
        feedback_source: Literal["inline_button", "text_reply", "voice_note"] = "inline_button",
    ) -> FeedbackEntry:
        """Insert or update user feedback ([ YES 👍 ] or [ NO 👎 ] + reason) in training memory."""

    @abstractmethod
    def get_all_feedback(self, limit: int = 100) -> list[FeedbackEntry]:
        """Return chronological feedback entries for dynamic prompt injection."""

    @abstractmethod
    def delete_feedback_entry(self, listing_id: str) -> bool:
        """Delete a feedback entry by listing_id."""

    @abstractmethod
    def set_pending_feedback_prompt(
        self, chat_id: int, listing_id: str, prompt_message_id: int | None = None
    ) -> None:
        """Record that a Telegram chat clicked [ NO 👎 ] and is awaiting a text/voice reason."""

    @abstractmethod
    def get_pending_feedback_prompt(self, chat_id: int) -> PendingFeedbackPrompt | None:
        """Get the active pending feedback prompt for a Telegram chat, if any."""

    @abstractmethod
    def clear_pending_feedback_prompt(self, chat_id: int) -> None:
        """Clear the pending feedback prompt after the user replies with a reason."""

    @abstractmethod
    def get_stats(self) -> dict[str, int]:
        """Return summary statistics (total evaluated, total alerted, yes votes, no votes)."""

    def format_feedback_for_prompt(self, max_entries: int = 50) -> str:
        """
        Format the user's active SearchCriteriaProfile + historical YES/NO feedback log
        for dynamic injection into Gemini prompts.
        """
        criteria = self.get_criteria_profile()
        entries = self.get_all_feedback(limit=max_entries)

        sections: list[str] = []

        # 1. Active User-Adjustable Search Criteria Profile
        sqft_str = f"Min {criteria.min_sqft:,} sq ft" if criteria.min_sqft else "Not restricted"
        island_str = (
            "MANDATORY (Must have open-concept kitchen with real center island or breakfast bar flowing into living room)"
            if criteria.require_open_island_kitchen
            else "Preferred (Boosts rank score, not a strict disqualifier)"
        )
        light_str = (
            "MANDATORY (Must have high floor, corner unit, or bright open exposures; no dark lower floors)"
            if criteria.require_high_natural_light
            else "Preferred (Boosts rank score, not a strict disqualifier)"
        )
        criteria_lines = [
            "### CURRENT ACTIVE SEARCH CRITERIA (USER-CONFIGURED):",
            f"- Allowed Neighborhoods: {', '.join(criteria.neighborhoods)}",
            f"- Minimum Bedrooms: {criteria.min_bedrooms:g}+ BR",
            f"- Minimum Bathrooms: {criteria.min_bathrooms:g}+ BA",
            f"- Maximum Monthly Rent: ${criteria.max_monthly_rent:,}/month",
            f"- Minimum Square Footage: {sqft_str}",
            f"- Open Island / Breakfast Bar Kitchen: {island_str}",
            f"- High Natural Light Exposure: {light_str}",
        ]
        if criteria.custom_rules:
            criteria_lines.append("- Explicit Standing Rules:")
            for r_idx, rule in enumerate(criteria.custom_rules, start=1):
                criteria_lines.append(f"  * Rule #{r_idx}: {rule}")
        sections.append("\n".join(criteria_lines))

        # 2. Historical User Feedback Log (NO 👎 and YES 👍)
        no_entries = [e for e in entries if e.vote == "NO"]
        yes_entries = [e for e in entries if e.vote == "YES"]

        if no_entries:
            lines = [
                "### USER REJECTIONS (NO 👎) — STRICTLY DISQUALIFY SIMILAR PROPERTIES (`passes_learned_feedback_rules = false`):"
            ]
            for idx, item in enumerate(no_entries, start=1):
                snap = item.listing_snapshot or {}
                addr = snap.get("address", item.listing_id)
                neigh = snap.get("neighborhood", "UES")
                floor_info = snap.get("floor_info", "Unknown floor")
                kitchen_desc = snap.get("kitchen_analysis", "")
                reason_str = (
                    item.reason.strip()
                    if item.reason.strip()
                    else "User rejected this property as not meeting their criteria."
                )
                lines.append(
                    f"{idx}. REJECTED [{addr} ({neigh}, {floor_info})]: "
                    f"User Reason: \"{reason_str}\" | Prior Kitchen Note: {kitchen_desc}"
                )
            sections.append("\n".join(lines))

        if yes_entries:
            lines = [
                "### USER APPROVALS (YES 👍) — BOOST `learned_preference_points` (0-25 pts) FOR SIMILAR HOMES:"
            ]
            for idx, item in enumerate(yes_entries, start=1):
                snap = item.listing_snapshot or {}
                addr = snap.get("address", item.listing_id)
                neigh = snap.get("neighborhood", "UES")
                floor_info = snap.get("floor_info", "High floor")
                kitchen_desc = snap.get("kitchen_analysis", "")
                light_desc = snap.get("light_analysis", "")
                extra = f" | User Note: \"{item.reason}\"" if item.reason.strip() else ""
                lines.append(
                    f"{idx}. APPROVED [{addr} ({neigh}, {floor_info})]: "
                    f"Kitchen: {kitchen_desc} | Light: {light_desc}{extra}"
                )
            sections.append("\n".join(lines))

        if not no_entries and not yes_entries:
            sections.append(
                "### LEARNED FEEDBACK LOG:\nNo YES/NO apartment votes recorded yet."
            )

        return "\n\n".join(sections)


class LocalJSONStorage(StorageBackend):
    """Zero-cost local persistent JSON storage with atomic file writes."""

    def __init__(self, file_path: Path, default_criteria: SearchCriteriaProfile | None = None) -> None:
        self.file_path = file_path
        self.default_criteria = default_criteria or SearchCriteriaProfile()
        self.file_path.parent.mkdir(parents=True, exist_ok=True)
        if not self.file_path.exists():
            self._write_state(
                {
                    "listings": {},
                    "feedback": {},
                    "pending_prompts": {},
                    "criteria_profile": self.default_criteria.model_dump(),
                }
            )

    def _read_state(self) -> dict[str, Any]:
        if not self.file_path.exists():
            return {
                "listings": {},
                "feedback": {},
                "pending_prompts": {},
                "criteria_profile": self.default_criteria.model_dump(),
            }
        try:
            raw = self.file_path.read_text(encoding="utf-8")
            data = json.loads(raw) if raw.strip() else {}
            data.setdefault("listings", {})
            data.setdefault("feedback", {})
            data.setdefault("pending_prompts", {})
            data.setdefault("criteria_profile", self.default_criteria.model_dump())
            return data
        except Exception as exc:
            logger.error("Failed reading local JSON store, initializing clean dict: %s", exc)
            return {
                "listings": {},
                "feedback": {},
                "pending_prompts": {},
                "criteria_profile": self.default_criteria.model_dump(),
            }

    def _write_state(self, state: dict[str, Any]) -> None:
        fd, tmp_path = tempfile.mkstemp(
            dir=str(self.file_path.parent), prefix=".agent_mem_", suffix=".tmp"
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(state, f, indent=2, ensure_ascii=False)
            os.replace(tmp_path, self.file_path)
        except Exception:
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)
            raise

    def is_listing_seen(self, listing_id: str) -> bool:
        state = self._read_state()
        return listing_id in state["listings"]

    def get_seen_identifiers(self) -> tuple[set[str], set[str]]:
        state = self._read_state()
        seen_ids: set[str] = set()
        seen_addr_keys: set[str] = set()
        for lid, raw in state["listings"].items():
            seen_ids.add(lid)
            listing_raw = raw.get("listing") or {}
            key = canonicalize_nyc_address_key(
                str(listing_raw.get("address") or ""),
                str(listing_raw.get("unit") or ""),
                str(listing_raw.get("url") or ""),
            )
            if key:
                seen_addr_keys.add(key)
        return seen_ids, seen_addr_keys

    def purge_non_streeteasy_listings(self) -> int:
        state = self._read_state()
        non_se_ids = [
            lid
            for lid, raw in state["listings"].items()
            if str((raw.get("listing") or {}).get("source") or "") != "StreetEasy"
            or is_known_mock_streeteasy_url(str((raw.get("listing") or {}).get("url") or ""))
        ]
        if non_se_ids:
            for lid in non_se_ids:
                del state["listings"][lid]
            self._write_state(state)
        return len(non_se_ids)

    def purge_all_listings_for_recalibration(self) -> int:
        state = self._read_state()
        removed = len(state["listings"])
        if removed > 0:
            state["listings"] = {}
            self._write_state(state)
        return removed

    def save_evaluated_listing(self, evaluated: EvaluatedListing) -> None:
        state = self._read_state()
        state["listings"][evaluated.listing.listing_id] = evaluated.model_dump()
        self._write_state(state)

    def mark_listing_alerted(
        self, listing_id: str, telegram_message_id: int | None = None
    ) -> None:
        state = self._read_state()
        rec = state["listings"].get(listing_id)
        if rec:
            rec["alerted"] = True
            if telegram_message_id is not None:
                rec["telegram_message_id"] = telegram_message_id
            self._write_state(state)

    def get_evaluated_listing(self, listing_id: str) -> EvaluatedListing | None:
        state = self._read_state()
        rec = state["listings"].get(listing_id)
        if not rec:
            return None
        return EvaluatedListing.model_validate(rec)

    def get_top_evaluated_listings(self, limit: int = 5) -> list[EvaluatedListing]:
        state = self._read_state()
        items = [
            EvaluatedListing.model_validate(raw)
            for raw in state["listings"].values()
        ]
        items = [
            item
            for item in items
            if item.listing.source == "StreetEasy"
            and not is_known_mock_streeteasy_url(item.listing.url)
            and item.evaluation.overall_score > 0
        ]
        items.sort(key=lambda x: x.evaluation.overall_score, reverse=True)
        return items[:limit]

    def get_criteria_profile(self) -> SearchCriteriaProfile:
        state = self._read_state()
        raw = state.get("criteria_profile")
        if not raw:
            return self.default_criteria
        return SearchCriteriaProfile.model_validate(raw)

    def save_criteria_profile(self, profile: SearchCriteriaProfile) -> SearchCriteriaProfile:
        profile.updated_at = utc_now_iso()
        state = self._read_state()
        state["criteria_profile"] = profile.model_dump()
        self._write_state(state)
        return profile

    def record_feedback(
        self,
        listing_id: str,
        vote: Literal["YES", "NO"],
        reason: str = "",
        feedback_source: Literal["inline_button", "text_reply", "voice_note"] = "inline_button",
    ) -> FeedbackEntry:
        state = self._read_state()
        existing_raw = state["feedback"].get(listing_id)
        evaluated = self.get_evaluated_listing(listing_id)
        snapshot = build_listing_snapshot(evaluated) if evaluated else {"listing_id": listing_id}

        now = utc_now_iso()
        if existing_raw:
            entry = FeedbackEntry.model_validate(existing_raw)
            entry.vote = vote
            if reason.strip():
                entry.reason = reason.strip()
            entry.feedback_source = feedback_source
            if snapshot and not entry.listing_snapshot:
                entry.listing_snapshot = snapshot
            entry.updated_at = now
        else:
            entry = FeedbackEntry(
                id=str(uuid.uuid4()),
                listing_id=listing_id,
                vote=vote,
                reason=reason.strip(),
                feedback_source=feedback_source,
                listing_snapshot=snapshot,
                created_at=now,
                updated_at=now,
            )

        state["feedback"][listing_id] = entry.model_dump()
        self._write_state(state)
        return entry

    def get_all_feedback(self, limit: int = 100) -> list[FeedbackEntry]:
        state = self._read_state()
        items = [
            FeedbackEntry.model_validate(raw)
            for key, raw in state["feedback"].items()
            if key != SYSTEM_CRITERIA_ROW_ID
        ]
        items.sort(key=lambda x: x.updated_at, reverse=True)
        return items[:limit]

    def delete_feedback_entry(self, listing_id: str) -> bool:
        state = self._read_state()
        if listing_id in state["feedback"]:
            del state["feedback"][listing_id]
            self._write_state(state)
            return True
        return False

    def set_pending_feedback_prompt(
        self, chat_id: int, listing_id: str, prompt_message_id: int | None = None
    ) -> None:
        state = self._read_state()
        prompt = PendingFeedbackPrompt(
            chat_id=chat_id,
            listing_id=listing_id,
            prompt_message_id=prompt_message_id,
        )
        state["pending_prompts"][str(chat_id)] = prompt.model_dump()
        self._write_state(state)

    def get_pending_feedback_prompt(self, chat_id: int) -> PendingFeedbackPrompt | None:
        state = self._read_state()
        raw = state["pending_prompts"].get(str(chat_id))
        if not raw:
            return None
        return PendingFeedbackPrompt.model_validate(raw)

    def clear_pending_feedback_prompt(self, chat_id: int) -> None:
        state = self._read_state()
        if str(chat_id) in state["pending_prompts"]:
            del state["pending_prompts"][str(chat_id)]
            self._write_state(state)

    def get_stats(self) -> dict[str, int]:
        state = self._read_state()
        listings = list(state["listings"].values())
        feedback = [
            f
            for k, f in state["feedback"].items()
            if k != SYSTEM_CRITERIA_ROW_ID
        ]
        return {
            "total_evaluated": sum(
                1
                for item in listings
                if int((item.get("evaluation") or {}).get("overall_score", 0)) > 0
            ),
            "total_alerted": sum(1 for item in listings if item.get("alerted")),
            "yes_votes": sum(1 for f in feedback if f.get("vote") == "YES"),
            "no_votes": sum(1 for f in feedback if f.get("vote") == "NO"),
            "feedback_with_reasons": sum(
                1 for f in feedback if str(f.get("reason", "")).strip()
            ),
        }


class _ResilientPostgRESTClient:
    """Thread-safe httpx.Client wrapper that recycles dropped idle sockets and retries transient errors."""

    def __init__(self, headers: dict[str, str], timeout: float = 15.0) -> None:
        self._headers = dict(headers)
        self._timeout = timeout
        self._lock = threading.Lock()
        self._client = httpx.Client(headers=self._headers, timeout=self._timeout)

    def _recycle_client(self) -> None:
        try:
            self._client.close()
        except Exception:
            pass
        self._client = httpx.Client(headers=self._headers, timeout=self._timeout)

    def _request(self, method: str, url: str, **kwargs: Any) -> httpx.Response:
        last_exc: Exception | None = None
        for attempt in range(2):
            with self._lock:
                try:
                    resp = self._client.request(method, url, **kwargs)
                    if resp.status_code in (502, 503, 504) and attempt == 0:
                        self._recycle_client()
                        time.sleep(1.0)
                        continue
                    return resp
                except httpx.TransportError as exc:
                    last_exc = exc
                    self._recycle_client()
                    if attempt == 0:
                        logger.warning(
                            "Supabase HTTP transport error (%s); recycled connection and retrying once.",
                            type(exc).__name__,
                        )
                        time.sleep(1.0)
                        continue
                    raise
        if last_exc:
            raise last_exc
        raise RuntimeError("Supabase request failed unexpectedly.")

    def get(self, url: str, **kwargs: Any) -> httpx.Response:
        return self._request("GET", url, **kwargs)

    def post(self, url: str, **kwargs: Any) -> httpx.Response:
        return self._request("POST", url, **kwargs)

    def patch(self, url: str, **kwargs: Any) -> httpx.Response:
        return self._request("PATCH", url, **kwargs)

    def delete(self, url: str, **kwargs: Any) -> httpx.Response:
        return self._request("DELETE", url, **kwargs)


class SupabaseStorage(StorageBackend):
    """
    Zero-cost Supabase PostgreSQL storage via parameterized PostgREST HTTPS API.
    Requires SUPABASE_URL and SUPABASE_SERVICE_ROLE_KEY (see sql/schema.sql).
    """

    def __init__(
        self,
        supabase_url: str,
        supabase_key: str,
        default_criteria: SearchCriteriaProfile | None = None,
    ) -> None:
        if not supabase_url or not supabase_key:
            raise ValueError(
                "SUPABASE_URL and SUPABASE_SERVICE_ROLE_KEY are required when STORAGE_BACKEND=supabase."
            )
        normalized_url = supabase_url.rstrip("/")
        if not (
            normalized_url.startswith("https://")
            or normalized_url.startswith("http://127.0.0.1")
            or normalized_url.startswith("http://localhost")
        ):
            raise ValueError("SUPABASE_URL must use HTTPS.")
        self.rest_url = f"{normalized_url}/rest/v1"
        self.default_criteria = default_criteria or SearchCriteriaProfile()
        self.headers = {
            "apikey": supabase_key,
            "Authorization": f"Bearer {supabase_key}",
            "Content-Type": "application/json",
            "Prefer": "return=representation",
        }
        self._client = _ResilientPostgRESTClient(headers=self.headers, timeout=15.0)

    def is_listing_seen(self, listing_id: str) -> bool:
        resp = self._client.get(
            f"{self.rest_url}/listings",
            params={"listing_id": f"eq.{listing_id}", "select": "listing_id"},
        )
        resp.raise_for_status()
        return len(resp.json()) > 0

    def get_seen_identifiers(self) -> tuple[set[str], set[str]]:
        resp = self._client.get(
            f"{self.rest_url}/listings",
            params={
                "select": "listing_id,address,unit,url",
                "listing_id": f"neq.{SYSTEM_CRITERIA_ROW_ID}",
                "limit": "2000",
            },
        )
        resp.raise_for_status()
        seen_ids: set[str] = set()
        seen_addr_keys: set[str] = set()
        for row in resp.json():
            lid = str(row.get("listing_id") or "")
            if not lid or lid == SYSTEM_CRITERIA_ROW_ID:
                continue
            seen_ids.add(lid)
            key = canonicalize_nyc_address_key(
                str(row.get("address") or ""),
                str(row.get("unit") or ""),
                str(row.get("url") or ""),
            )
            if key:
                seen_addr_keys.add(key)
        return seen_ids, seen_addr_keys

    def purge_non_streeteasy_listings(self) -> int:
        resp = self._client.delete(
            f"{self.rest_url}/listings",
            params={
                "source": "neq.StreetEasy",
                "listing_id": f"neq.{SYSTEM_CRITERIA_ROW_ID}",
            },
        )
        resp.raise_for_status()
        deleted = resp.json() if resp.content else []
        count = len(deleted) if isinstance(deleted, list) else 0
        # Also remove any synthetic /test_alert mock row that had source='StreetEasy'
        mock_resp = self._client.delete(
            f"{self.rest_url}/listings",
            params={"listing_id": "in.(se:carnegie-hill-1185-park-15b,se:lenox-hill-200-e79-18a,se:lenox-hill-315-e68-8d,se:uws-155-w72-12a)"},
        )
        mock_resp.raise_for_status()
        mock_del = mock_resp.json() if mock_resp.content else []
        return count + (len(mock_del) if isinstance(mock_del, list) else 0)

    def purge_all_listings_for_recalibration(self) -> int:
        resp = self._client.delete(
            f"{self.rest_url}/listings",
            params={"listing_id": f"neq.{SYSTEM_CRITERIA_ROW_ID}"},
        )
        resp.raise_for_status()
        deleted = resp.json() if resp.content else []
        return len(deleted) if isinstance(deleted, list) else 0

    def save_evaluated_listing(self, evaluated: EvaluatedListing) -> None:
        listing = evaluated.listing
        ev = evaluated.evaluation
        payload = {
            "listing_id": listing.listing_id,
            "source": listing.source,
            "url": listing.url,
            "address": listing.address,
            "unit": listing.unit,
            "neighborhood": listing.neighborhood,
            "price": listing.price,
            "bedrooms": listing.bedrooms,
            "bathrooms": listing.bathrooms,
            "sqft": listing.sqft,
            "floor_info": listing.floor_info,
            "description": listing.description,
            "amenities": listing.amenities,
            "image_urls": listing.image_urls,
            "floorplan_urls": listing.floorplan_urls,
            "overall_score": ev.overall_score,
            "light_score": ev.light_score,
            "kitchen_layout_score": ev.kitchen_layout_score,
            "has_open_island_or_breakfast_bar": ev.has_open_island_or_breakfast_bar,
            "has_high_natural_light": ev.has_high_natural_light,
            "disqualifiers_detected": ev.disqualifiers_detected,
            "evaluation_json": ev.model_dump(),
            "alerted": evaluated.alerted,
            "telegram_message_id": evaluated.telegram_message_id,
            "first_seen_at": listing.first_seen_at,
            "evaluated_at": evaluated.evaluated_at,
        }
        headers = {**self.headers, "Prefer": "resolution=merge-duplicates,return=representation"}
        resp = self._client.post(f"{self.rest_url}/listings", headers=headers, json=payload)
        resp.raise_for_status()

    def mark_listing_alerted(
        self, listing_id: str, telegram_message_id: int | None = None
    ) -> None:
        patch_data: dict[str, Any] = {"alerted": True}
        if telegram_message_id is not None:
            patch_data["telegram_message_id"] = telegram_message_id
        resp = self._client.patch(
            f"{self.rest_url}/listings",
            params={"listing_id": f"eq.{listing_id}"},
            json=patch_data,
        )
        resp.raise_for_status()

    def _row_to_evaluated_listing(self, row: dict[str, Any]) -> EvaluatedListing:
        listing = Listing(
            listing_id=row["listing_id"],
            source=row["source"],
            url=row["url"],
            address=row["address"],
            unit=row.get("unit") or "",
            neighborhood=row["neighborhood"],
            price=int(row["price"]),
            bedrooms=float(row["bedrooms"]),
            bathrooms=float(row.get("bathrooms") or 1.0),
            sqft=row.get("sqft"),
            floor_info=row.get("floor_info") or "",
            description=row.get("description") or "",
            amenities=row.get("amenities") or [],
            image_urls=row.get("image_urls") or [],
            floorplan_urls=row.get("floorplan_urls") or [],
            first_seen_at=row.get("first_seen_at") or utc_now_iso(),
        )
        evaluation = EvaluationResult.model_validate(row["evaluation_json"])
        return EvaluatedListing(
            listing=listing,
            evaluation=evaluation,
            alerted=bool(row.get("alerted")),
            telegram_message_id=row.get("telegram_message_id"),
            evaluated_at=row.get("evaluated_at") or utc_now_iso(),
        )

    def get_evaluated_listing(self, listing_id: str) -> EvaluatedListing | None:
        if listing_id == SYSTEM_CRITERIA_ROW_ID:
            return None
        resp = self._client.get(
            f"{self.rest_url}/listings",
            params={"listing_id": f"eq.{listing_id}", "select": "*"},
        )
        resp.raise_for_status()
        rows = resp.json()
        if not rows:
            return None
        return self._row_to_evaluated_listing(rows[0])

    def get_top_evaluated_listings(self, limit: int = 5) -> list[EvaluatedListing]:
        resp = self._client.get(
            f"{self.rest_url}/listings",
            params={
                "select": "*",
                "source": "eq.StreetEasy",
                "overall_score": "gt.0",
                "order": "overall_score.desc",
                "limit": str(limit + 5),
            },
        )
        resp.raise_for_status()
        items = [
            self._row_to_evaluated_listing(r)
            for r in resp.json()
            if not is_known_mock_streeteasy_url(str(r.get("url") or ""))
        ]
        return items[:limit]

    def get_criteria_profile(self) -> SearchCriteriaProfile:
        import time

        last_exc: Exception | None = None
        for attempt in range(2):
            try:
                resp = self._client.get(
                    f"{self.rest_url}/feedback_memory",
                    params={"listing_id": f"eq.{SYSTEM_CRITERIA_ROW_ID}", "select": "*"},
                )
                resp.raise_for_status()
                rows = resp.json()
                if rows and rows[0].get("listing_snapshot"):
                    return SearchCriteriaProfile.model_validate(rows[0]["listing_snapshot"])
                return self.default_criteria
            except httpx.HTTPError as exc:
                last_exc = exc
                if attempt == 0:
                    time.sleep(1.0)
                    continue
                raise
            except Exception as exc:
                logger.warning("Invalid SearchCriteriaProfile payload (%s); using defaults", exc)
                return self.default_criteria
        if last_exc:
            raise last_exc
        return self.default_criteria

    def _ensure_system_criteria_parent_listing(self, now: str) -> None:
        """
        Seed a hidden sentinel parent row in `public.listings` so older Supabase deployments
        that still carry the legacy `feedback_memory.listing_id -> listings(listing_id)` FK
        can persist the system SearchCriteriaProfile row without hitting 409 Conflict.
        """
        sentinel_payload = {
            "listing_id": SYSTEM_CRITERIA_ROW_ID,
            "source": "__system__",
            "url": "https://streeteasy.com",
            "address": "__system__",
            "unit": "",
            "neighborhood": "__system__",
            "price": 0,
            "bedrooms": 0,
            "bathrooms": 0,
            "overall_score": 0,
            "light_score": 0,
            "kitchen_layout_score": 0,
            "has_open_island_or_breakfast_bar": False,
            "has_high_natural_light": False,
            "disqualifiers_detected": [],
            "evaluation_json": {},
            "alerted": False,
            "first_seen_at": now,
            "evaluated_at": now,
        }
        upsert_headers = {
            **self.headers,
            "Prefer": "resolution=merge-duplicates,return=representation",
        }
        resp = self._client.post(
            f"{self.rest_url}/listings",
            headers=upsert_headers,
            params={"on_conflict": "listing_id"},
            json=sentinel_payload,
        )
        resp.raise_for_status()

    def save_criteria_profile(self, profile: SearchCriteriaProfile) -> SearchCriteriaProfile:
        profile.updated_at = utc_now_iso()
        now = profile.updated_at
        snapshot_data = profile.model_dump()

        existing_resp = self._client.get(
            f"{self.rest_url}/feedback_memory",
            params={"listing_id": f"eq.{SYSTEM_CRITERIA_ROW_ID}", "select": "id"},
        )
        existing_resp.raise_for_status()
        if existing_resp.json():
            resp = self._client.patch(
                f"{self.rest_url}/feedback_memory",
                params={"listing_id": f"eq.{SYSTEM_CRITERIA_ROW_ID}"},
                json={"listing_snapshot": snapshot_data, "updated_at": now},
            )
            resp.raise_for_status()
            return profile

        insert_payload = {
            "listing_id": SYSTEM_CRITERIA_ROW_ID,
            "vote": "YES",
            "reason": "System SearchCriteriaProfile",
            "feedback_source": "inline_button",
            "listing_snapshot": snapshot_data,
            "created_at": now,
            "updated_at": now,
        }
        upsert_headers = {
            **self.headers,
            "Prefer": "resolution=merge-duplicates,return=representation",
        }
        resp = self._client.post(
            f"{self.rest_url}/feedback_memory",
            headers=upsert_headers,
            params={"on_conflict": "listing_id"},
            json=insert_payload,
        )
        if resp.status_code == 409:
            body_text = (resp.text or "")[:300]
            body_lower = body_text.lower()
            if "23505" in body_lower or "duplicate" in body_lower:
                logger.info(
                    "Criteria profile row already existed on insert (409 duplicate); updating via PATCH."
                )
                resp = self._client.patch(
                    f"{self.rest_url}/feedback_memory",
                    params={"listing_id": f"eq.{SYSTEM_CRITERIA_ROW_ID}"},
                    json={"listing_snapshot": snapshot_data, "updated_at": now},
                )
            else:
                logger.warning(
                    "Supabase feedback_memory insert returned 409 (%s); ensuring sentinel parent row in listings and retrying.",
                    body_text,
                )
                self._ensure_system_criteria_parent_listing(now)
                resp = self._client.post(
                    f"{self.rest_url}/feedback_memory",
                    headers=upsert_headers,
                    params={"on_conflict": "listing_id"},
                    json=insert_payload,
                )
        resp.raise_for_status()
        return profile

    def record_feedback(
        self,
        listing_id: str,
        vote: Literal["YES", "NO"],
        reason: str = "",
        feedback_source: Literal["inline_button", "text_reply", "voice_note"] = "inline_button",
    ) -> FeedbackEntry:
        evaluated = self.get_evaluated_listing(listing_id)
        snapshot = build_listing_snapshot(evaluated) if evaluated else {"listing_id": listing_id}
        now = utc_now_iso()

        existing_resp = self._client.get(
            f"{self.rest_url}/feedback_memory",
            params={"listing_id": f"eq.{listing_id}", "select": "*"},
        )
        existing_resp.raise_for_status()
        existing_rows = existing_resp.json()

        if existing_rows:
            row = existing_rows[0]
            updated_reason = reason.strip() if reason.strip() else row.get("reason", "")
            patch_payload = {
                "vote": vote,
                "reason": updated_reason,
                "feedback_source": feedback_source,
                "updated_at": now,
            }
            resp = self._client.patch(
                f"{self.rest_url}/feedback_memory",
                params={"listing_id": f"eq.{listing_id}"},
                json=patch_payload,
            )
            resp.raise_for_status()
            updated_row = resp.json()[0]
            return FeedbackEntry(
                id=str(updated_row["id"]),
                listing_id=updated_row["listing_id"],
                vote=updated_row["vote"],
                reason=updated_row.get("reason") or "",
                feedback_source=updated_row.get("feedback_source") or "inline_button",
                listing_snapshot=updated_row.get("listing_snapshot") or snapshot,
                created_at=updated_row.get("created_at") or now,
                updated_at=updated_row.get("updated_at") or now,
            )

        insert_payload = {
            "listing_id": listing_id,
            "vote": vote,
            "reason": reason.strip(),
            "feedback_source": feedback_source,
            "listing_snapshot": snapshot,
            "created_at": now,
            "updated_at": now,
        }
        upsert_headers = {
            **self.headers,
            "Prefer": "resolution=merge-duplicates,return=representation",
        }
        resp = self._client.post(
            f"{self.rest_url}/feedback_memory",
            headers=upsert_headers,
            params={"on_conflict": "listing_id"},
            json=insert_payload,
        )
        resp.raise_for_status()
        created_row = resp.json()[0]
        return FeedbackEntry(
            id=str(created_row["id"]),
            listing_id=created_row["listing_id"],
            vote=created_row["vote"],
            reason=created_row.get("reason") or "",
            feedback_source=created_row.get("feedback_source") or "inline_button",
            listing_snapshot=created_row.get("listing_snapshot") or snapshot,
            created_at=created_row.get("created_at") or now,
            updated_at=created_row.get("updated_at") or now,
        )

    def get_all_feedback(self, limit: int = 100) -> list[FeedbackEntry]:
        resp = self._client.get(
            f"{self.rest_url}/feedback_memory",
            params={
                "listing_id": f"neq.{SYSTEM_CRITERIA_ROW_ID}",
                "select": "*",
                "order": "updated_at.desc",
                "limit": str(limit),
            },
        )
        resp.raise_for_status()
        return [
            FeedbackEntry(
                id=str(r["id"]),
                listing_id=r["listing_id"],
                vote=r["vote"],
                reason=r.get("reason") or "",
                feedback_source=r.get("feedback_source") or "inline_button",
                listing_snapshot=r.get("listing_snapshot") or {},
                created_at=r.get("created_at") or utc_now_iso(),
                updated_at=r.get("updated_at") or utc_now_iso(),
            )
            for r in resp.json()
        ]

    def delete_feedback_entry(self, listing_id: str) -> bool:
        resp = self._client.delete(
            f"{self.rest_url}/feedback_memory",
            params={"listing_id": f"eq.{listing_id}"},
        )
        resp.raise_for_status()
        return True

    def set_pending_feedback_prompt(
        self, chat_id: int, listing_id: str, prompt_message_id: int | None = None
    ) -> None:
        headers = {**self.headers, "Prefer": "resolution=merge-duplicates,return=representation"}
        payload = {
            "chat_id": chat_id,
            "listing_id": listing_id,
            "prompt_message_id": prompt_message_id,
            "created_at": utc_now_iso(),
        }
        resp = self._client.post(
            f"{self.rest_url}/pending_feedback_prompts", headers=headers, json=payload
        )
        resp.raise_for_status()

    def get_pending_feedback_prompt(self, chat_id: int) -> PendingFeedbackPrompt | None:
        resp = self._client.get(
            f"{self.rest_url}/pending_feedback_prompts",
            params={"chat_id": f"eq.{chat_id}", "select": "*"},
        )
        resp.raise_for_status()
        rows = resp.json()
        if not rows:
            return None
        r = rows[0]
        return PendingFeedbackPrompt(
            chat_id=int(r["chat_id"]),
            listing_id=r["listing_id"],
            prompt_message_id=r.get("prompt_message_id"),
            created_at=r.get("created_at") or utc_now_iso(),
        )

    def clear_pending_feedback_prompt(self, chat_id: int) -> None:
        resp = self._client.delete(
            f"{self.rest_url}/pending_feedback_prompts",
            params={"chat_id": f"eq.{chat_id}"},
        )
        resp.raise_for_status()

    def get_stats(self) -> dict[str, int]:
        listings_resp = self._client.get(
            f"{self.rest_url}/listings",
            params={
                "select": "listing_id,alerted",
                "listing_id": f"neq.{SYSTEM_CRITERIA_ROW_ID}",
            },
        )
        listings_resp.raise_for_status()
        listings_rows = [
            r for r in listings_resp.json() if r.get("listing_id") != SYSTEM_CRITERIA_ROW_ID
        ]

        fb_resp = self._client.get(
            f"{self.rest_url}/feedback_memory",
            params={
                "listing_id": f"neq.{SYSTEM_CRITERIA_ROW_ID}",
                "select": "vote,reason",
            },
        )
        fb_resp.raise_for_status()
        fb_rows = fb_resp.json()

        return {
            "total_evaluated": len(listings_rows),
            "total_alerted": sum(1 for r in listings_rows if r.get("alerted")),
            "yes_votes": sum(1 for r in fb_rows if r.get("vote") == "YES"),
            "no_votes": sum(1 for r in fb_rows if r.get("vote") == "NO"),
            "feedback_with_reasons": sum(
                1 for r in fb_rows if str(r.get("reason", "")).strip()
            ),
        }


def create_storage_backend(config: AgentConfig) -> StorageBackend:
    """Factory that initializes Supabase PostgreSQL or falls back to Local JSON storage."""
    default_profile = SearchCriteriaProfile(
        neighborhoods=list(config.target_neighborhoods),
        min_bedrooms=config.min_bedrooms,
        min_bathrooms=2.0,
        max_monthly_rent=config.max_monthly_rent or 25000,
    )
    if config.storage_backend == "supabase":
        if config.supabase_url and config.supabase_service_role_key:
            logger.info("Using Supabase PostgreSQL storage backend (%s)", config.supabase_url)
            return SupabaseStorage(
                supabase_url=config.supabase_url,
                supabase_key=config.supabase_service_role_key,
                default_criteria=default_profile,
            )
        logger.warning(
            "STORAGE_BACKEND=supabase requested, but SUPABASE_URL/KEY missing. "
            "Falling back to LocalJSONStorage at %s",
            config.local_storage_path,
        )
    return LocalJSONStorage(config.local_storage_path, default_criteria=default_profile)
