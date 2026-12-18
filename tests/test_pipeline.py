"""Automated tests for pre-filtering, qualifying criteria gate, 100-pt ranking rubric, /criteria editor, and /actions."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.bot import (
    TelegramAgentBot,
    build_actions_menu_keyboard,
    build_criteria_editor_keyboard,
    build_feedback_keyboard,
    format_telegram_alert_html,
)
from src.config import AgentConfig
from src.evaluator import GeminiListingEvaluator, build_listing_evaluation_prompt
from src.filters import prefilter_listing
from src.models import EvaluatedListing, EvaluationResult, Listing, SearchCriteriaProfile
from src.runner import UESRentalAgentRunner
from src.scrapers.mock_listings import MockUESScraper
from src.storage import LocalJSONStorage


def make_test_config(tmp_path: Path) -> AgentConfig:
    return AgentConfig(
        gemini_api_key="",
        gemini_model="gemini-2.5-flash",
        telegram_bot_token="",
        telegram_allowed_chat_id=111222333,
        storage_backend="local",
        local_storage_path=tmp_path / "test_memory.json",
        min_conviction_score=85,
        min_bedrooms=3.0,
        enable_demo_mode=True,
    )


def test_stage1_prefilter_enforces_location_size_and_hard_disqualifiers() -> None:
    good = Listing(
        listing_id="se:1",
        source="StreetEasy",
        url="https://streeteasy.com/rental/1",
        address="1185 Park Avenue",
        unit="#15B",
        neighborhood="Carnegie Hill",
        price=13500,
        bedrooms=3.0,
        bathrooms=3.0,
        floor_info="15th Floor, South/East Corner",
        description="Sun-flooded corner 3BR with open-concept chef's kitchen and center island.",
    )
    assert prefilter_listing(good).passed is True

    # Out-of-bounds neighborhood (Upper West Side)
    uws = good.model_copy(update={"listing_id": "se:2", "neighborhood": "Upper West Side", "address": "150 W 72nd St"})
    verdict_uws = prefilter_listing(uws)
    assert verdict_uws.passed is False
    assert "Out-of-bounds neighborhood" in verdict_uws.reason

    # Under 3 bedrooms
    two_bed = good.model_copy(update={"listing_id": "se:3", "bedrooms": 2.0})
    verdict_beds = prefilter_listing(two_bed)
    assert verdict_beds.passed is False
    assert "Insufficient bedrooms" in verdict_beds.reason

    # Closed galley kitchen disqualifier
    galley = good.model_copy(
        update={
            "listing_id": "se:4",
            "description": "Spacious 3BR with a classic closed galley kitchen and formal dining room.",
        }
    )
    verdict_galley = prefilter_listing(galley)
    assert verdict_galley.passed is False
    assert "galley kitchen" in verdict_galley.reason.lower()

    # Low floor unit (#2A) disqualifier
    low_floor = good.model_copy(update={"listing_id": "se:5", "unit": "#2A"})
    verdict_low = prefilter_listing(low_floor)
    assert verdict_low.passed is False
    assert "Low-floor unit" in verdict_low.reason


def test_qualifying_criteria_gate_and_100_point_ranking_rubric() -> None:
    # A qualifying apartment scoring 79/100 (e.g. 20/25 kitchen + 20/25 light + 20/25 layout + 19/25 fit)
    # still passes passes_qualifying_criteria() so 100% of qualifying matches are shown and ranked!
    qualifying_79 = EvaluationResult(
        meets_all_criteria=True,
        overall_score=79,
        kitchen_points=20,
        light_points=20,
        layout_points=20,
        learned_preference_points=19,
        has_open_island_or_breakfast_bar=True,
        has_high_natural_light=True,
        is_target_ues_location=True,
        passes_learned_feedback_rules=True,
        disqualifiers_detected=[],
        light_analysis="9th floor open East exposure.",
        kitchen_analysis="Open kitchen with breakfast bar flowing into living room.",
        reasoning_summary="Meets 100% of criteria (Rank Score 79/100).",
    )
    assert qualifying_79.passes_qualifying_criteria() is True

    # Legacy stored >25 rubric values are safely clamped to 25 for backwards compatibility
    legacy_row = qualifying_79.model_dump()
    legacy_row["kitchen_points"] = 33
    legacy_row["light_points"] = 33
    parsed_legacy = EvaluationResult.model_validate(legacy_row)
    assert parsed_legacy.kitchen_points == 25
    assert parsed_legacy.light_points == 25

    # Missing open island must fail qualifying criteria
    no_island = qualifying_79.model_copy(update={"has_open_island_or_breakfast_bar": False})
    assert no_island.passes_qualifying_criteria() is False

    # Violating a learned user feedback rule must fail qualifying criteria
    violates_learned = qualifying_79.model_copy(
        update={
            "passes_learned_feedback_rules": False,
            "disqualifiers_detected": ["Violates learned rule: Bedrooms too small"],
        }
    )
    assert violates_learned.passes_qualifying_criteria() is False


def test_dynamic_criteria_profile_and_actions_menu(tmp_path: Path) -> None:
    config = make_test_config(tmp_path)
    storage = LocalJSONStorage(config.local_storage_path)
    evaluator = GeminiListingEvaluator(config=config, storage=storage)
    bot = TelegramAgentBot(config=config, storage=storage, evaluator=evaluator)

    # Check default criteria profile
    profile = storage.get_criteria_profile()
    assert profile.min_bedrooms == 3.0
    assert profile.min_bathrooms == 2.0
    assert profile.max_monthly_rent == 25000

    # Update criteria profile (e.g. min_bathrooms=2.5, max_monthly_rent=22000, custom rule)
    profile.min_bathrooms = 2.5
    profile.max_monthly_rent = 22000
    profile.custom_rules.append("Must have in-unit washer/dryer")
    storage.save_criteria_profile(profile)

    reloaded = storage.get_criteria_profile()
    assert reloaded.min_bathrooms == 2.5
    assert reloaded.max_monthly_rent == 22000
    assert "Must have in-unit washer/dryer" in reloaded.custom_rules

    # Verify /criteria HTML and editor buttons
    criteria_html, _ = bot._format_criteria_html()
    assert "2.5+ BA" in criteria_html
    assert "$22,000/month" in criteria_html
    assert "Must have in-unit washer/dryer" in criteria_html
    assert "0–25 pts" in criteria_html
    assert "Learned Preference Fit" in criteria_html

    crit_kb = build_criteria_editor_keyboard(reloaded)
    assert len(crit_kb.inline_keyboard) == 6

    # Verify /actions menu
    actions_html = bot._format_actions_text()
    assert "/criteria" in actions_html
    assert "/scan" in actions_html
    assert "/top" in actions_html
    actions_kb = build_actions_menu_keyboard()
    assert len(actions_kb.inline_keyboard) == 3


def test_feedback_memory_persistence_and_dynamic_prompt_injection(tmp_path: Path) -> None:
    config = make_test_config(tmp_path)
    storage = LocalJSONStorage(config.local_storage_path)
    evaluator = GeminiListingEvaluator(config=config, storage=storage)

    sample = Listing(
        listing_id="se:test-777",
        source="StreetEasy",
        url="https://streeteasy.com/rental/777",
        address="300 East 75th Street",
        unit="#10B",
        neighborhood="Lenox Hill",
        price=11500,
        bedrooms=3.0,
        bathrooms=2.5,
        floor_info="10th Floor",
        description="High floor 3BR with open kitchen and island.",
    )
    ev = evaluator.evaluate_listing(sample)
    storage.save_evaluated_listing(EvaluatedListing(listing=sample, evaluation=ev, alerted=True))

    # Simulate user clicking [ NO 👎 ] and replying with a text reason
    storage.record_feedback(
        listing_id="se:test-777",
        vote="NO",
        reason="Pass-through isn't open enough and bedrooms look too small",
        feedback_source="text_reply",
    )

    feedback_block = storage.format_feedback_for_prompt()
    assert "CURRENT ACTIVE SEARCH CRITERIA" in feedback_block
    assert "USER REJECTIONS (NO 👎)" in feedback_block
    assert "300 East 75th Street #10B" in feedback_block
    assert "Pass-through isn't open enough and bedrooms look too small" in feedback_block

    full_prompt = build_listing_evaluation_prompt(
        listing=sample,
        feedback_memory_block=feedback_block,
    )
    assert "Pass-through isn't open enough and bedrooms look too small" in full_prompt


def test_telegram_alert_html_escaping_and_ranked_header() -> None:
    listing = Listing(
        listing_id="se:999",
        source="StreetEasy",
        url="https://streeteasy.com/rental/999",
        address="1185 Park Ave <script>alert(1)</script>",
        unit="#15B",
        neighborhood="Carnegie Hill",
        price=13500,
        bedrooms=3.0,
        bathrooms=3.0,
        sqft=2150,
        floor_info="15th Floor South & East",
        description="Open island kitchen.",
    )
    ev = EvaluationResult(
        meets_all_criteria=True,
        overall_score=93,
        kitchen_points=24,
        light_points=24,
        layout_points=23,
        learned_preference_points=22,
        has_open_island_or_breakfast_bar=True,
        has_high_natural_light=True,
        is_target_ues_location=True,
        disqualifiers_detected=[],
        light_analysis="Bright South & East exposure.",
        kitchen_analysis="Waterfall island flowing into living space.",
        pros=["9ft island", "High floor corner"],
        cons=[],
        reasoning_summary="Top tier family layout.",
    )
    html_msg = format_telegram_alert_html(
        EvaluatedListing(listing=listing, evaluation=ev),
        rank_index=1,
        total_qualified=3,
    )
    assert "<script>" not in html_msg
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in html_msg
    assert "RANK #1 OF 3 QUALIFYING MATCHES — 93/100 PTS" in html_msg
    assert "Kitchen &amp; Island Flow: <b>24/25</b>" in html_msg
    assert "Natural Light &amp; Exposure: <b>24/25</b>" in html_msg
    assert "Family Layout &amp; Size: <b>23/25</b>" in html_msg
    assert "Learned Preference Fit: <b>22/25</b>" in html_msg

    kb = build_feedback_keyboard("se:999")
    buttons = kb.inline_keyboard[0]
    assert len(buttons) == 2
    assert buttons[0].text == "YES 👍"
    assert buttons[1].text == "NO 👎"


@pytest.mark.asyncio
async def test_end_to_end_demo_scan_cycle_and_ranked_delivery(tmp_path: Path) -> None:
    config = make_test_config(tmp_path)
    storage = LocalJSONStorage(config.local_storage_path)
    runner = UESRentalAgentRunner(
        config=config,
        storage=storage,
        scrapers=[MockUESScraper()],
    )

    report1 = await runner.run_scan_cycle(dry_run=True)
    assert report1.scraped_count == 5
    assert report1.prefilter_rejected_count == 2
    assert report1.gemini_evaluated_count == 3
    assert report1.below_threshold_count == 1
    assert report1.high_conviction_alerts_sent == 2

    # Second pass: all 3 evaluated listings are already seen -> 0 duplicate alerts
    report2 = await runner.run_scan_cycle(dry_run=True)
    assert report2.already_seen_count == 3
    assert report2.high_conviction_alerts_sent == 0


@pytest.mark.asyncio
async def test_top_10_calibration_batch_then_new_listings_only(tmp_path: Path) -> None:
    from src.scrapers.base import BaseScraper, canonicalize_nyc_address_key

    # Verify NYC street & unit canonicalizer collapses StreetEasy / web formatting variations
    assert canonicalize_nyc_address_key("200 East 79th Street", "#14B") == canonicalize_nyc_address_key(
        "200 E. 79 St., Manhattan", "Apt 14B"
    )
    assert canonicalize_nyc_address_key("1185 Park Avenue", "Residence 15B") == canonicalize_nyc_address_key(
        "1185 Park Ave, New York, NY 10128", "#15B"
    )

    class StaticInventoryScraper(BaseScraper):
        source_name = "Test-StreetEasy"

        def __init__(self, items: list[Listing]) -> None:
            super().__init__()
            self.items = items

        async def fetch_listings(self) -> list[Listing]:
            return list(self.items)

    # Create 15 currently active UES 3BR listings
    active_inventory = [
        Listing(
            listing_id=f"se:active-{i}",
            source="StreetEasy",
            url=f"https://streeteasy.com/rental/{1000 + i}",
            address=f"{100 + i} East 82nd Street",
            unit=f"#{10 + (i % 8)}A",
            neighborhood="Upper East Side",
            price=12000 + i * 250,
            bedrooms=3.0,
            bathrooms=2.5,
            sqft=1850 + i * 20,
            floor_info="High Floor South Exposure",
            description="Sun-flooded corner 3BR with open-concept chef's kitchen and waterfall island.",
        )
        for i in range(15)
    ]

    config = make_test_config(tmp_path)
    storage = LocalJSONStorage(config.local_storage_path)
    scraper = StaticInventoryScraper(active_inventory)
    runner = UESRentalAgentRunner(config=config, storage=storage, scrapers=[scraper])

    assert storage.get_criteria_profile().calibration_completed is False

    # 1. Calibration sends ONLY the Top 10 best active listings (not all 15) and baselines all 15 as seen
    cal_report = await runner.run_calibration_batch(limit=10, dry_run=True)
    assert cal_report["scraped_count"] == 15
    assert cal_report["calibration_sent"] == 10
    assert cal_report["baselined_total"] == 15
    assert storage.get_criteria_profile().calibration_completed is True

    # 2. Next scan has the 15 existing apartments (with slightly altered address formatting on #0) + 1 brand-new listing
    reformatted_existing_0 = active_inventory[0].model_copy(
        update={
            "listing_id": "gsearch:variant-id",
            "address": "100 E. 82 St, Manhattan",
            "unit": "Apt 10A",
        }
    )
    brand_new_listing = Listing(
        listing_id="se:brand-new-999",
        source="StreetEasy",
        url="https://streeteasy.com/rental/9999",
        address="1150 Fifth Avenue",
        unit="#16C",
        neighborhood="Carnegie Hill",
        price=16500,
        bedrooms=3.0,
        bathrooms=3.0,
        sqft=2200,
        floor_info="16th Floor Corner",
        description="Brand new to market! Sun-drenched 3BR with open kitchen and center island.",
    )
    scraper.items = [reformatted_existing_0, *active_inventory[1:], brand_new_listing]

    scan_report = await runner.run_scan_cycle(dry_run=True)
    assert scan_report.already_seen_count == 15
    assert scan_report.gemini_evaluated_count == 1
    assert scan_report.high_conviction_alerts_sent == 1
    assert storage.get_criteria_profile().streeteasy_calibration_v2_completed is True


def test_streeteasy_jina_markdown_parser_and_sponsored_filter() -> None:
    from src.scrapers.base import infer_nyc_floor_from_unit
    from src.scrapers.streeteasy import StreetEasyUESScraper, split_streeteasy_title_address_and_unit

    assert infer_nyc_floor_from_unit("#27F6") == (27, "27th Floor")
    assert infer_nyc_floor_from_unit("#2102") == (21, "21st Floor")
    assert infer_nyc_floor_from_unit("#PHB") == (30, "Penthouse (Top Floor)")
    assert infer_nyc_floor_from_unit("#10/11J") == (11, "10th/11th Floor Duplex")
    assert split_streeteasy_title_address_and_unit(
        "340 East 64th Street #10/11J", "https://streeteasy.com/building/st-tropez/1011j"
    ) == ("340 East 64th Street", "#10/11J")

    sample_md = """
# 60 All Upper East Side, Manhattan NY Apartments for Rent under $25,000

*   
Condo in Lenox Hill

[400 East 67th Street #27B](https://streeteasy.com/building/the-laurel/27b?featured=1)  Save Listing actions    $20,500 base rent  **$19,200** net effective base rent

1 month free·12-month lease

    *   3 beds
    *   3.5 baths
    *   1,964 ft²

Listing by Douglas Elliman

[![Image 6: 400 East 67th Street image 20 of 20](https://photos.zillowstatic.com/fp/aaaa1111bbbb2222cccc3333dddd4444-p_e.webp)![Image 7: 400 East 67th Street image 1 of 20](https://photos.zillowstatic.com/fp/11112222333344445555666677778888-p_e.webp)![Image 8: 400 East 67th Street image 2 of 20](https://photos.zillowstatic.com/fp/99998888777766665555444433332222-p_e.webp)previous next 3D tour](https://streeteasy.com/building/the-laurel/27b?featured=1)Image 1 of 20

*   
Rental unit in East Harlem · Sponsored

[205 East 110th Street #9A](https://streeteasy.com/building/205-east-110th-street/9a?infeed=1)  Save Listing actions    $8,900 base rent

    *   3 beds
    *   2 baths
    *   1,200 ft²
"""
    scraper = StreetEasyUESScraper(min_bedrooms=3.0, min_bathrooms=2.0, max_monthly_rent=25000)
    listings, total_expected = scraper.parse_jina_markdown(sample_md)

    assert total_expected == 60
    assert len(listings) == 1
    item = listings[0]
    assert item.source == "StreetEasy"
    assert item.listing_id == "se:the-laurel-27b"
    assert item.url == "https://streeteasy.com/building/the-laurel/27b"
    assert item.address == "400 East 67th Street"
    assert item.unit == "#27B"
    assert item.neighborhood == "Lenox Hill"
    assert item.price == 20500
    assert item.bedrooms == 3.0
    assert item.bathrooms == 3.5
    assert item.sqft == 1964
    assert item.floor_info == "27th Floor"
    assert item.floorplan_urls == [
        "https://photos.zillowstatic.com/fp/aaaa1111bbbb2222cccc3333dddd4444-cc_ft_960.webp"
    ]
    assert len(item.image_urls) == 2
    assert all(u.endswith("-cc_ft_960.webp") for u in item.image_urls)


@pytest.mark.asyncio
async def test_streeteasy_only_runner_purges_legacy_craigslist_and_upgrades_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.scrapers.streeteasy import StreetEasyUESScraper

    monkeypatch.setenv("GEMINI_API_KEY", ' "test-key-123" ')
    monkeypatch.setenv("GEMINI_MODEL", "gemini-2.5-flash")
    monkeypatch.setenv("ENABLE_DEMO_MODE", "false")
    monkeypatch.setenv("STORAGE_BACKEND", "local")
    monkeypatch.setenv("LOCAL_STORAGE_PATH", "test_prod.json")
    env_cfg = AgentConfig.from_env()
    assert env_cfg.gemini_model == "gemini-3.8-flash"
    assert env_cfg.gemini_api_key == "test-key-123"

    monkeypatch.setenv("GEMINI_MODEL", "gemini-3.6-flash")
    assert AgentConfig.from_env().gemini_model == "gemini-3.8-flash"

    prod_cfg = AgentConfig(
        gemini_api_key="",
        gemini_model="gemini-3.8-flash",
        storage_backend="local",
        local_storage_path=tmp_path / "purge_test.json",
        enable_demo_mode=False,
    )
    storage = LocalJSONStorage(prod_cfg.local_storage_path)
    prod_runner = UESRentalAgentRunner(config=prod_cfg, storage=storage)
    assert len(prod_runner.scrapers) == 1
    assert isinstance(prod_runner.scrapers[0], StreetEasyUESScraper)

    # Seed a legacy Craigslist row from old v1 calibration
    legacy_cl = Listing(
        listing_id="cl:legacy-1",
        source="Craigslist-NYC",
        url="https://newyork.craigslist.org/mnh/apa/d/1.html",
        address="300 East 85th Street",
        unit="#4A",
        neighborhood="Yorkville",
        price=9500,
        bedrooms=3.0,
        bathrooms=2.0,
        description="Craigslist post",
    )
    storage.save_evaluated_listing(
        EvaluatedListing(
            listing=legacy_cl,
            evaluation=prod_runner.evaluator.evaluate_listing(legacy_cl),
            alerted=True,
        )
    )
    assert storage.is_listing_seen("cl:legacy-1") is True
    assert storage.get_top_evaluated_listings(limit=10) == []
    purged = storage.purge_non_streeteasy_listings()
    assert purged == 1
    assert storage.is_listing_seen("cl:legacy-1") is False

    # Seed synthetic /test_alert mock row with source='StreetEasy' and broken mock URL
    fake_mock = Listing(
        listing_id="se:carnegie-hill-1185-park-15b",
        source="StreetEasy",
        url="https://streeteasy.com/building/1185-park-avenue-new_york/15b",
        address="1185 Park Avenue",
        unit="#15B",
        neighborhood="Carnegie Hill",
        price=13500,
        bedrooms=3.0,
        bathrooms=3.0,
        description="Synthetic demo card",
    )
    storage.save_evaluated_listing(
        EvaluatedListing(
            listing=fake_mock,
            evaluation=prod_runner.evaluator.evaluate_listing(fake_mock),
            alerted=True,
        )
    )
    assert storage.get_top_evaluated_listings(limit=10) == []
    assert storage.purge_non_streeteasy_listings() == 1


def test_markdown_new_format_and_detail_page_link_verification() -> None:
    from src.scrapers.streeteasy import StreetEasyUESScraper, parse_streeteasy_detail_markdown

    md_new_sample = """
# 61 All Upper East Side, Manhattan NY Apartments for Rent under $25,000

- New development

  Rental unit in Astoria [11-14 35th Avenue #918](https://streeteasy.com/building/nova-astoria/918?infeed=1)SaveListing actions$7,800base rent
  - 3 beds
  - 2.5 baths
  - \\- ft²
  Listing by EXR [Sponsored](https://streeteasy.com/building/nova-astoria/918?infeed=1)Image 1 of 32
- Rental unit in Lenox Hill [356 East 78th Street #26B](https://streeteasy.com/building/maison-78/26b)SaveListing actions$22,400base rent
  - 3 beds
  - 3 baths
  - 1,850 ft²
  Listing by Greystar [![356 East 78th Street image 1 of 25](https://photos.zillowstatic.com/fp/abcd1234efgh5678ijkl9012mnop3456-p_e.webp)](https://streeteasy.com/building/maison-78/26b)Image 1 of 25
"""
    scraper = StreetEasyUESScraper()
    items, tot = scraper.parse_jina_markdown(md_new_sample)
    assert tot == 61
    # Astoria ?infeed=1 Sponsored card is dropped, and Sponsored badge does NOT bleed into the next Lenox Hill card
    assert len(items) == 1
    assert items[0].address == "356 East 78th Street"
    assert items[0].unit == "#26B"
    assert items[0].floor_info == "26th Floor"
    assert len(items[0].image_urls) == 1

    # 404 broken page must be flagged valid=False
    broken_404 = "Title: Converted Content\n\nHmmm...\nWe can't find that page\n" + ("x" * 1500)
    res_404 = parse_streeteasy_detail_markdown(broken_404)
    assert res_404["reachable"] is True
    assert res_404["valid"] is False

    # Valid detail page extracts floorplan, photos, About text, and Home features
    valid_detail = (
        "400 East 67th Street #27B\n1,964 ft²\n3 beds\n3.5 baths\n"
        "![photo 1](https://photos.zillowstatic.com/fp/11112222333344445555666677778888-se_large_800_400.webp)\n"
        "![floor plan 1](https://photos.zillowstatic.com/fp/ffff0000eeee1111dddd2222cccc3333-se_extra_large_1500_800.webp)\n"
        "## About\nSun-drenched corner 3BR condo with open chef's island kitchen.\n"
        "## Home features\n- Central air\n- Washer/dryer\n"
        "## Building amenities\n- Doorman\n- Children's playroom\n"
        "## Property history\n| 7/11/2019 | $16,000 | No longer available |\n"
        + (" " * 1200)
    )
    res_ok = parse_streeteasy_detail_markdown(valid_detail)
    assert res_ok["valid"] is True
    assert res_ok["sqft"] == 1964
    assert len(res_ok["floorplan_urls"]) == 1
    assert len(res_ok["photo_urls"]) == 1
    assert "open chef's island kitchen" in res_ok["about_text"]
    assert "Washer/dryer" in res_ok["features"]


def test_microlink_dom_search_and_detail_parsers() -> None:
    from src.scrapers.streeteasy import (
        StreetEasyUESScraper,
        parse_microlink_detail_html,
        split_streeteasy_title_address_and_unit,
    )

    assert split_streeteasy_title_address_and_unit(
        "127 East 69th Street RESIDENCE-4",
        "https://streeteasy.com/building/127-east-69-street-new_york/residence4",
    ) == ("127 East 69th Street", "#4")

    search_main_html = """
    <main>
      <h1>62 All Upper East Side, Manhattan NY Apartments for Rent under $25,000</h1>
      <ul>
        <li>
          <span>Mixed-use Building in Lenox Hill</span>
          <a href="https://streeteasy.com/building/maison-78/26b?featured=1">356 East 78th Street #26B</a>
          <span>$22,400 base rent</span>
          <ul><li>3 beds</li><li>3 baths</li><li>1,850 ft²</li></ul>
          <a href="https://streeteasy.com/building/maison-78/26b?featured=1">
            <img alt="356 East 78th Street image 1 of 25" src="https://photos.zillowstatic.com/fp/26a488872e028c7dc9004b338baaff16-p_e.webp" />
          </a>
        </li>
        <li>
          <span>Rental unit in Astoria</span>
          <a href="https://streeteasy.com/building/nova-astoria/918?infeed=1">11-14 35th Avenue #918</a>
          <span>$7,800 base rent • 3 beds • 2.5 baths • Sponsored</span>
        </li>
      </ul>
    </main>
    """
    scraper = StreetEasyUESScraper()
    items, tot = scraper.parse_microlink_search_html(search_main_html)
    assert tot == 62
    assert len(items) == 1
    assert items[0].listing_id == "se:maison-78-26b"
    assert items[0].address == "356 East 78th Street"
    assert items[0].unit == "#26B"
    assert items[0].price == 22400
    assert items[0].sqft == 1850
    assert items[0].image_urls == [
        "https://photos.zillowstatic.com/fp/26a488872e028c7dc9004b338baaff16-cc_ft_960.webp"
    ]

    detail_html = (
        "<main><div>400 East 67th Street #27B • 1,964 ft²</div>"
        "<img alt='photo 1' src='https://photos.zillowstatic.com/fp/29545326f53a92eb25c837bee017304e-se_large_800_400.webp'/>"
        "<img alt='floor plan 1' src='https://photos.zillowstatic.com/fp/c6468c60efdd4d1a59dda9451391e375-se_extra_large_1500_800.webp'/>"
        "<section><h2>About</h2><p>Corner 3BR in Lenox Hill with open island kitchen.</p></section>"
        "<section><h2>Home features</h2><ul><li>Washer/dryer</li><li>Central air</li></ul></section>"
        + (" " * 800)
        + "</main>"
    )
    det = parse_microlink_detail_html(detail_html)
    assert det["valid"] is True
    assert det["sqft"] == 1964
    assert len(det["floorplan_urls"]) == 1
    assert len(det["photo_urls"]) == 1
    assert "Washer/dryer" in det["features"]


def test_jina_html_mode_search_and_detail_payload_parsing() -> None:
    from src.scrapers.streeteasy import StreetEasyUESScraper

    scraper = StreetEasyUESScraper()

    jina_html_search = """
    <main>
      <h1>50 All Upper East Side, Manhattan NY Apartments for Rent under $25,000</h1>
      <ul>
        <li>
          <span>Condo in Carnegie Hill</span>
          <a href="https://streeteasy.com/building/the-langdon/7a">288 East 88th Street #7A</a>
          <span>$22,950 base rent</span>
          <ul><li>3 beds</li><li>3 baths</li><li>1,950 ft²</li></ul>
          <img alt="288 East 88th Street image 1 of 12" src="https://photos.zillowstatic.com/fp/aaaa2222bbbb3333cccc4444dddd5555-p_e.webp" />
        </li>
      </ul>
    </main>
    """
    items, tot = scraper._parse_jina_search_payload(jina_html_search)
    assert tot == 50
    assert len(items) == 1
    assert items[0].listing_id == "se:the-langdon-7a"
    assert items[0].address == "288 East 88th Street"
    assert items[0].unit == "#7A"
    assert items[0].price == 22950

    jina_html_detail = (
        "<main><div>288 East 88th Street #7A • 1,950 ft²</div>"
        "<img alt='photo 1' src='https://photos.zillowstatic.com/fp/1234567890abcdef1234567890abcdef-se_large_800_400.webp'/>"
        "<section><h2>About</h2><p>Bright 3BR with open island kitchen.</p></section>"
        "<section><h2>Home features</h2><ul><li>Washer/dryer</li></ul></section>"
        + (" " * 800)
        + "</main>"
    )
    parsed_det = scraper._parse_jina_detail_payload(jina_html_detail)
    assert parsed_det["reachable"] is True
    assert parsed_det["valid"] is True
    assert parsed_det["sqft"] == 1950
    assert len(parsed_det["photo_urls"]) == 1
    assert "Washer/dryer" in parsed_det["features"]


@pytest.mark.asyncio
async def test_quiet_daily_health_checkin_and_failure_alerts(tmp_path: Path) -> None:
    from datetime import datetime, timezone
    from src.scrapers.base import BaseScraper

    class SwitchableScraper(BaseScraper):
        source_name = "StreetEasy"

        def __init__(self, items: list[Listing]) -> None:
            super().__init__()
            self.items = items

        async def fetch_listings(self) -> list[Listing]:
            return list(self.items)

    seen_listing = Listing(
        listing_id="se:already-seen-1",
        source="StreetEasy",
        url="https://streeteasy.com/building/test/10a",
        address="200 East 82nd Street",
        unit="#10A",
        neighborhood="Yorkville",
        price=14000,
        bedrooms=3.0,
        bathrooms=2.5,
        floor_info="10th Floor",
        description="Already baselined listing.",
    )

    config = make_test_config(tmp_path)
    storage = LocalJSONStorage(config.local_storage_path)
    storage.save_baseline_seen_listing(seen_listing, "Already seen")

    scraper = SwitchableScraper([seen_listing])
    runner = UESRentalAgentRunner(config=config, storage=storage, scrapers=[scraper])

    sent_banners: list[tuple[str, bool]] = []

    async def fake_send_info(
        text_html: str,
        target_chat_id: int | None = None,
        disable_notification: bool = False,
    ) -> None:
        sent_banners.append((text_html, disable_notification))

    runner.bot.send_info_message = fake_send_info  # type: ignore[method-assign]

    # 1. Automatic scan at 6:00 AM EST (11:00 UTC) -> too early for daily check-in
    early_morning = datetime(2026, 11, 27, 11, 0, tzinfo=timezone.utc)
    await runner.run_scan_cycle(dry_run=False, is_automatic=True, now_utc=early_morning)
    assert len(sent_banners) == 0
    prof = storage.get_criteria_profile()
    assert prof.last_scan_scraped == 1
    assert prof.scans_completed_today == 1

    # 2. Automatic scan at 10:00 AM EST (15:00 UTC) -> sends ONE quiet daily check-in
    mid_morning = datetime(2026, 11, 27, 15, 0, tzinfo=timezone.utc)
    await runner.run_scan_cycle(dry_run=False, is_automatic=True, now_utc=mid_morning)
    assert len(sent_banners) == 1
    assert "Daily Health Check" in sent_banners[0][0]
    assert sent_banners[0][1] is True  # silent notification!

    # 3. Second daytime scan same day at 4:00 PM EST -> NO duplicate daily check-in
    afternoon = datetime(2026, 11, 27, 21, 0, tzinfo=timezone.utc)
    await runner.run_scan_cycle(dry_run=False, is_automatic=True, now_utc=afternoon)
    assert len(sent_banners) == 1
    assert storage.get_criteria_profile().scans_completed_today == 3

    # Verify /status shows automatic scan telemetry
    status_html = runner.bot._format_status_html()
    assert "Automatic Scan Health" in status_html
    assert "Healthy" in status_html
    assert "2026-11-27" in status_html

    # 4. Simulate two consecutive 0-listing scans -> fires one quiet failure warning
    scraper.items = []
    next_day_1 = datetime(2026, 11, 28, 14, 0, tzinfo=timezone.utc)
    next_day_2 = datetime(2026, 11, 28, 20, 0, tzinfo=timezone.utc)
    await runner.run_scan_cycle(dry_run=False, is_automatic=True, now_utc=next_day_1)
    assert len(sent_banners) == 1  # single blip doesn't spam
    await runner.run_scan_cycle(dry_run=False, is_automatic=True, now_utc=next_day_2)
    assert len(sent_banners) == 2
    assert "Automatic Scan Health Warning" in sent_banners[1][0]
    assert sent_banners[1][1] is True
    assert storage.get_criteria_profile().consecutive_failed_scans == 2

    # 5. Recovery resets failure counter and error message
    scraper.items = [seen_listing]
    next_day_3 = datetime(2026, 11, 29, 15, 0, tzinfo=timezone.utc)
    await runner.run_scan_cycle(dry_run=False, is_automatic=True, now_utc=next_day_3)
    recovered = storage.get_criteria_profile()
    assert recovered.consecutive_failed_scans == 0
    assert recovered.last_scan_error == ""
    assert len(sent_banners) == 3
    assert "Daily Health Check" in sent_banners[2][0]


@pytest.mark.asyncio
async def test_health_endpoint_supports_get_and_head_and_rejects_post(tmp_path: Path) -> None:
    import asyncio
    import httpx

    config = make_test_config(tmp_path)
    storage = LocalJSONStorage(config.local_storage_path)
    runner = UESRentalAgentRunner(config=config, storage=storage, scrapers=[MockUESScraper()])
    runner._last_scan_at = "2026-11-27T15:00:00+00:00"
    runner._last_scan_scraped = 50
    runner._consecutive_failed_scans = 0

    server = await asyncio.start_server(runner._handle_health_client, host="127.0.0.1", port=0)
    port = server.sockets[0].getsockname()[1]
    try:
        async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{port}", timeout=5.0) as client:
            r_get = await client.get("/healthz")
            assert r_get.status_code == 200
            assert r_get.headers.get("x-content-type-options") == "nosniff"
            assert r_get.headers.get("x-frame-options") == "DENY"
            data = r_get.json()
            assert data["status"] == "ok"
            assert data["last_scan_scraped"] == 50

            r_head = await client.head("/healthz")
            assert r_head.status_code == 200
            assert r_head.content == b""
            assert int(r_head.headers["content-length"]) == len(r_get.content)

            r_post = await client.post("/healthz")
            assert r_post.status_code == 405
            assert "HEAD" in r_post.headers.get("allow", "")

            r_missing = await client.get("/does-not-exist")
            assert r_missing.status_code == 404
    finally:
        server.close()
        await server.wait_closed()


def test_supabase_resilient_client_recycles_on_transport_error() -> None:
    import httpx
    from src.storage import SupabaseStorage, _ResilientPostgRESTClient

    with pytest.raises(ValueError, match="HTTPS"):
        SupabaseStorage(supabase_url="http://example.com", supabase_key="dummy")

    client = _ResilientPostgRESTClient(headers={"apikey": "test"}, timeout=5.0)
    attempts = {"n": 0}

    class FakeInner:
        def request(self, method: str, url: str, **kwargs: object) -> httpx.Response:
            attempts["n"] += 1
            if attempts["n"] == 1:
                raise httpx.RemoteProtocolError("Server disconnected")
            return httpx.Response(200, json={"ok": True})

        def close(self) -> None:
            pass

    client._client = FakeInner()  # type: ignore[assignment]
    client._recycle_client = lambda: setattr(client, "_client", FakeInner())  # type: ignore[method-assign]
    resp = client.get("https://example.supabase.co/rest/v1/listings")
    assert resp.status_code == 200
    assert attempts["n"] == 2


def test_failed_scan_quick_retry_backoff_schedule(tmp_path: Path) -> None:
    config = AgentConfig(
        gemini_api_key="",
        gemini_model="gemini-3.8-flash",
        storage_backend="local",
        local_storage_path=tmp_path / "backoff.json",
        scan_interval_minutes=360,
        enable_demo_mode=True,
    )
    storage = LocalJSONStorage(config.local_storage_path)
    runner = UESRentalAgentRunner(config=config, storage=storage, scrapers=[MockUESScraper()])

    runner._consecutive_failed_scans = 0
    assert runner._compute_next_sleep_seconds() == 21600.0  # 6 hours

    runner._consecutive_failed_scans = 1
    assert runner._compute_next_sleep_seconds() == 180.0  # 3 minutes

    runner._consecutive_failed_scans = 2
    assert runner._compute_next_sleep_seconds() == 600.0  # 10 minutes

    runner._consecutive_failed_scans = 3
    assert runner._compute_next_sleep_seconds() == 1800.0  # 30 minutes

    runner._consecutive_failed_scans = 4
    assert runner._compute_next_sleep_seconds() == 21600.0  # back to 6 hours


@pytest.mark.asyncio
async def test_jina_api_key_sanitization_and_402_unauthenticated_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import httpx
    from src.scrapers.streeteasy import StreetEasyUESScraper

    StreetEasyUESScraper._provider_cooldowns.clear()
    monkeypatch.setenv("JINA_API_KEY", ' "Bearer jina_test_key_123" ')
    assert StreetEasyUESScraper._clean_jina_api_key() == "jina_test_key_123"

    scraper = StreetEasyUESScraper()
    seen_auth_headers: list[str | None] = []

    class FakeClient:
        async def get(self, url: str, headers: dict[str, str], timeout: float) -> httpx.Response:
            auth = headers.get("Authorization")
            seen_auth_headers.append(auth)
            if auth:
                return httpx.Response(402, text="Insufficient balance")
            return httpx.Response(200, text="<main>" + ("x" * 1500) + "</main>")

    body = await scraper._fetch_via_jina(
        FakeClient(), "https://streeteasy.com/for-rent/ues/beds>=3", is_detail=False  # type: ignore[arg-type]
    )
    assert body is not None and "<main>" in body
    assert seen_auth_headers == ["Bearer jina_test_key_123", None]
    assert "jina_auth:402" in scraper.last_provider_trace
    assert StreetEasyUESScraper._is_provider_available("jina_auth") is False
    StreetEasyUESScraper._provider_cooldowns.clear()


@pytest.mark.asyncio
async def test_smart_early_stop_pagination_saves_tokens_on_seen_inventory() -> None:
    from src.scrapers.streeteasy import StreetEasyUESScraper

    scraper = StreetEasyUESScraper(max_pages=5)
    pages_fetched: list[int] = []

    async def fake_fetch_page(
        client: object, page: int
    ) -> tuple[list[Listing], int | None, bool]:
        pages_fetched.append(page)
        items = [
            Listing(
                listing_id=f"se:p{page}-{i}",
                source="StreetEasy",
                url=f"https://streeteasy.com/building/bldg-{page}-{i}/10a",
                address=f"{100 + page * 10 + i} East 80th Street",
                unit="#10A",
                neighborhood="Upper East Side",
                price=15000,
                bedrooms=3.0,
                bathrooms=2.0,
            )
            for i in range(10)
        ]
        return items, 50, True

    scraper._fetch_search_page_listings = fake_fetch_page  # type: ignore[method-assign]

    # When 8 listings on page 1 are already seen, pagination stops on page 1 (saves 4x calls)
    known_seen = {f"se:p1-{i}" for i in range(8)}
    items_fast = await scraper.fetch_listings(stop_if_seen_ids=known_seen)
    assert pages_fetched == [1]
    assert len(items_fast) == 10

    # Calibration mode (stop_if_seen_ids=None) still fetches all 5 pages
    pages_fetched.clear()
    items_full = await scraper.fetch_listings(stop_if_seen_ids=None)
    assert pages_fetched == [1, 2, 3, 4, 5]
    assert len(items_full) == 50


@pytest.mark.asyncio
async def test_outage_alert_fires_even_when_storage_is_unreachable(tmp_path: Path) -> None:
    config = make_test_config(tmp_path)
    storage = LocalJSONStorage(config.local_storage_path)
    runner = UESRentalAgentRunner(config=config, storage=storage, scrapers=[MockUESScraper()])

    def broken_get_profile() -> SearchCriteriaProfile:
        raise RuntimeError("Supabase unreachable")

    runner.storage.get_criteria_profile = broken_get_profile  # type: ignore[method-assign]

    sent_alerts: list[tuple[str, bool]] = []

    async def fake_send_info(
        text_html: str,
        target_chat_id: int | None = None,
        disable_notification: bool = False,
    ) -> None:
        sent_alerts.append((text_html, disable_notification))

    runner.bot.send_info_message = fake_send_info  # type: ignore[method-assign]

    # 1st failure: no alert yet
    await runner._record_scan_exception("Storage unavailable", error_code="ConnectError")
    assert len(sent_alerts) == 0
    assert runner._last_error_code == "ConnectError"

    # 2nd consecutive failure: sends quiet Telegram outage alert even though storage failed
    await runner._record_scan_exception("Storage unavailable", error_code="ConnectError")
    assert len(sent_alerts) == 1
    assert "Automatic Scan Health Warning" in sent_alerts[0][0]
    assert sent_alerts[0][1] is True

    # 3rd failure within 12h cooldown: rate-limited, no spam
    await runner._record_scan_exception("Storage unavailable", error_code="ConnectError")
    assert len(sent_alerts) == 1


def test_supabase_save_criteria_profile_recovers_from_409_legacy_fk_and_hides_sentinel() -> None:
    import httpx
    from src.storage import SYSTEM_CRITERIA_ROW_ID, SupabaseStorage

    storage = SupabaseStorage("https://example.supabase.co", "test-service-key")
    calls: list[tuple[str, str, dict[str, object]]] = []
    has_sentinel_listing = {"present": False}

    class FakePostgREST:
        def get(self, url: str, **kwargs: object) -> httpx.Response:
            calls.append(("GET", url, dict(kwargs)))
            req = httpx.Request("GET", url)
            if url.endswith("/feedback_memory"):
                return httpx.Response(200, json=[], request=req)
            if url.endswith("/listings"):
                return httpx.Response(
                    200,
                    json=[
                        {
                            "listing_id": SYSTEM_CRITERIA_ROW_ID,
                            "address": "__system__",
                            "unit": "",
                            "url": "https://streeteasy.com",
                            "alerted": False,
                        },
                        {
                            "listing_id": "se:real-1",
                            "address": "1185 Park Avenue",
                            "unit": "15B",
                            "url": "https://streeteasy.com/building/1185-park-avenue/15b",
                            "alerted": True,
                        },
                    ],
                    request=req,
                )
            return httpx.Response(200, json=[], request=req)

        def post(self, url: str, **kwargs: object) -> httpx.Response:
            calls.append(("POST", url, dict(kwargs)))
            req = httpx.Request("POST", url)
            if url.endswith("/feedback_memory") and not has_sentinel_listing["present"]:
                return httpx.Response(
                    409,
                    text='{"code":"23503","message":"insert or update on table feedback_memory violates foreign key constraint feedback_memory_listing_id_fkey"}',
                    request=req,
                )
            if url.endswith("/listings"):
                has_sentinel_listing["present"] = True
                return httpx.Response(201, json=[kwargs.get("json")], request=req)
            return httpx.Response(201, json=[kwargs.get("json")], request=req)

        def patch(self, url: str, **kwargs: object) -> httpx.Response:
            calls.append(("PATCH", url, dict(kwargs)))
            return httpx.Response(200, json=[kwargs.get("json")], request=httpx.Request("PATCH", url))

        def delete(self, url: str, **kwargs: object) -> httpx.Response:
            calls.append(("DELETE", url, dict(kwargs)))
            return httpx.Response(200, json=[], request=httpx.Request("DELETE", url))

    storage._client = FakePostgREST()  # type: ignore[assignment]

    profile = SearchCriteriaProfile(calibration_completed=True)
    saved = storage.save_criteria_profile(profile)
    assert saved.calibration_completed is True
    assert has_sentinel_listing["present"] is True

    # Sentinel row must be excluded from seen IDs, stats, and purge queries
    seen_ids, _ = storage.get_seen_identifiers()
    assert SYSTEM_CRITERIA_ROW_ID not in seen_ids
    assert seen_ids == {"se:real-1"}

    stats = storage.get_stats()
    assert stats["total_evaluated"] == 1
    assert stats["total_alerted"] == 1

    storage.purge_non_streeteasy_listings()
    storage.purge_all_listings_for_recalibration()
    delete_params = [c[2].get("params") for c in calls if c[0] == "DELETE"]
    assert any(
        isinstance(p, dict) and p.get("listing_id") == f"neq.{SYSTEM_CRITERIA_ROW_ID}"
        for p in delete_params
    )


def test_supabase_save_criteria_profile_recovers_from_409_duplicate_race() -> None:
    import httpx
    from src.storage import SupabaseStorage

    storage = SupabaseStorage("https://example.supabase.co", "test-service-key")
    methods: list[str] = []

    class FakeRaceClient:
        def get(self, url: str, **kwargs: object) -> httpx.Response:
            methods.append("GET")
            return httpx.Response(200, json=[], request=httpx.Request("GET", url))

        def post(self, url: str, **kwargs: object) -> httpx.Response:
            methods.append("POST")
            return httpx.Response(
                409,
                text='{"code":"23505","message":"duplicate key value violates unique constraint"}',
                request=httpx.Request("POST", url),
            )

        def patch(self, url: str, **kwargs: object) -> httpx.Response:
            methods.append("PATCH")
            return httpx.Response(200, json=[{}], request=httpx.Request("PATCH", url))

    storage._client = FakeRaceClient()  # type: ignore[assignment]
    storage.save_criteria_profile(SearchCriteriaProfile(calibration_completed=True))
    assert methods == ["GET", "POST", "PATCH"]


@pytest.mark.asyncio
async def test_healthz_binds_before_slow_storage_and_formats_http_error_code(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import asyncio
    import socket
    import time as time_mod
    import httpx
    from src.runner import _format_error_code

    req = httpx.Request("POST", "https://example.supabase.co/rest/v1/feedback_memory")
    resp = httpx.Response(409, request=req)
    assert _format_error_code(httpx.HTTPStatusError("conflict", request=req, response=resp)) == "HTTPStatusError:409"
    assert _format_error_code(RuntimeError("boom")) == "RuntimeError"

    # Find an ephemeral port
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        free_port = s.getsockname()[1]

    monkeypatch.setenv("PORT", str(free_port))
    monkeypatch.setenv("HEALTH_BIND_HOST", "127.0.0.1")

    config = make_test_config(tmp_path)
    storage = LocalJSONStorage(config.local_storage_path)
    runner = UESRentalAgentRunner(config=config, storage=storage, scrapers=[MockUESScraper()])

    storage_started = asyncio.Event()
    loop = asyncio.get_running_loop()

    def slow_get_profile() -> SearchCriteriaProfile:
        loop.call_soon_threadsafe(storage_started.set)
        time_mod.sleep(0.35)
        return SearchCriteriaProfile(
            calibration_completed=True,
            streeteasy_calibration_v3_completed=True,
        )

    runner.storage.get_criteria_profile = slow_get_profile  # type: ignore[method-assign]

    task = asyncio.create_task(runner.run_forever())
    try:
        await asyncio.wait_for(storage_started.wait(), timeout=2.0)
        # While storage.get_criteria_profile is still sleeping in a worker thread,
        # /healthz must ALREADY be listening and return 200 OK immediately.
        async with httpx.AsyncClient(timeout=1.0) as client:
            health_resp = await client.get(f"http://127.0.0.1:{free_port}/healthz")
        assert health_resp.status_code == 200
        assert health_resp.json()["status"] == "ok"
    finally:
        runner.request_shutdown()
        await asyncio.wait_for(task, timeout=5.0)


@pytest.mark.asyncio
async def test_threaded_health_server_responds_even_when_event_loop_blocked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import asyncio
    import threading
    import time as time_mod
    import httpx
    from src.health import HealthCheckServer

    server = HealthCheckServer(host="127.0.0.1", port=0)
    server.start()
    base_url = f"http://127.0.0.1:{server.port}"
    try:
        # Verify GET, HEAD, 404, 405, and security headers
        async with httpx.AsyncClient(base_url=base_url, timeout=2.0) as client:
            r_get = await client.get("/healthz")
            assert r_get.status_code == 200
            body = r_get.json()
            assert body["status"] == "ok"
            assert body["startup_stage"] == "booting"
            assert isinstance(body["uptime_seconds"], int)
            assert r_get.headers["x-content-type-options"] == "nosniff"
            assert r_get.headers["x-frame-options"] == "DENY"
            assert r_get.headers["cache-control"] == "no-store"

            r_head = await client.head("/healthz")
            assert r_head.status_code == 200
            assert r_head.content == b""

            r_404 = await client.get("/nope")
            assert r_404.status_code == 404

            r_405 = await client.post("/healthz")
            assert r_405.status_code == 405
            assert r_405.headers["allow"] == "GET, HEAD"

        # Now deliberately freeze the main asyncio event loop and prove a concurrent
        # client hitting /healthz STILL gets 200 OK well before the loop unblocks.
        result: dict[str, object] = {}

        def probe_from_external_client() -> None:
            t0 = time_mod.perf_counter()
            resp = httpx.get(f"{base_url}/healthz", timeout=1.0)
            result["status"] = resp.status_code
            result["elapsed"] = time_mod.perf_counter() - t0

        probe_thread = threading.Thread(target=probe_from_external_client)
        probe_thread.start()
        time_mod.sleep(0.35)  # Intentionally block the asyncio event loop thread
        probe_thread.join(timeout=2.0)

        assert result.get("status") == 200
        assert float(result.get("elapsed", 99.0)) < 0.25

        # Verify runner reuses a pre-bound HealthCheckServer without rebinding PORT
        monkeypatch.setenv("PORT", str(server.port))
        monkeypatch.setenv("HEALTH_BIND_HOST", "127.0.0.1")
        config = make_test_config(tmp_path)
        storage = LocalJSONStorage(config.local_storage_path)
        storage.save_criteria_profile(
            SearchCriteriaProfile(
                calibration_completed=True,
                streeteasy_calibration_v3_completed=True,
            )
        )
        runner = UESRentalAgentRunner(
            config=config,
            storage=storage,
            scrapers=[MockUESScraper()],
            health_server=server,
        )
        run_task = asyncio.create_task(runner.run_forever())
        try:
            deadline = time_mod.monotonic() + 3.0
            payload: dict[str, object] = {}
            while time_mod.monotonic() < deadline:
                payload = server.get_payload()
                if payload.get("startup_stage") == "running" and payload.get("last_scan_at"):
                    break
                await asyncio.sleep(0.05)

            assert payload.get("startup_stage") == "running"
            assert payload.get("last_scan_at") is not None
            assert int(payload.get("last_scan_scraped", 0)) >= 1
        finally:
            runner.request_shutdown()
            await asyncio.wait_for(run_task, timeout=5.0)
    finally:
        server.close()


def test_evaluator_prioritizes_gemini_3_8_flash_with_fallback(tmp_path: Path) -> None:
    config = make_test_config(tmp_path)
    storage = LocalJSONStorage(config.local_storage_path)
    evaluator = GeminiListingEvaluator(config=config, storage=storage)
    models = evaluator._candidate_models()
    assert models[0] == "gemini-3.8-flash"
    assert "gemini-3.6-flash" in models[1:]


@pytest.mark.asyncio
async def test_main_once_automatic_initializes_and_shuts_down_telegram_bot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import main as main_mod
    import src.runner as runner_mod

    monkeypatch.setenv("STORAGE_BACKEND", "local")
    monkeypatch.setenv("LOCAL_STORAGE_PATH", "once_auto_test.json")
    monkeypatch.setenv("ENABLE_DEMO_MODE", "true")
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "")

    events: list[str] = []

    class FakeBotApp:
        async def initialize(self) -> None:
            events.append("initialize")

        async def shutdown(self) -> None:
            events.append("shutdown")

    orig_init = runner_mod.UESRentalAgentRunner.__init__

    def patched_init(self, *args, **kwargs):
        orig_init(self, *args, **kwargs)
        self.bot.app = FakeBotApp()

    async def fake_run_scan_cycle(
        self, dry_run: bool = False, is_automatic: bool = False, now_utc=None
    ):
        events.append(f"scan:dry_run={dry_run}:automatic={is_automatic}")
        return runner_mod.ScanCycleReport()

    monkeypatch.setattr(runner_mod.UESRentalAgentRunner, "__init__", patched_init)
    monkeypatch.setattr(runner_mod.UESRentalAgentRunner, "run_scan_cycle", fake_run_scan_cycle)

    args = main_mod.parse_args(["--once", "--automatic", "--demo"])
    exit_code = await main_mod.async_main(args)
    assert exit_code == 0
    assert events == ["initialize", "scan:dry_run=False:automatic=True", "shutdown"]


def test_feedback_and_quick_reason_keyboards_respect_telegram_64_byte_limit() -> None:
    from src.bot import (
        TELEGRAM_CALLBACK_DATA_MAX_BYTES,
        build_quick_reasons_keyboard,
    )

    for listing_id in (
        "se:999",
        "se:the-carnegie-park-200-east-94-street-new_york-12a",  # 52 bytes (previously broke qreason|)
        "se:" + "very-long-building-name-upper-east-side-" * 3 + "ph1",  # > 120 bytes
    ):
        for kb in (
            build_feedback_keyboard(listing_id),
            build_quick_reasons_keyboard(listing_id),
        ):
            for row in kb.inline_keyboard:
                for btn in row:
                    assert btn.callback_data is not None
                    assert len(btn.callback_data.encode("utf-8")) <= TELEGRAM_CALLBACK_DATA_MAX_BYTES


@pytest.mark.asyncio
async def test_no_vote_and_quick_reason_callbacks_handle_long_slugs_and_stale_queries(
    tmp_path: Path,
) -> None:
    from types import SimpleNamespace
    from src.bot import TelegramAgentBot

    config = make_test_config(tmp_path)
    storage = LocalJSONStorage(config.local_storage_path)
    evaluator = GeminiListingEvaluator(config=config, storage=storage)
    bot = TelegramAgentBot(config=config, storage=storage, evaluator=evaluator)

    long_listing_id = "se:the-carnegie-park-200-east-94-street-new_york-penthouse-12a-extremely-long"
    replies: list[tuple[str, object]] = []

    class FakeMessage:
        def __init__(self, text: str) -> None:
            self.text = text
            self.message_id = 42

        async def reply_text(self, text: str, **kwargs):
            replies.append((text, kwargs.get("reply_markup")))
            return SimpleNamespace(message_id=99)

    class FakeCallbackQuery:
        def __init__(self, data: str, message: FakeMessage, fail_answer: bool = False) -> None:
            self.data = data
            self.message = message
            self._fail_answer = fail_answer
            self.answered: list[str | None] = []

        async def edit_message_reply_markup(self, reply_markup=None) -> None:
            return None

        async def answer(self, text: str | None = None, show_alert: bool = False) -> None:
            if self._fail_answer:
                raise RuntimeError("Query is too old and response timeout expired")
            self.answered.append(text)

    chat_id = config.telegram_allowed_chat_id or 12345
    alert_msg = FakeMessage(f"Listing card\nID: {long_listing_id}")
    # Simulates an over-64-byte listing_id whose vote button omitted the suffix, plus a stale query.answer
    no_query = FakeCallbackQuery("vote|NO|", alert_msg, fail_answer=True)
    no_update = SimpleNamespace(
        effective_chat=SimpleNamespace(id=chat_id),
        callback_query=no_query,
    )

    await bot.handle_vote_callback(no_update, SimpleNamespace())

    feedback_rows = storage.get_all_feedback()
    assert len(feedback_rows) == 1
    assert feedback_rows[0].listing_id == long_listing_id
    assert feedback_rows[0].vote == "NO"
    pending = storage.get_pending_feedback_prompt(chat_id)
    assert pending is not None
    assert pending.listing_id == long_listing_id
    assert len(replies) == 1
    quick_kb = replies[0][1]
    assert quick_kb is not None
    # Every quick-reason button must stay within 64 bytes
    kitchen_btn = quick_kb.inline_keyboard[0][1]
    assert kitchen_btn.callback_data == "qr|kc|"

    # Tapping the compact quick-reason button resolves the long listing_id from Ref:/pending prompt
    qr_msg = FakeMessage(f"👎 Marked NO\nRef: {long_listing_id}")
    qr_query = FakeCallbackQuery("qr|kc|", qr_msg)
    qr_update = SimpleNamespace(
        effective_chat=SimpleNamespace(id=chat_id),
        callback_query=qr_query,
    )
    await bot.handle_quick_reason_callback(qr_update, SimpleNamespace())

    updated = storage.get_all_feedback()
    assert "open enough" in updated[0].reason.lower()
    assert storage.get_pending_feedback_prompt(chat_id) is None

    # Legacy `qreason|<long_key>|<id>` format must still work for already-sent Telegram cards
    legacy_query = FakeCallbackQuery("qreason|rooms_small|se:legacy-1", FakeMessage("legacy"))
    legacy_update = SimpleNamespace(
        effective_chat=SimpleNamespace(id=chat_id),
        callback_query=legacy_query,
    )
    await bot.handle_quick_reason_callback(legacy_update, SimpleNamespace())
    by_id = {f.listing_id: f for f in storage.get_all_feedback()}
    assert "too small" in by_id["se:legacy-1"].reason.lower()


@pytest.mark.asyncio
async def test_runner_starts_telegram_polling_without_dropping_pending_updates(
    tmp_path: Path,
) -> None:
    config = make_test_config(tmp_path)
    storage = LocalJSONStorage(config.local_storage_path)
    storage.save_criteria_profile(
        SearchCriteriaProfile(
            calibration_completed=True,
            streeteasy_calibration_v3_completed=True,
        )
    )
    runner = UESRentalAgentRunner(
        config=config,
        storage=storage,
        scrapers=[MockUESScraper()],
    )

    polling_kwargs: list[dict[str, object]] = []

    class FakeUpdater:
        running = False

        async def start_polling(self, **kwargs) -> None:
            polling_kwargs.append(kwargs)
            self.running = True

        async def stop(self) -> None:
            self.running = False

    class FakeApp:
        running = False
        updater = FakeUpdater()

        async def initialize(self) -> None:
            return None

        async def start(self) -> None:
            self.running = True

        async def stop(self) -> None:
            self.running = False

        async def shutdown(self) -> None:
            return None

    async def noop_menu() -> None:
        return None

    async def noop_scan(is_automatic: bool = False):
        runner.request_shutdown()
        return None

    runner.bot.app = FakeApp()  # type: ignore[assignment]
    runner.bot.register_bot_commands_menu = noop_menu  # type: ignore[method-assign]
    runner.run_scan_cycle = noop_scan  # type: ignore[method-assign]

    await runner.run_forever()
    assert polling_kwargs == [{"drop_pending_updates": False}]
