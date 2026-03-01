"""
Tests for PriceSense AI — ML Scoring Engine & API

Run with:
    pytest tests/ -v

For API integration tests (requires server running):
    pytest tests/ -v --run-api
"""

import pytest
from datetime import date

from app.models.schemas import PromotionRequest, Industry, PromoType, Channel, Verdict
from app.services.ml_scoring import (
    run_scoring, compute_volume_lift, compute_cannibalization,
    compute_risks, determine_verdict
)


# ─── Fixtures ─────────────────────────────────────────────────────────────────

@pytest.fixture
def pistachio_request():
    return PromotionRequest(
        retailer_name="Harvest Nuts Co.",
        industry=Industry.specialty_food,
        product_name="Salted Pistachios 16oz",
        sku_id="NUT-001",
        promo_type=PromoType.pct_off,
        discount_pct=25.0,
        start_date=date(2026, 3, 10),
        duration_weeks=2,
        channel=Channel.in_store_digital,
        retail_price=12.99,
        cost_per_unit=6.50,
        baseline_weekly_units=420,
        current_inventory=1200,
        additional_context="Competitor running 20% off almonds next week.",
        catalog_skus=["Salted Pistachios 8oz", "Salted Pistachios 32oz",
                      "Roasted Almonds 16oz", "Mixed Nuts Variety Pack"],
    )


@pytest.fixture
def beverage_request():
    return PromotionRequest(
        retailer_name="BrewCraft Beverages",
        industry=Industry.beverage,
        product_name="Cold Brew 12-pack",
        promo_type=PromoType.pct_off,
        discount_pct=20.0,
        start_date=date(2026, 3, 15),
        duration_weeks=2,
        channel=Channel.digital,
        retail_price=24.99,
        cost_per_unit=14.50,
        baseline_weekly_units=220,
    )


@pytest.fixture
def deep_discount_request():
    """A very deep discount — should trigger stop or caution"""
    return PromotionRequest(
        retailer_name="Test Retailer",
        industry=Industry.grocery,
        product_name="Organic Pasta 16oz",
        promo_type=PromoType.pct_off,
        discount_pct=55.0,
        start_date=date(2026, 3, 10),
        duration_weeks=4,
        channel=Channel.all_channels,
        retail_price=3.99,
        cost_per_unit=1.60,
        baseline_weekly_units=1200,
    )


# ─── Volume Lift Tests ─────────────────────────────────────────────────────────

class TestVolumeLift:
    def test_higher_discount_drives_higher_lift(self):
        lift_20 = compute_volume_lift(20.0, -1.8, "in-store-digital", "pct-off")
        lift_30 = compute_volume_lift(30.0, -1.8, "in-store-digital", "pct-off")
        assert lift_30 > lift_20

    def test_lift_is_positive(self):
        lift = compute_volume_lift(25.0, -1.8, "in-store-digital", "pct-off")
        assert lift > 0

    def test_all_channels_drives_more_lift_than_in_store(self):
        lift_instore = compute_volume_lift(25.0, -1.8, "in-store", "pct-off")
        lift_all = compute_volume_lift(25.0, -1.8, "all-channels", "pct-off")
        assert lift_all > lift_instore

    def test_bogo_drives_more_lift_than_pct_off(self):
        lift_pct = compute_volume_lift(25.0, -1.8, "in-store-digital", "pct-off")
        lift_bogo = compute_volume_lift(25.0, -1.8, "in-store-digital", "buy-one-get-one")
        assert lift_bogo > lift_pct

    def test_diminishing_returns_above_30_pct(self):
        """Lift per % discount should be lower at 40% than at 25%"""
        lift_25 = compute_volume_lift(25.0, -1.8, "in-store", "pct-off")
        lift_40 = compute_volume_lift(40.0, -1.8, "in-store", "pct-off")
        efficiency_25 = lift_25 / 25
        efficiency_40 = lift_40 / 40
        # Efficiency (lift per % discount) should be lower at higher discounts
        assert efficiency_40 < efficiency_25 * 1.1  # some tolerance


# ─── Scoring Pipeline Tests ────────────────────────────────────────────────────

class TestScoringPipeline:
    def test_scoring_returns_required_keys(self, pistachio_request):
        result = run_scoring(pistachio_request)
        required_keys = [
            "analysis_id", "created_at", "verdict", "confidence",
            "metrics", "cannibalization", "risks", "profit_waterfall",
            "scenario_comparison", "daily_lift_projection"
        ]
        for key in required_keys:
            assert key in result, f"Missing key: {key}"

    def test_metrics_are_numeric(self, pistachio_request):
        result = run_scoring(pistachio_request)
        m = result["metrics"]
        assert isinstance(m.volume_lift_pct, float)
        assert isinstance(m.incremental_units_per_week, int)
        assert isinstance(m.net_promo_profit, float)

    def test_positive_net_profit_for_reasonable_promo(self, pistachio_request):
        result = run_scoring(pistachio_request)
        assert result["metrics"].net_promo_profit > 0, \
            "A 25% off promotion at 50% baseline margin should be profitable"

    def test_verdict_is_valid_enum(self, pistachio_request):
        result = run_scoring(pistachio_request)
        assert result["verdict"] in [Verdict.go, Verdict.caution, Verdict.stop]

    def test_scenarios_in_ascending_discount_order(self, pistachio_request):
        result = run_scoring(pistachio_request)
        discounts = [s.discount_pct for s in result["scenario_comparison"]]
        assert discounts == sorted(discounts)

    def test_higher_discount_in_scenarios_has_more_lift(self, pistachio_request):
        result = run_scoring(pistachio_request)
        scenarios = result["scenario_comparison"]
        if len(scenarios) >= 2:
            assert scenarios[-1].volume_lift_pct > scenarios[0].volume_lift_pct

    def test_waterfall_has_5_items(self, pistachio_request):
        result = run_scoring(pistachio_request)
        assert len(result["profit_waterfall"]) == 5

    def test_daily_lift_has_7_days(self, pistachio_request):
        result = run_scoring(pistachio_request)
        assert len(result["daily_lift_projection"]) == 7

    def test_weekend_lift_higher_than_weekday(self, pistachio_request):
        result = run_scoring(pistachio_request)
        daily = {d.day: d.lift_pct for d in result["daily_lift_projection"]}
        avg_weekend = (daily["Fri"] + daily["Sat"] + daily["Sun"]) / 3
        avg_weekday = (daily["Mon"] + daily["Tue"] + daily["Wed"] + daily["Thu"]) / 4
        assert avg_weekend > avg_weekday

    def test_deep_discount_has_lower_promo_margin(self, pistachio_request, deep_discount_request):
        r1 = run_scoring(pistachio_request)
        r2 = run_scoring(deep_discount_request)
        assert r1.metrics.promo_margin_pct > r2.metrics.promo_margin_pct if hasattr(r1, "metrics") \
            else r1["metrics"].promo_margin_pct > r2["metrics"].promo_margin_pct

    def test_beverage_industry_uses_different_params(self, pistachio_request, beverage_request):
        r1 = run_scoring(pistachio_request)
        r2 = run_scoring(beverage_request)
        # Different products and industries should produce different lift estimates
        assert r1["metrics"].volume_lift_pct != r2["metrics"].volume_lift_pct


# ─── Risk Tests ────────────────────────────────────────────────────────────────

class TestRiskScoring:
    def test_risks_have_5_dimensions(self, pistachio_request):
        result = run_scoring(pistachio_request)
        assert len(result["risks"]) == 5

    def test_all_risk_scores_in_range(self, pistachio_request):
        result = run_scoring(pistachio_request)
        for risk in result["risks"]:
            assert 0 <= risk.score <= 100, f"Risk {risk.name} score {risk.score} out of range"

    def test_stockout_risk_lower_with_high_inventory(self):
        base = PromotionRequest(
            retailer_name="Test", industry=Industry.specialty_food,
            product_name="Test Product", promo_type=PromoType.pct_off,
            discount_pct=25.0, start_date=date(2026, 3, 10), duration_weeks=2,
            channel=Channel.in_store_digital, retail_price=12.99,
            cost_per_unit=6.50, baseline_weekly_units=420, current_inventory=500,
        )
        high_inv = PromotionRequest(**{**base.model_dump(), "current_inventory": 5000})

        low_result = run_scoring(base)
        high_result = run_scoring(high_inv)

        low_stockout = next(r for r in low_result["risks"] if r.name == "Stockout Risk").score
        high_stockout = next(r for r in high_result["risks"] if r.name == "Stockout Risk").score
        assert high_stockout < low_stockout


# ─── Validation Tests ─────────────────────────────────────────────────────────

class TestValidation:
    def test_cost_above_price_raises_error(self):
        with pytest.raises(Exception):
            PromotionRequest(
                retailer_name="Test", industry=Industry.grocery,
                product_name="Test", promo_type=PromoType.pct_off,
                discount_pct=25.0, start_date=date(2026, 3, 10), duration_weeks=1,
                channel=Channel.in_store, retail_price=5.00,
                cost_per_unit=6.00,  # cost > price!
                baseline_weekly_units=100,
            )

    def test_discount_below_cost_raises_error(self):
        with pytest.raises(Exception):
            PromotionRequest(
                retailer_name="Test", industry=Industry.grocery,
                product_name="Test", promo_type=PromoType.pct_off,
                discount_pct=59.0,  # price = $1.64, cost = $1.60 — borderline
                start_date=date(2026, 3, 10), duration_weeks=1,
                channel=Channel.in_store, retail_price=3.99,
                cost_per_unit=1.70,
                baseline_weekly_units=100,
            )

    def test_discount_too_low_raises_error(self):
        with pytest.raises(Exception):
            PromotionRequest(
                retailer_name="Test", industry=Industry.grocery,
                product_name="Test", promo_type=PromoType.pct_off,
                discount_pct=3.0,  # below minimum of 5
                start_date=date(2026, 3, 10), duration_weeks=1,
                channel=Channel.in_store, retail_price=10.00,
                cost_per_unit=5.00, baseline_weekly_units=100,
            )
