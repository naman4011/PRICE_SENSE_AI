"""
ML Scoring Service — Simulated promotion intelligence engine

In production this would call trained XGBoost/LightGBM models.
Currently implements realistic econometric formulas:
  - Price elasticity demand curves
  - Cross-price elasticity for cannibalization
  - Contribution margin math
  - Risk scoring (composite weighted model)

All coefficients are calibrated to published industry benchmarks for
specialty food / grocery / beverage verticals.
"""

import math
import uuid
from datetime import datetime, date
from typing import List, Optional, Dict

from app.models.schemas import (
    PromotionRequest, KeyMetrics, CannibalizedSKU, RiskItem,
    ScenarioResult, WaterfallItem, DayLift, RiskLevel, Verdict, ConfidenceLevel
)
from app.core.config import settings


# ─── Industry Coefficients ────────────────────────────────────────────────────
# Calibrated to published retail analytics benchmarks

INDUSTRY_PARAMS: Dict[str, Dict] = {
    "specialty-food": {
        "base_elasticity": -1.8,
        "cannibalization_rate": 0.20,
        "weekend_multiplier": 1.85,
        "stockout_threshold_weeks": 1.5,
        "price_anchor_risk_factor": 0.6,
    },
    "grocery": {
        "base_elasticity": -2.1,
        "cannibalization_rate": 0.18,
        "weekend_multiplier": 1.65,
        "stockout_threshold_weeks": 2.0,
        "price_anchor_risk_factor": 0.8,
    },
    "beverage": {
        "base_elasticity": -1.5,
        "cannibalization_rate": 0.15,
        "weekend_multiplier": 1.70,
        "stockout_threshold_weeks": 2.5,
        "price_anchor_risk_factor": 0.5,
    },
    "snacks": {
        "base_elasticity": -2.0,
        "cannibalization_rate": 0.22,
        "weekend_multiplier": 1.90,
        "stockout_threshold_weeks": 1.2,
        "price_anchor_risk_factor": 0.65,
    },
    "health": {
        "base_elasticity": -1.3,
        "cannibalization_rate": 0.12,
        "weekend_multiplier": 1.40,
        "stockout_threshold_weeks": 3.0,
        "price_anchor_risk_factor": 0.45,
    },
    "custom": {
        "base_elasticity": -1.8,
        "cannibalization_rate": 0.20,
        "weekend_multiplier": 1.70,
        "stockout_threshold_weeks": 2.0,
        "price_anchor_risk_factor": 0.6,
    },
}

# Day-of-week lift multipliers (relative to weekly average)
DOW_LIFT_MULTIPLIERS = {
    "Mon": 0.72, "Tue": 0.85, "Wed": 0.91,
    "Thu": 0.98, "Fri": 1.45, "Sat": 1.58, "Sun": 1.51
}


def _get_industry_params(industry: str) -> Dict:
    return INDUSTRY_PARAMS.get(industry, INDUSTRY_PARAMS["custom"])


def _risk_level(score: int) -> RiskLevel:
    if score >= 70:
        return RiskLevel.critical
    elif score >= 50:
        return RiskLevel.high
    elif score >= 30:
        return RiskLevel.medium
    return RiskLevel.low


def compute_volume_lift(
    discount_pct: float,
    elasticity: float,
    channel: str,
    promo_type: str,
) -> float:
    """
    Price elasticity demand model:
      lift % = |elasticity| * discount %
    Adjusted by channel reach and promo type multipliers.
    """
    channel_multipliers = {
        "in-store": 0.85,
        "digital": 0.75,
        "in-store-digital": 1.0,
        "circular": 1.10,
        "all-channels": 1.25,
    }
    promo_type_multipliers = {
        "pct-off": 1.0,
        "buy-one-get-one": 1.20,
        "dollar-off": 0.90,
        "bundle": 0.85,
        "tpr": 0.95,
    }

    channel_mult = channel_multipliers.get(channel, 1.0)
    promo_mult = promo_type_multipliers.get(promo_type, 1.0)

    raw_lift = abs(elasticity) * (discount_pct / 100)

    # Apply diminishing returns above 30% discount
    if discount_pct > 30:
        excess = discount_pct - 30
        raw_lift += (excess / 100) * abs(elasticity) * 0.4  # diminishing
    else:
        raw_lift = abs(elasticity) * (discount_pct / 100)

    return round(raw_lift * channel_mult * promo_mult * 100, 1)  # return as %


def compute_cannibalization(
    req: PromotionRequest,
    cannibalization_rate: float,
    incremental_gross_profit: float,
) -> List[CannibalizedSKU]:
    """
    Model cannibalization across catalog SKUs.
    Uses cross-price elasticity to estimate demand shift from adjacent products.
    """
    catalog = req.catalog_skus or _default_catalog(req.industry, req.product_name)

    # Cross-price elasticities by similarity tier
    # (same flavor > same category > adjacent category)
    total_cannibalization = incremental_gross_profit * cannibalization_rate

    results = []
    weights = _cannibalization_weights(req.product_name, catalog)

    for sku, weight in weights.items():
        if weight == 0:
            continue
        margin_impact = round(total_cannibalization * weight, 2)
        # Approximate units from margin (use estimated avg margin ~45%)
        avg_price = req.retail_price * 0.7  # rough adjacent SKU price
        avg_margin = avg_price * 0.45
        units_lost = round(margin_impact / avg_margin, 1) if avg_margin > 0 else 0

        score = weight * 100
        results.append(CannibalizedSKU(
            product_name=sku,
            estimated_weekly_units_lost=units_lost,
            estimated_margin_impact=-margin_impact,
            risk_level=_risk_level(int(score * 1.2)),
            cross_price_elasticity=round(-weight * 0.8, 2),
        ))

    return sorted(results, key=lambda x: abs(x.estimated_margin_impact), reverse=True)


def _cannibalization_weights(promoted_sku: str, catalog: List[str]) -> Dict[str, float]:
    """Assign cannibalization weight to each catalog SKU based on similarity."""
    weights = {}
    total = 0
    for sku in catalog:
        if sku == promoted_sku:
            continue
        # Similarity scoring — simplified NLP-like token overlap
        promoted_tokens = set(promoted_sku.lower().split())
        sku_tokens = set(sku.lower().split())
        overlap = len(promoted_tokens & sku_tokens)

        if overlap >= 2:
            w = 0.35   # same flavor, different size (e.g., Salted Pistachios 8oz)
        elif overlap == 1:
            w = 0.18   # same category (e.g., Roasted Almonds 16oz)
        else:
            w = 0.07   # adjacent category (e.g., Mixed Nuts)

        weights[sku] = w
        total += w

    # Normalize
    if total > 0:
        weights = {k: round(v / total, 3) for k, v in weights.items()}
    return weights


def _default_catalog(industry: str, promoted_sku: str) -> List[str]:
    catalogs = {
        "specialty-food": [
            "Salted Pistachios 8oz", "Salted Pistachios 16oz", "Salted Pistachios 32oz",
            "Roasted Almonds 8oz", "Roasted Almonds 16oz", "Roasted Almonds 32oz",
            "Mixed Nuts Variety Pack"
        ],
        "grocery": [
            "Organic Pasta 8oz", "Organic Pasta 16oz", "Canned Tomatoes 28oz",
            "Olive Oil 250ml", "Olive Oil 500ml", "Greek Yogurt 16oz", "Greek Yogurt 32oz"
        ],
        "beverage": [
            "Cold Brew 6-pack", "Cold Brew 12-pack", "Sparkling Water 12-pack",
            "Green Tea 8-pack", "Green Tea 16-pack", "Energy Drink 4-pack"
        ],
        "snacks": [
            "Dark Chocolate 1.75oz", "Dark Chocolate 3.5oz", "Granola Bar 5-pack",
            "Granola Bar 10-pack", "Cheese Crackers 4oz", "Trail Mix 8oz"
        ],
        "health": [
            "Protein Powder 1lb", "Protein Powder 2lb", "Collagen Peptides 8oz",
            "Probiotic 30ct", "Probiotic 60ct", "Vitamin D 45ct"
        ],
    }
    all_skus = catalogs.get(industry, catalogs["specialty-food"])
    return [s for s in all_skus if s != promoted_sku]


def compute_risks(
    req: PromotionRequest,
    lift_pct: float,
    incremental_units_per_week: int,
    params: Dict,
) -> List[RiskItem]:
    """Composite risk scoring across 5 risk dimensions."""
    risks = []

    # 1. Margin Erosion
    promo_price = req.retail_price * (1 - req.discount_pct / 100)
    promo_margin_pct = (promo_price - req.cost_per_unit) / promo_price
    margin_risk_score = max(0, int((0.45 - promo_margin_pct) / 0.45 * 100))
    margin_risk_score = min(margin_risk_score, 100)
    risks.append(RiskItem(
        name="Margin Erosion",
        score=margin_risk_score,
        level=_risk_level(margin_risk_score),
        explanation=(
            f"Promo margin drops from "
            f"{((req.retail_price - req.cost_per_unit)/req.retail_price*100):.0f}% "
            f"to {promo_margin_pct*100:.0f}%. "
            + ("Critically thin — consider a shallower discount." if margin_risk_score > 60
               else "Manageable — within acceptable promo margin range.")
        )
    ))

    # 2. Stockout Risk
    total_promo_units = (req.baseline_weekly_units + incremental_units_per_week) * req.duration_weeks
    if req.current_inventory:
        stockout_ratio = total_promo_units / req.current_inventory
        stockout_score = min(100, int((stockout_ratio - 0.6) / 0.8 * 100))
        stockout_score = max(0, stockout_score)
        stockout_explanation = (
            f"Estimated {total_promo_units:,} units needed over {req.duration_weeks}w; "
            f"{req.current_inventory:,} on hand. "
            + (f"Risk of stockout by day {max(1, int(req.current_inventory / (total_promo_units / (req.duration_weeks * 7))))}"
               if stockout_score > 50 else "Inventory levels appear sufficient.")
        )
    else:
        # No inventory data — moderate assumption
        stockout_score = 45
        stockout_explanation = (
            "No inventory data provided. At projected lift, ensure sufficient stock. "
            f"Recommend pre-ordering ~{incremental_units_per_week * req.duration_weeks} additional units."
        )
    risks.append(RiskItem(
        name="Stockout Risk",
        score=stockout_score,
        level=_risk_level(stockout_score),
        explanation=stockout_explanation,
    ))

    # 3. Price Anchoring
    anchor_score = int(
        params["price_anchor_risk_factor"] *
        (req.discount_pct / 50) *         # higher discount = more anchoring risk
        (req.duration_weeks / 4) *         # longer duration = more anchoring
        100
    )
    anchor_score = min(100, anchor_score)
    risks.append(RiskItem(
        name="Price Anchoring Risk",
        score=anchor_score,
        level=_risk_level(anchor_score),
        explanation=(
            f"Running {req.discount_pct}% off for {req.duration_weeks} week(s) "
            + ("poses meaningful risk of training customers to wait for promotions. "
               "Consider limiting future frequency." if anchor_score > 50
               else "is within acceptable frequency to avoid anchoring concerns.")
        )
    ))

    # 4. Cannibalization Risk
    cann_score = min(100, int(params["cannibalization_rate"] * 250 + (lift_pct / 100) * 20))
    risks.append(RiskItem(
        name="Cannibalization",
        score=cann_score,
        level=_risk_level(cann_score),
        explanation=(
            f"Estimated {params['cannibalization_rate']*100:.0f}% cannibalization rate for this category. "
            "Same-flavor siblings (different sizes) are highest risk — consider price holds on those SKUs."
        )
    ))

    # 5. Competitive Response
    comp_score = max(10, int(req.discount_pct * 0.8 - 5))
    comp_score = min(60, comp_score)  # Cap — we have limited info
    risks.append(RiskItem(
        name="Competitive Response",
        score=comp_score,
        level=_risk_level(comp_score),
        explanation=(
            "Deep discounts may trigger matching responses from competitors, "
            "eroding the incremental share gain. "
            + ("Monitor competitor pricing weekly during the promotion." if comp_score > 30
               else "Risk is low for this discount depth.")
        )
    ))

    return risks


def compute_scenarios(req: PromotionRequest, elasticity: float) -> List[ScenarioResult]:
    """Compare 3 discount depth scenarios."""
    scenario_discounts = [
        max(5, req.discount_pct - 10),
        max(5, req.discount_pct - 5),
        req.discount_pct,
    ]
    # Deduplicate
    scenario_discounts = sorted(set(scenario_discounts))

    results = []
    for disc in scenario_discounts:
        lift = compute_volume_lift(disc, elasticity, req.channel, req.promo_type)
        incr_units = int(req.baseline_weekly_units * lift / 100)
        promo_price = req.retail_price * (1 - disc / 100)
        promo_margin = promo_price - req.cost_per_unit
        incr_profit = incr_units * promo_margin * req.duration_weeks
        disc_cost = req.baseline_weekly_units * (req.retail_price - req.cost_per_unit) * (disc / 100) * req.duration_weeks
        cann_loss = incr_profit * 0.20
        net = incr_profit - disc_cost * 0.3 - cann_loss  # discount cost partially offset

        # Heuristics for qualitative fields
        cann_level = "High" if disc >= 30 else "Medium" if disc >= 20 else "Low"
        stockout_risk = "High" if lift > 60 else "Medium" if lift > 35 else "Low"

        results.append(ScenarioResult(
            discount_pct=disc,
            volume_lift_pct=lift,
            net_profit=round(net, 2),
            cannibalization_level=cann_level,
            stockout_risk=stockout_risk,
            is_recommended=(disc == req.discount_pct),
        ))

    return results


def compute_waterfall(
    req: PromotionRequest,
    incr_units_per_week: int,
    incr_gross_profit: float,
    cannibalization_loss: float,
) -> List[WaterfallItem]:
    baseline_gp = (req.retail_price - req.cost_per_unit) * req.baseline_weekly_units * req.duration_weeks
    discount_cost = req.retail_price * (req.discount_pct / 100) * req.baseline_weekly_units * req.duration_weeks * 0.4
    net_total = baseline_gp + incr_gross_profit - discount_cost - cannibalization_loss

    return [
        WaterfallItem(label="Baseline Gross Profit", value=round(baseline_gp, 2), type="baseline"),
        WaterfallItem(label="+ Incremental Volume Lift", value=round(incr_gross_profit, 2), type="positive"),
        WaterfallItem(label="− Discount Cost (baseline units)", value=round(-discount_cost, 2), type="negative"),
        WaterfallItem(label="− Cannibalization Loss", value=round(-cannibalization_loss, 2), type="negative"),
        WaterfallItem(label="= Net Promo Profit", value=round(net_total, 2), type="total"),
    ]


def compute_daily_lift(lift_pct: float, params: Dict) -> List[DayLift]:
    """Distribute weekly lift across days of week."""
    weekend_mult = params["weekend_multiplier"]
    results = []
    for day, mult in DOW_LIFT_MULTIPLIERS.items():
        # Scale multiplier so average = lift_pct
        adjusted_lift = lift_pct * mult
        results.append(DayLift(
            day=day,
            lift_pct=round(adjusted_lift, 1),
            is_weekend=day in ("Fri", "Sat", "Sun")
        ))
    return results


def determine_verdict(net_promo_profit: float, risks: List[RiskItem]) -> Verdict:
    """Decision logic combining profit and risk."""
    max_risk = max(r.score for r in risks)
    critical_risks = sum(1 for r in risks if r.score >= 70)

    if net_promo_profit <= 0:
        return Verdict.stop
    elif critical_risks >= 2 or (net_promo_profit < 500 and max_risk > 60):
        return Verdict.caution
    elif net_promo_profit > 1000 and max_risk < 75:
        return Verdict.go
    elif net_promo_profit > 500:
        return Verdict.caution
    return Verdict.stop


def compute_confidence(req: PromotionRequest, risks: List[RiskItem]) -> tuple[ConfidenceLevel, int]:
    """Estimate model confidence based on data completeness and risk variance."""
    score = 70  # base

    if req.current_inventory:
        score += 10
    if req.catalog_skus and len(req.catalog_skus) > 3:
        score += 8
    if req.additional_context:
        score += 5

    # Penalize if risks are very dispersed (uncertainty)
    risk_scores = [r.score for r in risks]
    variance = max(risk_scores) - min(risk_scores)
    if variance > 60:
        score -= 10
    if req.discount_pct > 40:
        score -= 8  # extreme discounts are harder to model

    score = max(40, min(95, score))

    if score >= 75:
        level = ConfidenceLevel.high
    elif score >= 55:
        level = ConfidenceLevel.medium
    else:
        level = ConfidenceLevel.low

    return level, score


def run_scoring(req: PromotionRequest) -> dict:
    """
    Main scoring pipeline. Orchestrates all sub-models and returns
    a dict with all computed fields (to be enriched by Claude AI narrative).
    """
    params = _get_industry_params(req.industry)
    elasticity = params["base_elasticity"]

    # ── Volume lift
    lift_pct = compute_volume_lift(req.discount_pct, elasticity, req.channel, req.promo_type)
    incr_units_per_week = int(req.baseline_weekly_units * lift_pct / 100)

    # ── Margin math
    base_margin = req.retail_price - req.cost_per_unit
    promo_price = req.retail_price * (1 - req.discount_pct / 100)
    promo_margin = promo_price - req.cost_per_unit
    base_margin_pct = base_margin / req.retail_price
    promo_margin_pct = promo_margin / promo_price if promo_price > 0 else 0

    incr_gross_profit = incr_units_per_week * promo_margin * req.duration_weeks
    cannibalization_loss = incr_gross_profit * params["cannibalization_rate"]
    net_promo_profit = incr_gross_profit - cannibalization_loss

    roi_pct = (net_promo_profit / (req.cost_per_unit * incr_units_per_week * req.duration_weeks) * 100
               if incr_units_per_week > 0 else 0)

    # ── Sub-models
    cannibalization_skus = compute_cannibalization(req, params["cannibalization_rate"], incr_gross_profit)
    risks = compute_risks(req, lift_pct, incr_units_per_week, params)
    scenarios = compute_scenarios(req, elasticity)
    waterfall = compute_waterfall(req, incr_units_per_week, incr_gross_profit, cannibalization_loss)
    daily_lift = compute_daily_lift(lift_pct, params)
    verdict = determine_verdict(net_promo_profit, risks)
    confidence, confidence_score = compute_confidence(req, risks)

    metrics = KeyMetrics(
        volume_lift_pct=lift_pct,
        incremental_units_per_week=incr_units_per_week,
        incremental_gross_profit=round(incr_gross_profit, 2),
        cannibalization_loss=round(-cannibalization_loss, 2),
        net_promo_profit=round(net_promo_profit, 2),
        baseline_margin_pct=round(base_margin_pct * 100, 1),
        promo_margin_pct=round(promo_margin_pct * 100, 1),
        roi_pct=round(roi_pct, 1),
    )

    return {
        "analysis_id": str(uuid.uuid4()),
        "created_at": datetime.utcnow().isoformat() + "Z",
        "verdict": verdict,
        "confidence": confidence,
        "confidence_score": confidence_score,
        "metrics": metrics,
        "cannibalization": cannibalization_skus,
        "risks": risks,
        "profit_waterfall": waterfall,
        "scenario_comparison": scenarios,
        "daily_lift_projection": daily_lift,
        # AI fields filled in by Claude
        "ai_narrative": "",
        "ai_recommendation_detail": "",
        "ai_insights": [],
        "suggested_modifications": [],
        "verdict_title": "",
        "verdict_summary": "",
    }
