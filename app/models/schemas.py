"""
Pydantic models — request/response schemas for the PriceSense API
"""

from pydantic import BaseModel, Field, field_validator
from typing import Optional, List, Literal
from datetime import date
from enum import Enum


# ─── Enums ────────────────────────────────────────────────────────────────────

class Industry(str, Enum):
    specialty_food = "specialty-food"
    grocery = "grocery"
    beverage = "beverage"
    snacks = "snacks"
    health = "health"
    custom = "custom"


class PromoType(str, Enum):
    pct_off = "pct-off"
    bogo = "buy-one-get-one"
    dollar_off = "dollar-off"
    bundle = "bundle"
    tpr = "tpr"


class Channel(str, Enum):
    in_store = "in-store"
    digital = "digital"
    in_store_digital = "in-store-digital"
    circular = "circular"
    all_channels = "all-channels"


class Verdict(str, Enum):
    go = "go"
    caution = "caution"
    stop = "stop"


class ConfidenceLevel(str, Enum):
    high = "high"
    medium = "medium"
    low = "low"


class RiskLevel(str, Enum):
    low = "low"
    medium = "medium"
    high = "high"
    critical = "critical"


# ─── Request Models ───────────────────────────────────────────────────────────

class PromotionRequest(BaseModel):
    """Input payload for a promotion analysis"""

    # Identity
    retailer_name: str = Field(..., min_length=1, max_length=100, example="Harvest Nuts Co.")
    industry: Industry = Field(..., example="specialty-food")

    # Product
    product_name: str = Field(..., min_length=1, max_length=200, example="Salted Pistachios 16oz")
    sku_id: Optional[str] = Field(None, example="SKU-001")

    # Promotion
    promo_type: PromoType = Field(..., example="pct-off")
    discount_pct: float = Field(..., ge=5, le=60, example=25.0)
    start_date: date = Field(..., example="2026-03-10")
    duration_weeks: int = Field(..., ge=1, le=8, example=2)
    channel: Channel = Field(..., example="in-store-digital")

    # Financials
    retail_price: float = Field(..., gt=0, example=12.99)
    cost_per_unit: float = Field(..., gt=0, example=6.50)
    baseline_weekly_units: int = Field(..., gt=0, example=420)

    # Optional context
    additional_context: Optional[str] = Field(None, max_length=1000,
        example="Competitor running 20% off almonds next week.")
    current_inventory: Optional[int] = Field(None, gt=0, example=1200)
    catalog_skus: Optional[List[str]] = Field(None, example=["Salted Pistachios 8oz", "Roasted Almonds 16oz"])

    @field_validator("cost_per_unit")
    @classmethod
    def cost_must_be_less_than_price(cls, v, info):
        if "retail_price" in info.data and v >= info.data["retail_price"]:
            raise ValueError("cost_per_unit must be less than retail_price")
        return v

    @field_validator("discount_pct")
    @classmethod
    def discount_must_be_reasonable(cls, v, info):
        if "retail_price" in info.data and "cost_per_unit" in info.data:
            promo_price = info.data["retail_price"] * (1 - v / 100)
            if promo_price < info.data["cost_per_unit"]:
                raise ValueError(
                    f"Discount of {v}% would price the product below cost. "
                    "This promotion would generate negative contribution margin."
                )
        return v


# ─── Response Sub-models ──────────────────────────────────────────────────────

class KeyMetrics(BaseModel):
    volume_lift_pct: float = Field(..., description="Projected % increase in units sold")
    incremental_units_per_week: int
    incremental_gross_profit: float = Field(..., description="$ incremental GP over promotion period")
    cannibalization_loss: float = Field(..., description="$ lost from adjacent SKUs")
    net_promo_profit: float = Field(..., description="Net profit vs. no promotion")
    baseline_margin_pct: float
    promo_margin_pct: float
    roi_pct: float = Field(..., description="Return on promotional investment")


class CannibalizedSKU(BaseModel):
    product_name: str
    estimated_weekly_units_lost: float
    estimated_margin_impact: float
    risk_level: RiskLevel
    cross_price_elasticity: float


class RiskItem(BaseModel):
    name: str
    score: int = Field(..., ge=0, le=100)
    level: RiskLevel
    explanation: str


class ScenarioResult(BaseModel):
    discount_pct: float
    volume_lift_pct: float
    net_profit: float
    cannibalization_level: str
    stockout_risk: str
    is_recommended: bool


class WaterfallItem(BaseModel):
    label: str
    value: float
    type: Literal["positive", "negative", "total", "baseline"]


class DayLift(BaseModel):
    day: str
    lift_pct: float
    is_weekend: bool


class AIInsight(BaseModel):
    type: Literal["positive", "warning", "info", "alert"]
    title: str
    body: str


class AnalysisResponse(BaseModel):
    """Full promotion analysis response"""

    # Identity
    analysis_id: str
    retailer_name: str
    product_name: str
    discount_pct: float
    promo_type: str
    duration_weeks: int
    channel: str
    created_at: str

    # Top-level verdict
    verdict: Verdict
    verdict_title: str
    verdict_summary: str
    confidence: ConfidenceLevel
    confidence_score: int = Field(..., ge=0, le=100)

    # Core metrics
    metrics: KeyMetrics

    # Detailed analysis
    cannibalization: List[CannibalizedSKU]
    risks: List[RiskItem]
    profit_waterfall: List[WaterfallItem]
    scenario_comparison: List[ScenarioResult]
    daily_lift_projection: List[DayLift]
    ai_insights: List[AIInsight]

    # AI-generated narrative (from Claude)
    ai_narrative: str = Field(..., description="Full AI analysis narrative from Claude")
    ai_recommendation_detail: str
    suggested_modifications: List[str]


# ─── Other endpoint models ────────────────────────────────────────────────────

class CatalogProduct(BaseModel):
    sku_id: str
    product_name: str
    category: str
    retail_price: float
    cost_per_unit: float
    weekly_units: int
    gross_margin_pct: float
    price_elasticity: float
    last_promo_date: Optional[str]
    promo_count_12m: int


class HistoryItem(BaseModel):
    analysis_id: str
    product_name: str
    discount_pct: float
    verdict: Verdict
    net_profit: float
    created_at: str
    retailer_name: str
