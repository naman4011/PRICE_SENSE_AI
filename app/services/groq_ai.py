"""
Groq AI Service — Calls Groq API (Llama 3) to generate:
  - Natural language analysis narrative
  - AI-powered insights
  - Verdict title and summary
  - Suggested modifications

The ML scoring engine produces the quantitative outputs.
Llama 3 (via Groq) enriches them with reasoning, context,
and human-readable explanations — extremely fast (~200ms).
"""

import json
import logging
from groq import Groq, APIConnectionError, RateLimitError, APIStatusError

from app.core.config import settings
from app.models.schemas import PromotionRequest, AIInsight, Verdict

logger = logging.getLogger(__name__)

# Groq client — initialised once at import time
client = Groq(api_key=settings.GROQ_API_KEY)


# ─── Prompts ──────────────────────────────────────────────────────────────────

def _build_system_prompt() -> str:
    return """You are PriceSense AI, an expert promotion analytics engine for mid-market retailers.
You analyze promotional strategies with deep knowledge of:
- Price elasticity and demand economics
- Category cannibalization dynamics
- Retail margin math and contribution profit
- Inventory and supply chain risk
- Consumer behavior and price anchoring

Your analysis is:
- DATA-DRIVEN: Ground every insight in the numbers provided
- SPECIFIC: Reference actual figures (e.g., "$1,760 net profit" not "positive returns")
- ACTIONABLE: Every insight should tell the retailer what to DO
- HONEST: Clearly call out risks even when recommending approval

CRITICAL: Respond ONLY with valid JSON. No markdown fences, no prose outside the JSON object."""


def _build_analysis_prompt(req: PromotionRequest, scoring: dict) -> str:
    metrics = scoring["metrics"]
    risks = scoring["risks"]
    verdict = scoring["verdict"]

    risk_summary = "\n".join([
        f"  - {r.name}: {r.score}/100 ({r.level}) — {r.explanation}"
        for r in risks
    ])

    cann_summary = "\n".join([
        f"  - {c.product_name}: -{c.estimated_weekly_units_lost} units/wk, "
        f"${abs(c.estimated_margin_impact):.0f} margin impact ({c.risk_level})"
        for c in scoring["cannibalization"][:4]
    ])

    return f"""Analyze this proposed retail promotion and return a JSON object with the exact fields specified.

PROMOTION DETAILS:
- Retailer: {req.retailer_name} ({req.industry} industry)
- Product: {req.product_name}
- Discount: {req.discount_pct}% off ({req.promo_type})
- Duration: {req.duration_weeks} week(s)
- Channel: {req.channel}
- Current retail price: ${req.retail_price}
- Cost per unit: ${req.cost_per_unit}
- Baseline weekly units: {req.baseline_weekly_units}
- Current inventory: {req.current_inventory or "not provided"}
- Additional context: {req.additional_context or "none"}

QUANTITATIVE ANALYSIS RESULTS (from ML scoring engine):
- Volume lift: +{metrics.volume_lift_pct}% (+{metrics.incremental_units_per_week} units/wk)
- Incremental gross profit: ${metrics.incremental_gross_profit:,.2f}
- Cannibalization loss: ${abs(metrics.cannibalization_loss):,.2f}
- Net promo profit: ${metrics.net_promo_profit:,.2f}
- Baseline margin: {metrics.baseline_margin_pct}% → Promo margin: {metrics.promo_margin_pct}%
- ROI: {metrics.roi_pct}%
- Model verdict: {verdict}

RISK SCORES:
{risk_summary}

CANNIBALIZATION BY SKU:
{cann_summary}

Return EXACTLY this JSON structure — no other text, no markdown, no backticks:
{{
  "verdict_title": "<short punchy verdict headline, e.g. '✅ Run it — watch inventory' or '⚠️ Modify before launching'>",
  "verdict_summary": "<2-3 sentence executive summary of the recommendation with specific numbers>",
  "ai_narrative": "<3-4 paragraph detailed analysis covering: (1) demand dynamics and why this lift is projected, (2) cannibalization impact and what to do about it, (3) profit math and how it compares to no-promo baseline, (4) top risk and mitigation. Be specific with numbers.>",
  "ai_recommendation_detail": "<1-2 paragraphs on exactly what the retailer should do — action steps, not just verdict>",
  "suggested_modifications": [
    "<specific modification 1, e.g. 'Pre-order 350 additional units before launch to prevent stockout by day 10'>",
    "<specific modification 2>",
    "<specific modification 3>"
  ],
  "ai_insights": [
    {{
      "type": "positive|warning|info|alert",
      "title": "<short insight title>",
      "body": "<2-3 sentence insight with specific data points and what to do>"
    }},
    {{
      "type": "positive|warning|info|alert",
      "title": "<short insight title>",
      "body": "<2-3 sentence insight>"
    }},
    {{
      "type": "positive|warning|info|alert",
      "title": "<short insight title>",
      "body": "<2-3 sentence insight>"
    }},
    {{
      "type": "positive|warning|info|alert",
      "title": "<short insight title>",
      "body": "<2-3 sentence insight>"
    }},
    {{
      "type": "positive|warning|info|alert",
      "title": "<short insight title>",
      "body": "<2-3 sentence insight>"
    }}
  ]
}}"""


# ─── Main function ─────────────────────────────────────────────────────────────

async def generate_ai_analysis(req: PromotionRequest, scoring: dict) -> dict:
    """
    Call Groq Llama 3 API to generate the narrative, insights, and
    recommendation detail. Returns a dict with AI-generated fields to
    merge into the scoring output.
    """
    logger.info(
        f"Calling Groq ({settings.GROQ_MODEL}) for analysis: "
        f"{req.product_name} @ {req.discount_pct}% off"
    )

    prompt = _build_analysis_prompt(req, scoring)

    try:
        response = client.chat.completions.create(
            model=settings.GROQ_MODEL,
            max_tokens=settings.GROQ_MAX_TOKENS,
            temperature=settings.GROQ_TEMPERATURE,
            messages=[
                {"role": "system", "content": _build_system_prompt()},
                {"role": "user",   "content": prompt},
            ],
            # Ask Groq to return JSON — enforced by the response_format param
            response_format={"type": "json_object"},
        )

        raw_text = response.choices[0].message.content.strip()

        logger.info(
            f"Groq response received. "
            f"Prompt tokens: {response.usage.prompt_tokens}, "
            f"Completion tokens: {response.usage.completion_tokens}, "
            f"Total: {response.usage.total_tokens}"
        )

        # Safety strip — remove markdown fences if the model added them anyway
        if raw_text.startswith("```"):
            parts = raw_text.split("```")
            raw_text = parts[1] if len(parts) > 1 else raw_text
            if raw_text.startswith("json"):
                raw_text = raw_text[4:]
        raw_text = raw_text.strip()

        ai_data = json.loads(raw_text)

        # Parse AIInsight objects
        ai_insights = [
            AIInsight(
                type=item.get("type", "info"),
                title=item.get("title", ""),
                body=item.get("body", ""),
            )
            for item in ai_data.get("ai_insights", [])
        ]

        return {
            "verdict_title":            ai_data.get("verdict_title", _fallback_verdict_title(scoring["verdict"])),
            "verdict_summary":          ai_data.get("verdict_summary", ""),
            "ai_narrative":             ai_data.get("ai_narrative", ""),
            "ai_recommendation_detail": ai_data.get("ai_recommendation_detail", ""),
            "suggested_modifications":  ai_data.get("suggested_modifications", []),
            "ai_insights":              ai_insights,
        }

    except APIConnectionError as e:
        logger.error(f"Groq API connection error: {e}")
        return _fallback_ai_response(req, scoring)
    except RateLimitError as e:
        logger.warning(f"Groq rate limit hit: {e}")
        return _fallback_ai_response(req, scoring)
    except APIStatusError as e:
        logger.error(f"Groq API error {e.status_code}: {e.message}")
        return _fallback_ai_response(req, scoring)
    except json.JSONDecodeError as e:
        logger.error(f"Failed to parse Groq JSON response: {e}\nRaw: {raw_text[:300]}")
        return _fallback_ai_response(req, scoring)
    except Exception as e:
        logger.error(f"Unexpected error calling Groq: {e}", exc_info=True)
        return _fallback_ai_response(req, scoring)


# ─── Helpers ──────────────────────────────────────────────────────────────────

def _fallback_verdict_title(verdict: Verdict) -> str:
    return {
        Verdict.go:      "✅ Run the Promotion",
        Verdict.caution: "⚠️ Proceed with Modifications",
        Verdict.stop:    "❌ Do Not Run This Promotion",
    }.get(verdict, "Analysis Complete")


def _fallback_ai_response(req: PromotionRequest, scoring: dict) -> dict:
    """
    Rule-based fallback when Groq API is unavailable.
    Provides deterministic text outputs from scoring data so the API never fails.
    """
    metrics = scoring["metrics"]
    verdict = scoring["verdict"]

    verdict_titles = {
        Verdict.go:      "✅ Run the Promotion — monitor inventory closely",
        Verdict.caution: "⚠️ Modify before launching — risk profile elevated",
        Verdict.stop:    "❌ Do not run — negative net return projected",
    }

    return {
        "verdict_title": verdict_titles.get(verdict, "Analysis Complete"),
        "verdict_summary": (
            f"The {req.discount_pct}% promotion on {req.product_name} is projected to drive "
            f"+{metrics.volume_lift_pct}% volume lift, generating ${metrics.incremental_gross_profit:,.0f} "
            f"in incremental gross profit over {req.duration_weeks} week(s). "
            f"After ${abs(metrics.cannibalization_loss):,.0f} in cannibalization, "
            f"net incremental profit is ${metrics.net_promo_profit:,.0f}."
        ),
        "ai_narrative": (
            f"Based on a price elasticity of -1.8 for the {req.industry} category, "
            f"a {req.discount_pct}% discount is projected to increase weekly units by "
            f"+{metrics.incremental_units_per_week} (+{metrics.volume_lift_pct}%). "
            f"At the promotional price of ${req.retail_price * (1 - req.discount_pct / 100):.2f}, "
            f"your contribution margin per unit drops from {metrics.baseline_margin_pct}% "
            f"to {metrics.promo_margin_pct}%. The incremental volume more than offsets this "
            f"compression, yielding ${metrics.incremental_gross_profit:,.0f} in incremental "
            f"gross profit. Cannibalization from adjacent SKUs is estimated at "
            f"${abs(metrics.cannibalization_loss):,.0f}, leaving a net promotional profit "
            f"of ${metrics.net_promo_profit:,.0f}."
        ),
        "ai_recommendation_detail": (
            "Run the promotion as proposed, but pre-order additional inventory to prevent stockout."
            if verdict == Verdict.go
            else "Consider reducing the discount depth or restructuring as a bundle to improve the risk-adjusted return."
        ),
        "suggested_modifications": [
            f"Pre-order {metrics.incremental_units_per_week * req.duration_weeks} additional units before launch",
            "Hold prices on same-flavor siblings to reduce cannibalization",
            "Run digital promotion from Thursday evening to capture weekend demand peak",
        ],
        "ai_insights": [
            AIInsight(
                type="info",
                title="Elasticity-driven lift",
                body=(
                    f"Price elasticity of -1.8 means every 10% discount drives ~18% volume uplift. "
                    f"Your {req.discount_pct}% discount sits within the high-efficiency zone "
                    f"before diminishing returns begin."
                ),
            ),
            AIInsight(
                type="warning" if abs(metrics.cannibalization_loss) > 500 else "info",
                title="Cannibalization to watch",
                body=(
                    f"Estimated ${abs(metrics.cannibalization_loss):,.0f} in cannibalization loss "
                    f"from adjacent SKUs. Holding sibling SKU prices steady during the promo period "
                    f"is the single best lever to minimize this."
                ),
            ),
            AIInsight(
                type="positive",
                title=f"Net return: ${metrics.net_promo_profit:,.0f}",
                body=(
                    f"After all costs, the promotion generates ${metrics.net_promo_profit:,.0f} "
                    f"more profit than running no promotion. ROI is {metrics.roi_pct:.1f}%."
                ),
            ),
        ],
    }
