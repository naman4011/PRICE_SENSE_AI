"""
Analysis Router — Core promotion recommendation endpoints

POST /api/v1/analysis/          → Full AI-powered analysis (ML + Claude)
GET  /api/v1/analysis/{id}      → Retrieve a cached analysis by ID
POST /api/v1/analysis/quick     → Fast scoring (ML only, no Claude call)
"""

import logging
from datetime import datetime
from fastapi import APIRouter, HTTPException, BackgroundTasks
from fastapi.responses import JSONResponse

from app.models.schemas import PromotionRequest, AnalysisResponse
from app.services.ml_scoring import run_scoring
from app.services.groq_ai import generate_ai_analysis

logger = logging.getLogger(__name__)
router = APIRouter()

# In-memory cache (use Redis in production)
_analysis_cache: dict = {}


@router.post(
    "/",
    response_model=AnalysisResponse,
    summary="Run full AI promotion analysis",
    description=(
        "Accepts promotion input parameters, runs the ML scoring engine, "
        "then calls LLM to generate narrative insights and recommendation. "
        "Returns a complete AnalysisResponse with verdict, metrics, cannibalization, "
        "risks, scenarios, and AI-generated narrative."
    ),
)
async def run_analysis(req: PromotionRequest):
    logger.info(
        f"Analysis request: {req.retailer_name} | {req.product_name} | "
        f"{req.discount_pct}% off | {req.duration_weeks}w"
    )

    try:
        # Step 1: ML scoring (fast, deterministic)
        scoring = run_scoring(req)
        logger.info(f"ML scoring complete. Verdict: {scoring['verdict']} | "
                    f"Net profit: ${scoring['metrics'].net_promo_profit:,.2f}")

        # Step 2: Groq Llama 3 enrichment (narrative, insights, modifications)
        ai_fields = await generate_ai_analysis(req, scoring)
        logger.info("Groq Llama 3 enrichment complete.")

        # Merge
        scoring.update(ai_fields)

        # Build final response
        response = AnalysisResponse(
            analysis_id=scoring["analysis_id"],
            retailer_name=req.retailer_name,
            product_name=req.product_name,
            discount_pct=req.discount_pct,
            promo_type=req.promo_type,
            duration_weeks=req.duration_weeks,
            channel=req.channel,
            created_at=scoring["created_at"],
            verdict=scoring["verdict"],
            verdict_title=scoring["verdict_title"],
            verdict_summary=scoring["verdict_summary"],
            confidence=scoring["confidence"],
            confidence_score=scoring["confidence_score"],
            metrics=scoring["metrics"],
            cannibalization=scoring["cannibalization"],
            risks=scoring["risks"],
            profit_waterfall=scoring["profit_waterfall"],
            scenario_comparison=scoring["scenario_comparison"],
            daily_lift_projection=scoring["daily_lift_projection"],
            ai_narrative=scoring["ai_narrative"],
            ai_recommendation_detail=scoring["ai_recommendation_detail"],
            ai_insights=scoring["ai_insights"],
            suggested_modifications=scoring["suggested_modifications"],
        )

        # Cache result (use Redis + DB in production)
        _analysis_cache[response.analysis_id] = response

        logger.info(f"Analysis {response.analysis_id} complete and cached.")
        return response

    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    except Exception as e:
        logger.error(f"Analysis failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Analysis failed: {str(e)}")


@router.post(
    "/quick",
    response_model=dict,
    summary="Quick scoring — ML only, no LLM call",
    description=(
        "Runs only the ML scoring engine (no LLM API call). "
        "Returns quantitative metrics in ~50ms. Use for real-time sliders "
        "or discount depth comparison before committing to a full analysis."
    ),
)
async def quick_score(req: PromotionRequest):
    try:
        scoring = run_scoring(req)
        metrics = scoring["metrics"]
        return {
            "verdict": scoring["verdict"],
            "volume_lift_pct": metrics.volume_lift_pct,
            "incremental_units_per_week": metrics.incremental_units_per_week,
            "net_promo_profit": metrics.net_promo_profit,
            "promo_margin_pct": metrics.promo_margin_pct,
            "confidence_score": scoring["confidence_score"],
            "top_risk": max(scoring["risks"], key=lambda r: r.score).name,
            "scenario_comparison": [
                {
                    "discount_pct": s.discount_pct,
                    "net_profit": s.net_profit,
                    "volume_lift_pct": s.volume_lift_pct,
                }
                for s in scoring["scenario_comparison"]
            ],
        }
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))


@router.get(
    "/{analysis_id}",
    response_model=AnalysisResponse,
    summary="Retrieve a cached analysis by ID",
)
async def get_analysis(analysis_id: str):
    result = _analysis_cache.get(analysis_id)
    if not result:
        raise HTTPException(
            status_code=404,
            detail=f"Analysis {analysis_id} not found. Results are held in memory — "
                   "run the analysis again or integrate a persistent store."
        )
    return result


@router.delete(
    "/{analysis_id}",
    summary="Delete a cached analysis",
)
async def delete_analysis(analysis_id: str):
    if analysis_id not in _analysis_cache:
        raise HTTPException(status_code=404, detail="Analysis not found")
    del _analysis_cache[analysis_id]
    return {"deleted": True, "analysis_id": analysis_id}
