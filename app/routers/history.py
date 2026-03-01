"""History router — returns past analyses"""

from fastapi import APIRouter
from app.models.schemas import HistoryItem

router = APIRouter()

# Mock history (in production: pull from PostgreSQL)
MOCK_HISTORY = [
    HistoryItem(analysis_id="hist-001", product_name="Salted Pistachios 16oz",
                discount_pct=25.0, verdict="go", net_profit=1760.0,
                created_at="2026-03-01T09:12:00Z", retailer_name="Harvest Nuts Co."),
    HistoryItem(analysis_id="hist-002", product_name="Roasted Almonds 32oz",
                discount_pct=50.0, verdict="stop", net_profit=-320.0,
                created_at="2026-02-18T14:30:00Z", retailer_name="Harvest Nuts Co."),
    HistoryItem(analysis_id="hist-003", product_name="Mixed Nuts Variety Pack",
                discount_pct=30.0, verdict="caution", net_profit=480.0,
                created_at="2026-02-05T11:00:00Z", retailer_name="Harvest Nuts Co."),
    HistoryItem(analysis_id="hist-004", product_name="Cold Brew 12-pack",
                discount_pct=20.0, verdict="go", net_profit=2100.0,
                created_at="2026-01-28T10:00:00Z", retailer_name="BrewCraft Beverages"),
]


@router.get("/", response_model=list)
async def get_history(limit: int = 20, retailer: str = None):
    results = MOCK_HISTORY
    if retailer:
        results = [h for h in results if h.retailer_name.lower() == retailer.lower()]
    return results[:limit]


@router.get("/{analysis_id}", response_model=HistoryItem)
async def get_history_item(analysis_id: str):
    for item in MOCK_HISTORY:
        if item.analysis_id == analysis_id:
            return item
    from fastapi import HTTPException
    raise HTTPException(status_code=404, detail="History item not found")
