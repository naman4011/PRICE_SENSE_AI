"""
Catalog Router — Product catalog endpoints

GET  /api/v1/catalog/                     → List all products
GET  /api/v1/catalog/{industry}           → Products by industry vertical
POST /api/v1/catalog/                     → Add a custom product
"""

from fastapi import APIRouter, HTTPException
from app.models.schemas import CatalogProduct

router = APIRouter()

# Simulated catalog data (replace with DB in production)
CATALOG_DATA = {
    "specialty-food": [
        CatalogProduct(sku_id="NUT-001", product_name="Salted Pistachios 16oz", category="Pistachios",
                       retail_price=12.99, cost_per_unit=6.50, weekly_units=420,
                       gross_margin_pct=50.0, price_elasticity=-1.8, last_promo_date="2025-10-15", promo_count_12m=2),
        CatalogProduct(sku_id="NUT-002", product_name="Salted Pistachios 8oz", category="Pistachios",
                       retail_price=7.49, cost_per_unit=3.90, weekly_units=680,
                       gross_margin_pct=47.9, price_elasticity=-2.1, last_promo_date="2025-08-20", promo_count_12m=3),
        CatalogProduct(sku_id="NUT-003", product_name="Salted Pistachios 32oz", category="Pistachios",
                       retail_price=22.99, cost_per_unit=11.00, weekly_units=180,
                       gross_margin_pct=52.1, price_elasticity=-1.2, last_promo_date=None, promo_count_12m=0),
        CatalogProduct(sku_id="NUT-004", product_name="Roasted Almonds 16oz", category="Almonds",
                       retail_price=10.99, cost_per_unit=5.70, weekly_units=540,
                       gross_margin_pct=48.1, price_elasticity=-1.6, last_promo_date="2025-12-01", promo_count_12m=4),
        CatalogProduct(sku_id="NUT-005", product_name="Roasted Almonds 8oz", category="Almonds",
                       retail_price=6.49, cost_per_unit=3.40, weekly_units=820,
                       gross_margin_pct=47.6, price_elasticity=-1.9, last_promo_date="2025-11-10", promo_count_12m=3),
        CatalogProduct(sku_id="NUT-006", product_name="Mixed Nuts Variety Pack", category="Variety",
                       retail_price=16.99, cost_per_unit=9.90, weekly_units=290,
                       gross_margin_pct=41.7, price_elasticity=-1.9, last_promo_date="2026-01-05", promo_count_12m=5),
    ],
    "grocery": [
        CatalogProduct(sku_id="GRO-001", product_name="Organic Pasta 16oz", category="Pasta",
                       retail_price=3.99, cost_per_unit=1.60, weekly_units=1200,
                       gross_margin_pct=59.9, price_elasticity=-2.3, last_promo_date="2025-12-15", promo_count_12m=6),
        CatalogProduct(sku_id="GRO-002", product_name="Canned Tomatoes 28oz", category="Canned Goods",
                       retail_price=2.49, cost_per_unit=1.10, weekly_units=2100,
                       gross_margin_pct=55.8, price_elasticity=-1.7, last_promo_date="2025-11-01", promo_count_12m=8),
        CatalogProduct(sku_id="GRO-003", product_name="Olive Oil 500ml", category="Oils",
                       retail_price=12.99, cost_per_unit=7.20, weekly_units=380,
                       gross_margin_pct=44.6, price_elasticity=-1.4, last_promo_date="2025-09-20", promo_count_12m=2),
    ],
    "beverage": [
        CatalogProduct(sku_id="BEV-001", product_name="Cold Brew 12-pack", category="Coffee",
                       retail_price=24.99, cost_per_unit=14.50, weekly_units=220,
                       gross_margin_pct=42.0, price_elasticity=-1.5, last_promo_date="2026-01-28", promo_count_12m=3),
        CatalogProduct(sku_id="BEV-002", product_name="Sparkling Water 24-pack", category="Water",
                       retail_price=14.99, cost_per_unit=6.80, weekly_units=580,
                       gross_margin_pct=54.6, price_elasticity=-2.0, last_promo_date="2025-12-10", promo_count_12m=5),
    ],
}


@router.get("/", response_model=list)
async def list_all_products():
    all_products = []
    for products in CATALOG_DATA.values():
        all_products.extend(products)
    return all_products


@router.get("/{industry}", response_model=list)
async def get_catalog_by_industry(industry: str):
    products = CATALOG_DATA.get(industry)
    if not products:
        raise HTTPException(
            status_code=404,
            detail=f"No catalog found for industry '{industry}'. "
                   f"Available: {list(CATALOG_DATA.keys())}"
        )
    return products


@router.post("/", response_model=CatalogProduct, status_code=201)
async def add_product(product: CatalogProduct):
    industry = "custom"
    if industry not in CATALOG_DATA:
        CATALOG_DATA[industry] = []
    CATALOG_DATA[industry].append(product)
    return product
