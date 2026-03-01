# PriceSense AI — FastAPI Backend

AI-powered promotion intelligence for mid-market retailers.  
Calls **Groq (Llama 3 70B)** to generate narrative analysis and insights on top of an econometric ML scoring engine. Groq delivers LLM responses in ~200ms — fast enough for interactive UIs.

---

### How it works

1. **POST /api/v1/analysis/** receives a `PromotionRequest`
2. **`ml_scoring.py`** runs the econometric pipeline:
   - Price elasticity → volume lift %
   - Contribution margin math → incremental gross profit
   - Cross-price elasticity → cannibalization by SKU
   - 5-dimension risk scoring (margin, stockout, anchoring, cannibalization, competitive)
   - Scenario comparison at 3 discount depths
   - Day-of-week lift distribution
3. **`groq_ai.py`** calls **Llama 3 70B via Groq** with a structured prompt containing all quantitative outputs, and receives JSON back with:
   - `verdict_title` — punchy one-liner
   - `verdict_summary` — 2-3 sentence executive summary
   - `ai_narrative` — full 4-paragraph analysis
   - `ai_insights` — 5 specific, actionable insights
   - `suggested_modifications` — concrete action steps
4. Both are merged and returned as `AnalysisResponse`

> **Why Groq?** Groq's LPU hardware runs Llama 3 70B at ~300 tokens/second — the entire analysis narrative is generated in under 300ms, making it feasible to call inline (no background jobs needed at this scale).

---

## API Reference

### POST /api/v1/analysis/
Run a full promotion analysis (ML scoring + Groq Llama 3 narrative).

**Request body:**
```json
{
  "retailer_name": "Harvest Nuts Co.",
  "industry": "specialty-food",
  "product_name": "Salted Pistachios 16oz",
  "promo_type": "pct-off",
  "discount_pct": 25.0,
  "start_date": "2026-03-10",
  "duration_weeks": 2,
  "channel": "in-store-digital",
  "retail_price": 12.99,
  "cost_per_unit": 6.50,
  "baseline_weekly_units": 420,
  "current_inventory": 1200,
  "additional_context": "Competitor running 20% off almonds next week.",
  "catalog_skus": ["Salted Pistachios 8oz", "Roasted Almonds 16oz"]
}
```

**Industry options:** `specialty-food`, `grocery`, `beverage`, `snacks`, `health`, `custom`  
**Promo type options:** `pct-off`, `buy-one-get-one`, `dollar-off`, `bundle`, `tpr`  
**Channel options:** `in-store`, `digital`, `in-store-digital`, `circular`, `all-channels`

---

### POST /api/v1/analysis/quick
Fast ML-only scoring — no Groq API call. Returns in ~10ms. Good for live slider UIs.

---

### GET /api/v1/analysis/{id}
Retrieve a cached analysis by ID (in-memory; use Redis/PostgreSQL in production).

---

### GET /api/v1/catalog/{industry}
Returns mock product catalog for a given industry vertical.

---

### GET /api/v1/history/
Returns past analyses list (mocked; wire to PostgreSQL in production).

---

### GET /health
Returns server status + Groq API connectivity check.

---

## Running Tests

```bash
pytest tests/ -v
pytest tests/ -v --cov=app --cov-report=term-missing
```

---

## Environment Variables

| Variable | Required | Default | Description |
|---|---|---|---|
| `GROQ_API_KEY` | ✅ | — | Your Groq API key (free at console.groq.com) |
| `GROQ_MODEL` | No | `llama3-70b-8192` | Groq model to use |
| `GROQ_MAX_TOKENS` | No | `2048` | Max output tokens |
| `GROQ_TEMPERATURE` | No | `0.3` | Lower = more deterministic |
| `DEBUG` | No | `false` | Enable debug logging |
| `ALLOWED_ORIGINS` | No | `["*"]` | CORS origins |

### Available Groq Models

| Model | Speed | Quality | Context |
|---|---|---|---|
| `llama3-70b-8192` | Fast | Best ✅ | 8K |
| `llama3-8b-8192` | Fastest | Good | 8K |
| `mixtral-8x7b-32768` | Fast | Good | 32K |
| `gemma2-9b-it` | Fast | Good | 8K |

---

## Production Notes

| Concern | Current (prototype) | Production recommendation |
|---|---|---|
| Storage | In-memory dict | PostgreSQL + Redis |
| Auth | None | JWT with tenant isolation |
| ML models | Econometric formulas | XGBoost per retailer, trained on POS data |
| Catalog | Hardcoded mock | POS / ERP integration |
| Async | FastAPI async | Add Celery for very long analyses |
| Rate limiting | None | slowapi + Redis |
| Observability | Python logging | DataDog APM + structured logging |

---

## Quick Start

```bash
# 1. Clone / unzip and navigate to backend folder
cd pricesense-backend

# 2. Create virtual environment
python3 -m venv pricesense_ai_2  
source pricesense_ai_2/bin/activate       # Windows: pricesense_ai_2\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Configure environment
cp .env.example .env
# Edit .env and add your ANTHROPIC_API_KEY

# 5. Run the server
uvicorn app.main:app --reload --port 8000

# 6. Terminal 2 — start the Streamlit UI
streamlit run streamlit_app.py
```

Streamlit opens at: **http://localhost:8501**
```

Server starts at: http://localhost:8000  
Swagger UI:       http://localhost:8000/docs  
ReDoc:            http://localhost:8000/redoc  
Health check:     http://localhost:8000/health  

---
```
## Architecture

```bash
pricesense-backend/
├── app/
│   ├── main.py               # FastAPI app, CORS, routers
│   ├── core/
│   │   └── config.py         # Settings (env vars, Anthropic config)
│   ├── models/
│   │   └── schemas.py        # All Pydantic request/response models
│   ├── services/
│   │   ├── ml_scoring.py     # Econometric scoring engine (elasticity, margin, risk)
│   │   └── claude_ai.py      # Anthropic API integration (narrative + insights)
│   └── routers/
│       ├── analysis.py       # POST /analysis/ — core recommendation endpoint
│       ├── catalog.py        # GET /catalog/ — product catalog
│       ├── history.py        # GET /history/ — past analyses
│       └── health.py         # GET /health/  — liveness check
├── tests/
│   └── test_scoring.py       # Pytest suite for ML engine
├── requirements.txt
└── .env.example
```

## Running Tests

```bash
# Run the full test suite
pytest tests/ -v

# Run with coverage
pytest tests/ -v --cov=app --cov-report=term-missing
```

Tests cover: volume lift calculation, scoring pipeline, risk scoring, input validation, scenario generation.

---

## Production Notes

| Concern | Current (prototype) | Production recommendation |
|---|---|---|
| Storage | In-memory dict | PostgreSQL + Redis |
| Auth | None | JWT with tenant isolation |
| ML models | Econometric formulas | XGBoost per retailer, trained on POS data |
| Catalog | Hardcoded mock | POS / ERP integration |
| Async | FastAPI async | Add Celery for long-running analyses |
| Rate limiting | None | slowapi + Redis |
| Observability | Python logging | DataDog APM + structured logging |

---

## Environment Variables

| Variable | Required | Default | Description |
|---|---|---|---|
| `ANTHROPIC_API_KEY` | ✅ | — | Your Anthropic API key |
| `CLAUDE_MODEL` | No | `claude-sonnet-4-6` | Claude model to use |
| `CLAUDE_MAX_TOKENS` | No | `2048` | Max output tokens |
| `CLAUDE_TEMPERATURE` | No | `0.3` | Lower = more deterministic |
| `DEBUG` | No | `false` | Enable debug logging |
| `ALLOWED_ORIGINS` | No | `["*"]` | CORS origins |

---

## Streamlit UI

A full-featured interactive dashboard built with Streamlit. Connects to the FastAPI backend.

### UI Features

| Section | What you get |
|---|---|
| **Sidebar** | Full input form — industry, product, discount slider, pricing, channel, inventory, context |
| **Verdict Banner** | Go / Caution / Stop with confidence score from Groq Llama 3 |
| **Key Metrics** | Volume lift, incremental profit, cannibalization loss, net profit |
| **Full Analysis tab** | Profit waterfall chart + cannibalization table + risk bar chart with explanations |
| **Scenarios tab** | Compare 3 discount depths side-by-side with net profit vs. lift chart |
| **Timing tab** | Day-of-week lift bar chart + recommended launch timeline |
| **AI Insights tab** | 5 Groq-generated actionable insights + suggested modifications |
| **AI Narrative tab** | Full 4-paragraph analysis + detailed recommendation from Llama 3 |

### File structure

```
pricesense-backend/
├── streamlit_app.py      ← Streamlit UI (this file)
├── app/                  ← FastAPI backend
└── ...
```

