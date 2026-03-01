"""
PriceSense AI — Streamlit UI
Calls the FastAPI backend and renders a rich, interactive analysis dashboard.

Run:
    streamlit run streamlit_app.py
"""

import streamlit as st
import requests
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from datetime import date, timedelta
import time

# ─── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="PriceSense AI",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Constants ────────────────────────────────────────────────────────────────
API_BASE = "http://localhost:8000/api/v1"

INDUSTRY_CATALOGS = {
    "specialty-food": [
        "Salted Pistachios 16oz", "Salted Pistachios 8oz", "Salted Pistachios 32oz",
        "Roasted Almonds 16oz", "Roasted Almonds 8oz", "Roasted Almonds 32oz",
        "Mixed Nuts Variety Pack",
    ],
    "grocery": [
        "Organic Pasta 16oz", "Canned Tomatoes 28oz", "Olive Oil 500ml",
        "Greek Yogurt 32oz", "Artisan Bread Loaf", "Brown Rice 2lb",
    ],
    "beverage": [
        "Cold Brew 12-pack", "Sparkling Water 24-pack", "Green Tea 16-pack",
        "Energy Drink 6-pack", "Kombucha 6-pack", "Lemonade 12-pack",
    ],
    "snacks": [
        "Dark Chocolate Bar 3.5oz", "Granola Bar 10-pack", "Cheese Crackers 8oz",
        "Popcorn 6-pack", "Trail Mix 16oz", "Rice Cakes 12-pack",
    ],
    "health": [
        "Protein Powder 2lb", "Collagen Peptides 16oz", "Probiotic Capsules 60ct",
        "Vitamin D 90ct", "Omega-3 90ct", "Magnesium 120ct",
    ],
    "custom": ["Product SKU 1", "Product SKU 2", "Product SKU 3"],
}

VERDICT_CONFIG = {
    "go":      {"emoji": "✅", "color": "#00e5a0", "bg": "#0a1f16", "label": "GO"},
    "caution": {"emoji": "⚠️", "color": "#f59e0b", "bg": "#1f1600", "label": "CAUTION"},
    "stop":    {"emoji": "❌", "color": "#ef4444", "bg": "#1f0a0a", "label": "STOP"},
}

RISK_COLORS = {
    "low":      "#22c55e",
    "medium":   "#f59e0b",
    "high":     "#ef4444",
    "critical": "#dc2626",
}

INSIGHT_ICONS = {
    "positive": "✅",
    "warning":  "⚠️",
    "info":     "ℹ️",
    "alert":    "🔔",
}

# ─── Custom CSS ───────────────────────────────────────────────────────────────
st.markdown("""
<style>
  /* Dark theme base */
  .stApp { background-color: #0a0c0f; }
  section[data-testid="stSidebar"] { background-color: #111418; border-right: 1px solid #232830; }

  /* Hide default Streamlit chrome */
  #MainMenu, footer, header { visibility: hidden; }

  /* Top nav bar */
  .ps-navbar {
    display: flex; align-items: center; justify-content: space-between;
    padding: 14px 0 20px 0; border-bottom: 1px solid #232830; margin-bottom: 28px;
  }
  .ps-logo {
    font-family: 'Arial Black', sans-serif; font-weight: 900;
    font-size: 1.4rem; color: #e8ecf0; letter-spacing: -0.03em;
  }
  .ps-logo span { color: #00e5a0; }
  .ps-badge {
    background: rgba(0,229,160,0.08); border: 1px solid rgba(0,229,160,0.2);
    color: #00e5a0; padding: 3px 12px; border-radius: 100px;
    font-size: 0.65rem; letter-spacing: 0.1em; font-weight: 600;
  }

  /* Metric cards */
  .metric-card {
    background: #111418; border: 1px solid #232830; border-radius: 12px;
    padding: 18px 20px; position: relative; overflow: hidden;
  }
  .metric-label {
    font-size: 0.65rem; text-transform: uppercase; letter-spacing: 0.1em;
    color: #525d6b; margin-bottom: 8px; font-weight: 600;
  }
  .metric-value { font-size: 1.8rem; font-weight: 800; letter-spacing: -0.04em; margin-bottom: 4px; }
  .metric-sub { font-size: 0.75rem; color: #525d6b; }
  .metric-bar { position: absolute; bottom: 0; left: 0; right: 0; height: 3px; }

  /* Verdict banner */
  .verdict-go      { background: linear-gradient(135deg,rgba(0,229,160,.12),rgba(0,229,160,.04)); border: 1px solid rgba(0,229,160,.3); border-radius: 14px; padding: 24px 28px; margin-bottom: 24px; }
  .verdict-caution { background: linear-gradient(135deg,rgba(245,158,11,.12),rgba(245,158,11,.04)); border: 1px solid rgba(245,158,11,.3); border-radius: 14px; padding: 24px 28px; margin-bottom: 24px; }
  .verdict-stop    { background: linear-gradient(135deg,rgba(239,68,68,.12),rgba(239,68,68,.04)); border: 1px solid rgba(239,68,68,.3); border-radius: 14px; padding: 24px 28px; margin-bottom: 24px; }

  .verdict-tag-go      { color: #00e5a0; font-size: 0.65rem; text-transform: uppercase; letter-spacing: 0.12em; font-weight: 700; }
  .verdict-tag-caution { color: #f59e0b; font-size: 0.65rem; text-transform: uppercase; letter-spacing: 0.12em; font-weight: 700; }
  .verdict-tag-stop    { color: #ef4444; font-size: 0.65rem; text-transform: uppercase; letter-spacing: 0.12em; font-weight: 700; }

  .verdict-title { font-size: 1.5rem; font-weight: 800; color: #e8ecf0; letter-spacing: -0.03em; margin: 6px 0 10px 0; }
  .verdict-sub   { font-size: 0.88rem; color: #8b95a3; line-height: 1.6; }

  /* Section cards */
  .section-card {
    background: #111418; border: 1px solid #232830; border-radius: 12px;
    padding: 20px 22px; margin-bottom: 18px;
  }
  .section-title {
    font-size: 0.9rem; font-weight: 700; color: #e8ecf0;
    margin-bottom: 16px; display: flex; align-items: center; gap: 8px;
  }

  /* Insight cards */
  .insight-card {
    display: flex; gap: 14px; align-items: flex-start;
    padding: 14px 16px; background: #181c22; border: 1px solid #232830;
    border-radius: 10px; margin-bottom: 10px;
  }
  .insight-icon {
    font-size: 1.1rem; width: 32px; height: 32px; border-radius: 8px;
    display: flex; align-items: center; justify-content: center; flex-shrink: 0;
  }
  .insight-title { font-size: 0.84rem; font-weight: 600; color: #e8ecf0; margin-bottom: 4px; }
  .insight-body  { font-size: 0.8rem; color: #8b95a3; line-height: 1.55; }

  /* Modification chips */
  .mod-chip {
    display: inline-block; background: rgba(0,229,160,0.08);
    border: 1px solid rgba(0,229,160,0.2); color: #00e5a0;
    padding: 6px 14px; border-radius: 100px; font-size: 0.78rem;
    margin: 4px 4px 4px 0; font-weight: 500;
  }

  /* Confidence badge */
  .conf-high   { background: rgba(34,197,94,.1);  border: 1px solid rgba(34,197,94,.2);  color: #22c55e; padding: 4px 14px; border-radius: 100px; font-size: 0.72rem; font-weight: 700; letter-spacing: 0.08em; }
  .conf-medium { background: rgba(245,158,11,.1); border: 1px solid rgba(245,158,11,.2); color: #f59e0b; padding: 4px 14px; border-radius: 100px; font-size: 0.72rem; font-weight: 700; letter-spacing: 0.08em; }
  .conf-low    { background: rgba(239,68,68,.1);  border: 1px solid rgba(239,68,68,.2);  color: #ef4444; padding: 4px 14px; border-radius: 100px; font-size: 0.72rem; font-weight: 700; letter-spacing: 0.08em; }

  /* Sidebar labels */
  .sidebar-section-label {
    font-size: 0.62rem; text-transform: uppercase; letter-spacing: 0.12em;
    color: #525d6b; font-weight: 700; margin: 20px 0 8px 0;
  }

  /* Narrative text */
  .narrative-text {
    font-size: 0.88rem; color: #8b95a3; line-height: 1.75;
    background: #111418; border: 1px solid #232830; border-radius: 10px;
    padding: 18px 20px;
  }
  .narrative-text p { margin-bottom: 14px; }
  .narrative-text p:last-child { margin-bottom: 0; }

  /* Error box */
  .error-box {
    background: rgba(239,68,68,.08); border: 1px solid rgba(239,68,68,.3);
    border-radius: 10px; padding: 16px 20px; color: #ef4444; font-size: 0.85rem;
  }

  /* Override Streamlit slider */
  .stSlider > div > div > div > div { background: #00e5a0 !important; }

  /* Tabs */
  .stTabs [data-baseweb="tab-list"] { background: #111418; border-radius: 10px; padding: 4px; gap: 4px; border: 1px solid #232830; }
  .stTabs [data-baseweb="tab"] { border-radius: 8px; color: #525d6b; font-weight: 500; }
  .stTabs [aria-selected="true"] { background: rgba(0,229,160,0.1) !important; color: #00e5a0 !important; }
</style>
""", unsafe_allow_html=True)


# ─── Helpers ──────────────────────────────────────────────────────────────────

def call_api(payload: dict) -> dict | None:
    """POST to /api/v1/analysis/ and return JSON or None on error."""
    try:
        resp = requests.post(f"{API_BASE}/analysis/", json=payload, timeout=60)
        resp.raise_for_status()
        return resp.json()
    except requests.exceptions.ConnectionError:
        st.error("❌ Cannot connect to API server. Make sure FastAPI is running on http://localhost:8000")
        return None
    except requests.exceptions.HTTPError as e:
        detail = e.response.json().get("detail", str(e)) if e.response else str(e)
        st.error(f"❌ API Error {e.response.status_code}: {detail}")
        return None
    except Exception as e:
        st.error(f"❌ Unexpected error: {e}")
        return None


def fmt_currency(val: float) -> str:
    sign = "+" if val > 0 else ""
    return f"{sign}${val:,.0f}"


def fmt_pct(val: float) -> str:
    sign = "+" if val > 0 else ""
    return f"{sign}{val:.1f}%"


def risk_color(level: str) -> str:
    return RISK_COLORS.get(level, "#8b95a3")


def render_metric_card(label: str, value: str, sub: str, color: str, bar_color: str):
    st.markdown(f"""
    <div class="metric-card">
      <div class="metric-bar" style="background:linear-gradient(90deg,{bar_color},transparent);"></div>
      <div class="metric-label">{label}</div>
      <div class="metric-value" style="color:{color};">{value}</div>
      <div class="metric-sub">{sub}</div>
    </div>
    """, unsafe_allow_html=True)


def render_verdict_banner(result: dict):
    v = result["verdict"]
    cfg = VERDICT_CONFIG.get(v, VERDICT_CONFIG["caution"])
    conf = result["confidence"]
    conf_cls = f"conf-{conf}"

    st.markdown(f"""
    <div class="verdict-{v}">
      <div style="display:flex;align-items:center;justify-content:space-between;margin-bottom:6px;">
        <span class="verdict-tag-{v}">⚡ AI RECOMMENDATION</span>
        <span class="{conf_cls}">{conf.upper()} CONFIDENCE · {result['confidence_score']}/100</span>
      </div>
      <div class="verdict-title">{result['verdict_title']}</div>
      <div class="verdict-sub">{result['verdict_summary']}</div>
    </div>
    """, unsafe_allow_html=True)


# ─── Sidebar — Input Form ─────────────────────────────────────────────────────

with st.sidebar:
    st.markdown("""
    <div style="padding:16px 0 20px 0;border-bottom:1px solid #232830;margin-bottom:4px;">
      <div class="ps-logo">Price<span>Sense</span> AI</div>
      <div style="font-size:0.72rem;color:#525d6b;margin-top:4px;">Promotion Intelligence Platform</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="sidebar-section-label">Organization</div>', unsafe_allow_html=True)
    retailer_name = st.text_input("Retailer / Brand Name", value="Harvest Nuts Co.", label_visibility="collapsed",
                                   placeholder="e.g. Harvest Nuts Co.")

    industry = st.selectbox("Industry", options=[
        "specialty-food", "grocery", "beverage", "snacks", "health", "custom"
    ], format_func=lambda x: {
        "specialty-food": "🥜 Specialty Food & Nuts",
        "grocery": "🛒 Grocery / CPG",
        "beverage": "🥤 Beverage",
        "snacks": "🍫 Snacks & Confectionery",
        "health": "💊 Health & Wellness",
        "custom": "⚙️ Custom",
    }.get(x, x))

    st.markdown('<div class="sidebar-section-label">Product</div>', unsafe_allow_html=True)
    catalog = INDUSTRY_CATALOGS.get(industry, INDUSTRY_CATALOGS["custom"])
    product_name = st.selectbox("Product to Promote", options=catalog)
    sku_id = st.text_input("SKU ID (optional)", placeholder="e.g. SKU-001")

    st.markdown('<div class="sidebar-section-label">Promotion Setup</div>', unsafe_allow_html=True)
    promo_type = st.selectbox("Promotion Type", options=[
        "pct-off", "buy-one-get-one", "dollar-off", "bundle", "tpr"
    ], format_func=lambda x: {
        "pct-off": "Percentage Off",
        "buy-one-get-one": "Buy One Get One",
        "dollar-off": "Dollar Off",
        "bundle": "Bundle Deal",
        "tpr": "Temporary Price Reduction",
    }.get(x, x))

    discount_pct = st.slider("Discount Depth", min_value=5, max_value=55, value=25, step=5,
                              format="%d%%")

    col1, col2 = st.columns(2)
    with col1:
        start_date = st.date_input("Start Date", value=date.today() + timedelta(days=7))
    with col2:
        duration_weeks = st.selectbox("Duration", options=[1, 2, 3, 4, 6, 8],
                                       format_func=lambda x: f"{x} week{'s' if x > 1 else ''}")

    channel = st.selectbox("Channel", options=[
        "in-store-digital", "in-store", "digital", "circular", "all-channels"
    ], format_func=lambda x: {
        "in-store": "In-store Only",
        "digital": "Digital / eComm Only",
        "in-store-digital": "In-store + Digital",
        "circular": "Circular + In-store",
        "all-channels": "All Channels",
    }.get(x, x))

    st.markdown('<div class="sidebar-section-label">Financials</div>', unsafe_allow_html=True)
    col3, col4 = st.columns(2)
    with col3:
        retail_price = st.number_input("Retail Price ($)", min_value=0.01, value=12.99, step=0.50, format="%.2f")
    with col4:
        cost_per_unit = st.number_input("Cost / Unit ($)", min_value=0.01, value=6.50, step=0.25, format="%.2f")

    baseline_units = st.number_input("Baseline Weekly Units", min_value=1, value=420, step=10)
    current_inventory = st.number_input("Current Inventory (optional, 0 = skip)", min_value=0, value=1200, step=50)

    st.markdown('<div class="sidebar-section-label">Additional SKUs (for cannibalization)</div>', unsafe_allow_html=True)
    sibling_skus_raw = st.text_area(
        "Catalog SKUs (one per line)",
        value="\n".join([s for s in catalog if s != product_name][:5]),
        height=100,
        label_visibility="collapsed",
    )

    st.markdown('<div class="sidebar-section-label">Context</div>', unsafe_allow_html=True)
    additional_context = st.text_area(
        "Additional Context",
        placeholder="e.g. Competitor running 20% off almonds next week. Low stock on 8oz. Holiday weekend...",
        height=90,
        label_visibility="collapsed",
    )

    st.markdown("<br>", unsafe_allow_html=True)

    # Validate inputs before enabling button
    margin = retail_price - cost_per_unit
    promo_price = retail_price * (1 - discount_pct / 100)
    input_error = None
    if cost_per_unit >= retail_price:
        input_error = "Cost must be less than retail price."
    elif promo_price < cost_per_unit:
        input_error = f"Discount of {discount_pct}% puts promo price (${promo_price:.2f}) below cost (${cost_per_unit:.2f})."

    if input_error:
        st.markdown(f'<div class="error-box">⚠️ {input_error}</div>', unsafe_allow_html=True)
        st.markdown("<br>", unsafe_allow_html=True)

    run_btn = st.button(
        "⚡ Run AI Analysis",
        type="primary",
        use_container_width=True,
        disabled=bool(input_error),
    )

    if st.button("🔄 Load Example", use_container_width=True):
        st.session_state["load_example"] = True
        st.rerun()


# ─── Main Content ─────────────────────────────────────────────────────────────

# Navbar
st.markdown("""
<div class="ps-navbar">
  <div class="ps-logo">Price<span>Sense</span> AI</div>
  <span class="ps-badge">BETA v0.3 · Groq Llama 3</span>
</div>
""", unsafe_allow_html=True)

# Handle load example
if st.session_state.get("load_example"):
    st.session_state.pop("load_example")
    st.info("✅ Example loaded! Click **Run AI Analysis** in the sidebar.")

# ── Run analysis ──
if run_btn:
    catalog_skus = [s.strip() for s in sibling_skus_raw.splitlines() if s.strip() and s.strip() != product_name]

    payload = {
        "retailer_name":       retailer_name,
        "industry":            industry,
        "product_name":        product_name,
        "promo_type":          promo_type,
        "discount_pct":        float(discount_pct),
        "start_date":          start_date.isoformat(),
        "duration_weeks":      int(duration_weeks),
        "channel":             channel,
        "retail_price":        float(retail_price),
        "cost_per_unit":       float(cost_per_unit),
        "baseline_weekly_units": int(baseline_units),
        "additional_context":  additional_context or None,
        "current_inventory":   int(current_inventory) if current_inventory > 0 else None,
        "catalog_skus":        catalog_skus if catalog_skus else None,
    }
    if sku_id:
        payload["sku_id"] = sku_id

    with st.spinner("🤖 Groq Llama 3 is analyzing your promotion..."):
        progress = st.progress(0, text="Running ML scoring engine...")
        time.sleep(0.4)
        progress.progress(30, text="Computing elasticity and margin math...")
        time.sleep(0.3)
        progress.progress(55, text="Modeling cannibalization across catalog...")
        time.sleep(0.3)
        progress.progress(75, text="Calling Groq Llama 3 for AI narrative...")
        result = call_api(payload)
        progress.progress(100, text="Done!")
        time.sleep(0.2)
        progress.empty()

    if result:
        st.session_state["result"] = result
        st.session_state["payload"] = payload

# ── Display results ───────────────────────────────────────────────────────────
if "result" in st.session_state:
    result = st.session_state["result"]
    payload = st.session_state.get("payload", {})
    metrics = result["metrics"]

    # Header row
    col_h1, col_h2 = st.columns([3, 1])
    with col_h1:
        st.markdown(f"""
        <div style="margin-bottom:6px;">
          <span style="font-size:1.3rem;font-weight:800;color:#e8ecf0;letter-spacing:-0.03em;">
            {result['product_name']} — {result['discount_pct']:.0f}% Off
          </span>
        </div>
        <div style="font-size:0.8rem;color:#525d6b;">
          {result['duration_weeks']}w · {result['channel']} · {result['retailer_name']} · ID: {result['analysis_id'][:8]}
        </div>
        """, unsafe_allow_html=True)
    with col_h2:
        st.download_button(
            label="↓ Download JSON",
            data=str(result),
            file_name=f"pricesense_{result['analysis_id'][:8]}.json",
            mime="application/json",
            use_container_width=True,
        )

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Verdict Banner ──
    render_verdict_banner(result)

    # ── Key Metrics ──
    m1, m2, m3, m4 = st.columns(4)
    with m1:
        render_metric_card(
            "Volume Lift",
            fmt_pct(metrics["volume_lift_pct"]),
            f"+{metrics['incremental_units_per_week']:,} units/wk",
            "#22c55e", "#22c55e",
        )
    with m2:
        render_metric_card(
            "Incremental Gross Profit",
            fmt_currency(metrics["incremental_gross_profit"]),
            f"over {result['duration_weeks']} weeks",
            "#00e5a0", "#00e5a0",
        )
    with m3:
        cann_val = metrics["cannibalization_loss"]
        render_metric_card(
            "Cannibalization Loss",
            fmt_currency(cann_val),
            "from adjacent SKUs",
            "#ef4444", "#ef4444",
        )
    with m4:
        net = metrics["net_promo_profit"]
        render_metric_card(
            "Net Promo Profit",
            fmt_currency(net),
            "vs. no promotion",
            "#22c55e" if net > 0 else "#ef4444",
            "#22c55e" if net > 0 else "#ef4444",
        )

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Tabs ──
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "📊  Full Analysis",
        "🔄  Scenarios",
        "📅  Timing",
        "💡  AI Insights",
        "📝  AI Narrative",
    ])

    # ════════════════════════════════════════════════════════════════════
    # TAB 1 — Full Analysis
    # ════════════════════════════════════════════════════════════════════
    with tab1:
        col_left, col_right = st.columns([1.3, 1])

        with col_left:
            # Profit Waterfall
            st.markdown('<div class="section-card">', unsafe_allow_html=True)
            st.markdown("**💰 Profit Waterfall**")
            waterfall = result["profit_waterfall"]
            wf_labels = [w["label"] for w in waterfall]
            wf_values = [w["value"] for w in waterfall]
            wf_types  = [w["type"]  for w in waterfall]

            colors = []
            for t in wf_types:
                if t == "baseline": colors.append("#3b82f6")
                elif t == "positive": colors.append("#22c55e")
                elif t == "negative": colors.append("#ef4444")
                else: colors.append("#00e5a0")

            fig_wf = go.Figure(go.Bar(
                x=[f"${abs(v):,.0f}" for v in wf_values],
                y=wf_labels,
                orientation="h",
                marker_color=colors,
                text=[f"${v:+,.0f}" for v in wf_values],
                textposition="outside",
                textfont=dict(color="#8b95a3", size=11),
            ))
            fig_wf.update_layout(
                paper_bgcolor="#111418", plot_bgcolor="#111418",
                margin=dict(l=0, r=60, t=10, b=10),
                height=260,
                xaxis=dict(showticklabels=False, showgrid=False, zeroline=False, color="#525d6b"),
                yaxis=dict(color="#8b95a3", tickfont=dict(size=11)),
                font=dict(color="#8b95a3"),
                showlegend=False,
            )
            st.plotly_chart(fig_wf, use_container_width=True)
            st.markdown('</div>', unsafe_allow_html=True)

            # Cannibalization Table
            st.markdown('<div class="section-card">', unsafe_allow_html=True)
            st.markdown("**🔍 Cannibalization Impact by SKU**")
            cann_data = result["cannibalization"]
            if cann_data:
                df_cann = pd.DataFrame([{
                    "Product": c["product_name"],
                    "Units Lost/Wk": f"-{c['estimated_weekly_units_lost']:.1f}",
                    "Margin Impact": f"${c['estimated_margin_impact']:,.0f}",
                    "Risk": c["risk_level"].upper(),
                    "Cross-Price Elasticity": f"{c['cross_price_elasticity']:.2f}",
                } for c in cann_data])

                def color_risk(val):
                    colors_map = {"LOW": "color:#22c55e", "MEDIUM": "color:#f59e0b",
                                  "HIGH": "color:#ef4444", "CRITICAL": "color:#dc2626"}
                    return colors_map.get(val, "")

                st.dataframe(
                    df_cann,
                    use_container_width=True,
                    hide_index=True,
                    column_config={
                        "Risk": st.column_config.TextColumn("Risk"),
                        "Margin Impact": st.column_config.TextColumn("Margin Impact"),
                    }
                )
            else:
                st.info("No cannibalization data available.")
            st.markdown('</div>', unsafe_allow_html=True)

        with col_right:
            # Risk Radar
            st.markdown('<div class="section-card">', unsafe_allow_html=True)
            st.markdown("**⚠️ Risk Assessment**")
            risks = result["risks"]
            risk_names  = [r["name"] for r in risks]
            risk_scores = [r["score"] for r in risks]
            risk_levels = [r["level"] for r in risks]

            fig_risk = go.Figure()
            fig_risk.add_trace(go.Bar(
                x=risk_scores,
                y=risk_names,
                orientation="h",
                marker_color=[risk_color(lvl) for lvl in risk_levels],
                text=[f"{s}/100" for s in risk_scores],
                textposition="outside",
                textfont=dict(color="#8b95a3", size=11),
            ))
            fig_risk.update_layout(
                paper_bgcolor="#111418", plot_bgcolor="#111418",
                margin=dict(l=0, r=50, t=10, b=10),
                height=220,
                xaxis=dict(range=[0, 110], showticklabels=False, showgrid=False, zeroline=False),
                yaxis=dict(color="#8b95a3", tickfont=dict(size=11)),
                font=dict(color="#8b95a3"),
                showlegend=False,
            )
            st.plotly_chart(fig_risk, use_container_width=True)

            # Risk detail cards
            for risk in risks:
                lvl_color = risk_color(risk["level"])
                st.markdown(f"""
                <div style="padding:10px 14px;background:#181c22;border:1px solid #232830;
                            border-left:3px solid {lvl_color};border-radius:8px;margin-bottom:8px;">
                  <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:4px;">
                    <span style="font-size:0.82rem;font-weight:600;color:#e8ecf0;">{risk['name']}</span>
                    <span style="font-size:0.72rem;color:{lvl_color};font-weight:700;">{risk['level'].upper()}</span>
                  </div>
                  <div style="font-size:0.76rem;color:#525d6b;line-height:1.5;">{risk['explanation']}</div>
                </div>
                """, unsafe_allow_html=True)
            st.markdown('</div>', unsafe_allow_html=True)

    # ════════════════════════════════════════════════════════════════════
    # TAB 2 — Scenarios
    # ════════════════════════════════════════════════════════════════════
    with tab2:
        scenarios = result["scenario_comparison"]

        # Scenario cards
        s_cols = st.columns(len(scenarios))
        for i, (s, col) in enumerate(zip(scenarios, s_cols)):
            with col:
                is_rec = s["is_recommended"]
                border = "rgba(0,229,160,.4)" if is_rec else "#232830"
                bg     = "rgba(0,229,160,.04)" if is_rec else "#111418"
                profit_color = "#22c55e" if s["net_profit"] > 0 else "#ef4444"
                rec_badge = '<div style="font-size:0.6rem;color:#00e5a0;font-weight:700;letter-spacing:0.1em;margin-bottom:6px;">★ RECOMMENDED</div>' if is_rec else ""
                st.markdown(f"""
                <div style="background:{bg};border:1px solid {border};border-radius:12px;
                            padding:20px;text-align:center;height:100%;">
                  {rec_badge}
                  <div style="font-size:2.2rem;font-weight:900;color:#00e5a0;letter-spacing:-0.04em;">{s['discount_pct']:.0f}%</div>
                  <div style="font-size:0.75rem;color:#525d6b;margin-bottom:16px;">off</div>
                  <div style="font-size:0.78rem;color:#525d6b;margin-bottom:4px;">Volume Lift</div>
                  <div style="font-size:1.1rem;font-weight:700;color:#e8ecf0;margin-bottom:12px;">+{s['volume_lift_pct']:.1f}%</div>
                  <div style="font-size:0.78rem;color:#525d6b;margin-bottom:4px;">Net Profit</div>
                  <div style="font-size:1.1rem;font-weight:700;color:{profit_color};margin-bottom:12px;">{fmt_currency(s['net_profit'])}</div>
                  <div style="display:flex;justify-content:space-between;font-size:0.72rem;color:#525d6b;margin-bottom:4px;">
                    <span>Cannibalization</span><span style="color:#8b95a3;">{s['cannibalization_level']}</span>
                  </div>
                  <div style="display:flex;justify-content:space-between;font-size:0.72rem;color:#525d6b;">
                    <span>Stockout Risk</span><span style="color:#8b95a3;">{s['stockout_risk']}</span>
                  </div>
                </div>
                """, unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        # Scenario comparison chart
        df_sc = pd.DataFrame(scenarios)
        fig_sc = go.Figure()
        fig_sc.add_trace(go.Bar(
            name="Net Profit ($)",
            x=[f"{s['discount_pct']:.0f}% off" for s in scenarios],
            y=[s["net_profit"] for s in scenarios],
            marker_color=["#00e5a0" if s["is_recommended"] else "#3b82f6" for s in scenarios],
            text=[fmt_currency(s["net_profit"]) for s in scenarios],
            textposition="outside",
            textfont=dict(color="#8b95a3"),
        ))
        fig_sc.add_trace(go.Scatter(
            name="Volume Lift (%)",
            x=[f"{s['discount_pct']:.0f}% off" for s in scenarios],
            y=[s["volume_lift_pct"] for s in scenarios],
            mode="lines+markers",
            yaxis="y2",
            line=dict(color="#f59e0b", width=2),
            marker=dict(size=8, color="#f59e0b"),
        ))
        fig_sc.update_layout(
            paper_bgcolor="#111418", plot_bgcolor="#111418",
            margin=dict(l=0, r=60, t=30, b=10),
            height=300,
            legend=dict(bgcolor="#111418", bordercolor="#232830", font=dict(color="#8b95a3")),
            xaxis=dict(color="#8b95a3", gridcolor="#232830"),
            yaxis=dict(color="#8b95a3", gridcolor="#232830", title="Net Profit ($)"),
            yaxis2=dict(color="#f59e0b", overlaying="y", side="right", title="Volume Lift (%)"),
            font=dict(color="#8b95a3"),
            barmode="group",
        )
        st.plotly_chart(fig_sc, use_container_width=True)

    # ════════════════════════════════════════════════════════════════════
    # TAB 3 — Timing
    # ════════════════════════════════════════════════════════════════════
    with tab3:
        daily = result["daily_lift_projection"]
        days  = [d["day"] for d in daily]
        lifts = [d["lift_pct"] for d in daily]
        is_wk = [d["is_weekend"] for d in daily]

        fig_daily = go.Figure(go.Bar(
            x=days,
            y=lifts,
            marker_color=["#00e5a0" if w else "#3b82f6" for w in is_wk],
            text=[f"+{l:.0f}%" for l in lifts],
            textposition="outside",
            textfont=dict(color="#8b95a3", size=12),
        ))
        fig_daily.update_layout(
            paper_bgcolor="#111418", plot_bgcolor="#111418",
            margin=dict(l=0, r=0, t=20, b=10),
            height=320,
            xaxis=dict(color="#8b95a3", gridcolor="#232830"),
            yaxis=dict(color="#8b95a3", gridcolor="#232830", title="Volume Lift %"),
            font=dict(color="#8b95a3"),
            showlegend=False,
            title=dict(text="Projected Daily Lift During Promotion", font=dict(color="#8b95a3", size=13)),
        )
        st.plotly_chart(fig_daily, use_container_width=True)

        st.markdown("""
        <div style="display:flex;gap:16px;margin-top:4px;">
          <div style="display:flex;align-items:center;gap:6px;">
            <div style="width:12px;height:12px;background:#00e5a0;border-radius:2px;"></div>
            <span style="font-size:0.78rem;color:#525d6b;">Weekend (Fri–Sun)</span>
          </div>
          <div style="display:flex;align-items:center;gap:6px;">
            <div style="width:12px;height:12px;background:#3b82f6;border-radius:2px;"></div>
            <span style="font-size:0.78rem;color:#525d6b;">Weekday</span>
          </div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown("**📋 Recommended Launch Timeline**")
        timeline = [
            ("7 days before", "Pre-order additional units · Set up digital creative assets"),
            ("3 days before", "Push digital teaser · Configure price in POS system · Brief store staff"),
            ("Launch day",    "🟢 Go live — shelf tag + digital promotion active"),
            ("Day 5",         "Mid-promo inventory check — compare actual vs. projected sell-through"),
            (f"Day {result['duration_weeks'] * 7}", "Promotion ends · Pull post-promo report"),
        ]
        for when, what in timeline:
            color = "#00e5a0" if "live" in what.lower() else "#8b95a3"
            st.markdown(f"""
            <div style="display:flex;gap:20px;align-items:flex-start;padding:10px 0;border-bottom:1px solid #232830;">
              <div style="min-width:110px;font-size:0.75rem;color:#525d6b;font-weight:600;padding-top:2px;">{when}</div>
              <div style="font-size:0.84rem;color:{color};">{what}</div>
            </div>
            """, unsafe_allow_html=True)

    # ════════════════════════════════════════════════════════════════════
    # TAB 4 — AI Insights
    # ════════════════════════════════════════════════════════════════════
    with tab4:
        insights = result.get("ai_insights", [])
        if insights:
            for insight in insights:
                icon = INSIGHT_ICONS.get(insight["type"], "ℹ️")
                icon_bg = {
                    "positive": "rgba(34,197,94,.12)",
                    "warning":  "rgba(245,158,11,.12)",
                    "info":     "rgba(59,130,246,.12)",
                    "alert":    "rgba(239,68,68,.12)",
                }.get(insight["type"], "rgba(139,149,163,.08)")

                st.markdown(f"""
                <div class="insight-card">
                  <div class="insight-icon" style="background:{icon_bg};">{icon}</div>
                  <div>
                    <div class="insight-title">{insight['title']}</div>
                    <div class="insight-body">{insight['body']}</div>
                  </div>
                </div>
                """, unsafe_allow_html=True)
        else:
            st.info("No AI insights available for this analysis.")

        # Suggested Modifications
        mods = result.get("suggested_modifications", [])
        if mods:
            st.markdown("<br>", unsafe_allow_html=True)
            st.markdown("**🛠️ Suggested Modifications**")
            for mod in mods:
                st.markdown(f'<span class="mod-chip">→ {mod}</span>', unsafe_allow_html=True)

    # ════════════════════════════════════════════════════════════════════
    # TAB 5 — AI Narrative
    # ════════════════════════════════════════════════════════════════════
    with tab5:
        narrative = result.get("ai_narrative", "")
        if narrative:
            paragraphs = [p.strip() for p in narrative.split("\n\n") if p.strip()]
            paras_html = "".join(f"<p>{p}</p>" for p in paragraphs)
            st.markdown(f'<div class="narrative-text">{paras_html}</div>', unsafe_allow_html=True)
        else:
            st.info("No narrative available.")

        rec_detail = result.get("ai_recommendation_detail", "")
        if rec_detail:
            st.markdown("<br>", unsafe_allow_html=True)
            st.markdown("**🎯 Detailed Recommendation**")
            st.markdown(f'<div class="narrative-text">{rec_detail}</div>', unsafe_allow_html=True)

# ── Empty state ───────────────────────────────────────────────────────────────
else:
    st.markdown("""
    <div style="text-align:center;padding:80px 40px;">
      <div style="font-size:3rem;margin-bottom:16px;">⚡</div>
      <div style="font-family:Arial Black,sans-serif;font-weight:900;font-size:1.6rem;
                  color:#e8ecf0;letter-spacing:-0.04em;margin-bottom:10px;">
        Ready to analyze your promotion
      </div>
      <div style="font-size:0.9rem;color:#525d6b;max-width:420px;margin:0 auto;line-height:1.6;">
        Fill in the promotion details in the sidebar and click
        <strong style="color:#00e5a0;">Run AI Analysis</strong> to get an AI-powered
        Go/Caution/Stop recommendation with full profit, cannibalization, and risk analysis.
      </div>
    </div>
    """, unsafe_allow_html=True)

    # Quick-start cards
    c1, c2, c3 = st.columns(3)
    for col, icon, title, desc in [
        (c1, "🎯", "Clear Verdict", "Get a definitive Go / Caution / Stop recommendation backed by data"),
        (c2, "🔍", "Cannibalization Analysis", "See exactly which sibling SKUs will lose sales and by how much"),
        (c3, "💰", "Profit Waterfall", "Understand the full P&L impact — not just top-line sales lift"),
    ]:
        with col:
            st.markdown(f"""
            <div style="background:#111418;border:1px solid #232830;border-radius:12px;
                        padding:22px;text-align:center;">
              <div style="font-size:1.8rem;margin-bottom:10px;">{icon}</div>
              <div style="font-size:0.88rem;font-weight:700;color:#e8ecf0;margin-bottom:8px;">{title}</div>
              <div style="font-size:0.78rem;color:#525d6b;line-height:1.5;">{desc}</div>
            </div>
            """, unsafe_allow_html=True)
