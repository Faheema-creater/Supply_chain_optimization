# -*- coding: utf-8 -*-
"""
Supply Chain Optimization – Interactive Streamlit Dashboard
============================================================
Author  : Faheema MZ
Project : BCA - Data Analytics with AI Final Project
File    : app.py

Run:
    streamlit run app.py
"""

import math
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns
import streamlit as st
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import LabelEncoder

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Supply Chain Optimization Dashboard",
    page_icon="📦",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Paths ───────────────────────────────────────────────────────────────────────
BASE_DIR   = Path(__file__).parent
DATA_FILE  = BASE_DIR / "data" / "supply_chain_dataset1.csv"
FIG_DIR    = BASE_DIR / "outputs" / "figures"
RES_DIR    = BASE_DIR / "outputs" / "results"
MODEL_DIR  = BASE_DIR / "models" / "trained_models"

# ── Custom CSS ──────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main-header {
        background: linear-gradient(135deg, #1e3a5f 0%, #2d6a9f 100%);
        padding: 1.5rem 2rem;
        border-radius: 12px;
        margin-bottom: 1.5rem;
        color: white;
    }
    .main-header h1 { margin: 0; font-size: 1.8rem; }
    .main-header p  { margin: 0.3rem 0 0; opacity: 0.85; font-size: 0.95rem; }

    .kpi-card {
        background: #f7f8fa;
        border: 1px solid #e5e7eb;
        border-left: 4px solid #3b82d4;
        border-radius: 8px;
        padding: 0.9rem 1.2rem;
        text-align: center;
    }
    .kpi-card .kpi-value { font-size: 1.6rem; font-weight: 700; color: #1f2328; }
    .kpi-card .kpi-label { font-size: 0.78rem; color: #57606a; margin-top: 2px; text-transform: uppercase; letter-spacing: .04em; }

    .section-header {
        font-size: 1.1rem;
        font-weight: 700;
        color: #1e3a5f;
        border-bottom: 2px solid #3b82d4;
        padding-bottom: 0.3rem;
        margin: 1.2rem 0 0.8rem;
    }
    [data-testid="stSidebar"] { background: #f0f4f8; }
</style>
""", unsafe_allow_html=True)

# ── Data loading ────────────────────────────────────────────────────────────────
@st.cache_data(show_spinner="Loading & preprocessing dataset…")
def load_data():
    df = pd.read_csv(DATA_FILE, parse_dates=["Date"])
    numeric_cols = [
        "Units_Sold","Inventory_Level","Supplier_Lead_Time_Days",
        "Reorder_Point","Order_Quantity","Unit_Cost","Unit_Price",
        "Promotion_Flag","Stockout_Flag","Demand_Forecast"
    ]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=numeric_cols)

    df["Revenue"]        = df["Units_Sold"] * df["Unit_Price"]
    df["COGS"]           = df["Units_Sold"] * df["Unit_Cost"]
    df["Gross_Profit"]   = df["Revenue"] - df["COGS"]
    df["Profit_Margin"]  = df["Gross_Profit"] / df["Revenue"].replace(0, np.nan)
    df["Stockout_Proxy"] = (df["Inventory_Level"] < df["Reorder_Point"]).astype(int)
    df["Forecast_Error"] = df["Units_Sold"] - df["Demand_Forecast"]
    df["Month"]          = df["Date"].dt.to_period("M")
    df["Month_str"]      = df["Month"].astype(str)
    df["Week"]           = df["Date"].dt.isocalendar().week.astype(int)
    df["DayOfWeek"]      = df["Date"].dt.day_name()
    return df

df = load_data()

# ── Sidebar ─────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.image("https://img.icons8.com/fluency/80/supply-chain.png", width=60)
    st.markdown("## Filters")

    regions    = ["All"] + sorted(df["Region"].unique().tolist())
    warehouses = ["All"] + sorted(df["Warehouse_ID"].unique().tolist())
    skus       = ["All"] + sorted(df["SKU_ID"].unique().tolist())

    sel_region    = st.selectbox("Region",       regions)
    sel_warehouse = st.selectbox("Warehouse",    warehouses)
    sel_sku       = st.selectbox("SKU",          skus)
    date_range    = st.date_input(
        "Date Range",
        value=[df["Date"].min().date(), df["Date"].max().date()],
        min_value=df["Date"].min().date(),
        max_value=df["Date"].max().date(),
    )

    st.markdown("---")
    page = st.radio("Navigation", [
        "📊 Overview",
        "📈 Demand Analysis",
        "🏪 Inventory & Stockout",
        "💰 Revenue & Profit",
        "🏭 Warehouse & Supplier",
        "🤖 AI Forecasting",
        "💡 Recommendations",
    ])

# ── Apply filters ───────────────────────────────────────────────────────────────
dff = df.copy()
if sel_region    != "All": dff = dff[dff["Region"]       == sel_region]
if sel_warehouse != "All": dff = dff[dff["Warehouse_ID"] == sel_warehouse]
if sel_sku       != "All": dff = dff[dff["SKU_ID"]       == sel_sku]
if len(date_range) == 2:
    dff = dff[(dff["Date"].dt.date >= date_range[0]) & (dff["Date"].dt.date <= date_range[1])]

# ── Helper: matplotlib figure → st ─────────────────────────────────────────────
def mpl_fig(figsize=(12,4)):
    fig, ax = plt.subplots(figsize=figsize)
    return fig, ax

sns.set_theme(style="whitegrid", palette="muted", font_scale=0.95)
COLORS = ["#3b82f6","#10b981","#f59e0b","#ef4444","#8b5cf6","#06b6d4","#f43f5e","#84cc16"]

# ═══════════════════════════════════════════════════════════════════════════════
# PAGE: OVERVIEW
# ═══════════════════════════════════════════════════════════════════════════════
if page == "📊 Overview":
    st.markdown("""
    <div class="main-header">
      <h1>📦 Supply Chain Optimization Dashboard</h1>
      <p>Author: Faheema MZ &nbsp;|&nbsp; BCA – Data Analytics with AI &nbsp;|&nbsp; 2024</p>
    </div>
    """, unsafe_allow_html=True)

    # KPI Row
    k1,k2,k3,k4,k5,k6 = st.columns(6)
    kpis = [
        (k1, f"₹{dff['Revenue'].sum()/1e6:.2f}M",   "Total Revenue"),
        (k2, f"₹{dff['Gross_Profit'].sum()/1e6:.2f}M", "Gross Profit"),
        (k3, f"{dff['Gross_Profit'].sum()/dff['Revenue'].sum()*100:.1f}%", "Profit Margin"),
        (k4, f"{dff['Units_Sold'].sum()/1e6:.2f}M",  "Units Sold"),
        (k5, f"{dff['Stockout_Proxy'].mean()*100:.1f}%", "Stockout Rate"),
        (k6, f"{dff['Supplier_Lead_Time_Days'].mean():.1f}d", "Avg Lead Time"),
    ]
    for col, val, lbl in kpis:
        with col:
            st.markdown(f"""
            <div class="kpi-card">
              <div class="kpi-value">{val}</div>
              <div class="kpi-label">{lbl}</div>
            </div>""", unsafe_allow_html=True)

    st.markdown("")
    c1, c2 = st.columns(2)

    with c1:
        st.markdown('<div class="section-header">Monthly Revenue vs Profit</div>', unsafe_allow_html=True)
        mf = dff.groupby("Month_str").agg(Revenue=("Revenue","sum"), Profit=("Gross_Profit","sum")).reset_index()
        fig, ax = mpl_fig((9,4))
        ax.bar(mf["Month_str"], mf["Revenue"], label="Revenue", color="#3b82f6", alpha=0.85)
        ax.bar(mf["Month_str"], mf["Profit"],  label="Profit",  color="#10b981", alpha=0.9)
        ax.set_xlabel("Month"); ax.set_ylabel("Amount (₹)")
        ax.tick_params(axis="x", rotation=45); ax.legend(fontsize=9)
        st.pyplot(fig); plt.close()

    with c2:
        st.markdown('<div class="section-header">Regional Sales Distribution</div>', unsafe_allow_html=True)
        rd = dff.groupby("Region")["Units_Sold"].sum()
        fig, ax = mpl_fig((6,4))
        ax.pie(rd.values, labels=rd.index, autopct="%1.1f%%",
               colors=COLORS[:len(rd)], startangle=90)
        st.pyplot(fig); plt.close()

    c3, c4 = st.columns(2)
    with c3:
        st.markdown('<div class="section-header">Daily Demand Trend (7-Day MA)</div>', unsafe_allow_html=True)
        daily = dff.groupby("Date")["Units_Sold"].sum().reset_index()
        fig, ax = mpl_fig((9,4))
        ax.plot(daily["Date"], daily["Units_Sold"], alpha=0.3, color="#94a3b8", linewidth=0.8)
        ax.plot(daily["Date"], daily["Units_Sold"].rolling(7).mean(), color="#ef4444", linewidth=2, label="7-Day MA")
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b")); ax.legend(fontsize=9)
        ax.set_ylabel("Units Sold")
        st.pyplot(fig); plt.close()

    with c4:
        st.markdown('<div class="section-header">Promotion Impact on Sales</div>', unsafe_allow_html=True)
        promo = dff.groupby("Promotion_Flag")["Units_Sold"].mean().reset_index()
        promo["Label"] = promo["Promotion_Flag"].map({0:"No Promotion",1:"Promotion"})
        fig, ax = mpl_fig((6,4))
        bars = ax.bar(promo["Label"], promo["Units_Sold"], color=["#94a3b8","#f59e0b"], width=0.4)
        for b in bars:
            ax.text(b.get_x()+b.get_width()/2, b.get_height()+0.2,
                    f"{b.get_height():.1f}", ha="center", va="bottom", fontsize=10)
        ax.set_ylabel("Avg Units Sold")
        st.pyplot(fig); plt.close()

# ═══════════════════════════════════════════════════════════════════════════════
# PAGE: DEMAND ANALYSIS
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "📈 Demand Analysis":
    st.markdown('<div class="section-header">Demand Analysis</div>', unsafe_allow_html=True)

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Monthly Total Units Sold**")
        md = dff.groupby("Month_str")["Units_Sold"].sum().reset_index()
        fig, ax = mpl_fig((9,4))
        ax.bar(md["Month_str"], md["Units_Sold"], color="#3b82f6")
        ax.tick_params(axis="x", rotation=45); ax.set_ylabel("Units Sold")
        st.pyplot(fig); plt.close()

    with c2:
        st.markdown("**Top 10 SKUs by Demand**")
        top_sku = dff.groupby("SKU_ID")["Units_Sold"].sum().nlargest(10).sort_values()
        fig, ax = mpl_fig((8,4))
        top_sku.plot(kind="barh", ax=ax, color="#6366f1")
        ax.set_xlabel("Units Sold")
        st.pyplot(fig); plt.close()

    st.markdown("**Day-of-Week Demand Pattern**")
    dow_order = ["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"]
    dow = dff.groupby("DayOfWeek")["Units_Sold"].mean().reindex(dow_order)
    fig, ax = mpl_fig((10,3.5))
    ax.bar(dow.index, dow.values, color="#0ea5e9")
    ax.set_ylabel("Avg Units Sold"); ax.tick_params(axis="x", rotation=25)
    st.pyplot(fig); plt.close()

    st.markdown("**Actual vs Dataset Forecast Demand (Daily)**")
    daily2 = dff.groupby("Date").agg(Actual=("Units_Sold","sum"), Forecast=("Demand_Forecast","sum")).reset_index()
    fig, ax = mpl_fig((14,4))
    ax.plot(daily2["Date"], daily2["Actual"],   color="#3b82f6", linewidth=1.0, label="Actual")
    ax.plot(daily2["Date"], daily2["Forecast"], color="#f59e0b", linewidth=1.0, linestyle="--", label="Forecast")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b")); ax.legend()
    ax.set_ylabel("Total Units")
    st.pyplot(fig); plt.close()

# ═══════════════════════════════════════════════════════════════════════════════
# PAGE: INVENTORY & STOCKOUT
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "🏪 Inventory & Stockout":
    st.markdown('<div class="section-header">Inventory & Stockout Analysis</div>', unsafe_allow_html=True)

    c1, c2, c3 = st.columns(3)
    inv_metrics = [
        (c1, f"{dff['Inventory_Level'].mean():.0f}",   "Avg Inventory Level"),
        (c2, f"{dff['Stockout_Proxy'].sum():,}",        "Total Stockout Events"),
        (c3, f"{dff['Stockout_Proxy'].mean()*100:.2f}%","Stockout Rate"),
    ]
    for col, val, lbl in inv_metrics:
        with col:
            st.markdown(f"""<div class="kpi-card">
              <div class="kpi-value">{val}</div><div class="kpi-label">{lbl}</div>
            </div>""", unsafe_allow_html=True)

    st.markdown("")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Monthly Stockout Events**")
        ms = dff.groupby("Month_str")["Stockout_Proxy"].sum().reset_index()
        fig, ax = mpl_fig((9,4))
        ax.bar(ms["Month_str"], ms["Stockout_Proxy"], color="#dc2626")
        ax.tick_params(axis="x", rotation=45); ax.set_ylabel("Stockout Days")
        st.pyplot(fig); plt.close()

    with c2:
        st.markdown("**Stockout Events by Warehouse**")
        ws = dff.groupby("Warehouse_ID")["Stockout_Proxy"].sum().sort_values(ascending=False)
        fig, ax = mpl_fig((7,4))
        ws.plot(kind="bar", ax=ax, color="#f97316")
        ax.tick_params(axis="x", rotation=0); ax.set_ylabel("Stockout Days")
        st.pyplot(fig); plt.close()

    st.markdown("**Top 15 SKUs by Stockout Events**")
    sku_so = dff.groupby("SKU_ID")["Stockout_Proxy"].sum().nlargest(15)
    fig, ax = mpl_fig((12,4))
    sku_so.sort_values().plot(kind="barh", ax=ax, color="#ef4444")
    ax.set_xlabel("Stockout Days")
    st.pyplot(fig); plt.close()

    # Inventory optimization table
    if (RES_DIR / "inventory_optimization.csv").exists():
        st.markdown("**Inventory Optimization Table (EOQ & Safety Stock)**")
        inv_opt = pd.read_csv(RES_DIR / "inventory_optimization.csv")
        risk_color = {"Low Risk": "🟢", "Medium Risk": "🟡", "High Risk": "🔴"}
        inv_opt["Risk"] = inv_opt["Inventory_Risk"].map(risk_color) + " " + inv_opt["Inventory_Risk"]
        st.dataframe(
            inv_opt[["SKU_ID","avg_inventory","Safety_Stock","Reorder_Point_Calc","EOQ","Risk"]]
            .rename(columns={"avg_inventory":"Avg Inventory","Safety_Stock":"Safety Stock",
                             "Reorder_Point_Calc":"Reorder Point","EOQ":"EOQ","Risk":"Risk Level"}),
            use_container_width=True, height=320
        )

# ═══════════════════════════════════════════════════════════════════════════════
# PAGE: REVENUE & PROFIT
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "💰 Revenue & Profit":
    st.markdown('<div class="section-header">Revenue & Profitability Analysis</div>', unsafe_allow_html=True)

    c1, c2, c3, c4 = st.columns(4)
    rev_kpis = [
        (c1, f"₹{dff['Revenue'].sum():,.0f}",        "Total Revenue"),
        (c2, f"₹{dff['COGS'].sum():,.0f}",           "Total COGS"),
        (c3, f"₹{dff['Gross_Profit'].sum():,.0f}",   "Gross Profit"),
        (c4, f"{dff['Gross_Profit'].sum()/dff['Revenue'].sum()*100:.2f}%", "Profit Margin"),
    ]
    for col, val, lbl in rev_kpis:
        with col:
            st.markdown(f"""<div class="kpi-card">
              <div class="kpi-value" style="font-size:1.2rem">{val}</div><div class="kpi-label">{lbl}</div>
            </div>""", unsafe_allow_html=True)

    st.markdown("")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Top 10 SKUs by Revenue**")
        sr = dff.groupby("SKU_ID")["Revenue"].sum().nlargest(10).sort_values()
        fig, ax = mpl_fig((8,4))
        sr.plot(kind="barh", ax=ax, color="#8b5cf6")
        ax.set_xlabel("Revenue (₹)")
        st.pyplot(fig); plt.close()

    with c2:
        st.markdown("**Revenue by Region**")
        rr = dff.groupby("Region")["Revenue"].sum().sort_values(ascending=False)
        fig, ax = mpl_fig((7,4))
        rr.plot(kind="bar", ax=ax, color=COLORS[:len(rr)])
        ax.tick_params(axis="x", rotation=0); ax.set_ylabel("Revenue (₹)")
        st.pyplot(fig); plt.close()

    st.markdown("**Monthly Revenue, COGS & Gross Profit**")
    mf2 = dff.groupby("Month_str").agg(
        Revenue=("Revenue","sum"), COGS=("COGS","sum"), Profit=("Gross_Profit","sum")
    ).reset_index()
    fig, ax = mpl_fig((14,5))
    x = range(len(mf2))
    ax.bar([i-0.28 for i in x], mf2["Revenue"], width=0.28, label="Revenue", color="#3b82f6", alpha=0.85)
    ax.bar([i     for i in x], mf2["COGS"],    width=0.28, label="COGS",    color="#f59e0b", alpha=0.85)
    ax.bar([i+0.28 for i in x], mf2["Profit"], width=0.28, label="Profit",  color="#10b981", alpha=0.9)
    ax.set_xticks(list(x)); ax.set_xticklabels(mf2["Month_str"], rotation=45, ha="right")
    ax.set_ylabel("Amount (₹)"); ax.legend()
    st.pyplot(fig); plt.close()

# ═══════════════════════════════════════════════════════════════════════════════
# PAGE: WAREHOUSE & SUPPLIER
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "🏭 Warehouse & Supplier":
    st.markdown('<div class="section-header">Warehouse & Supplier Performance</div>', unsafe_allow_html=True)

    wh = dff.groupby("Warehouse_ID").agg(
        Units_Sold=("Units_Sold","sum"), Avg_Inventory=("Inventory_Level","mean"),
        Lead_Time=("Supplier_Lead_Time_Days","mean"), Stockout=("Stockout_Proxy","sum"),
        Revenue=("Revenue","sum"), Profit=("Gross_Profit","sum")
    ).reset_index()

    st.markdown("**Warehouse Performance Table**")
    st.dataframe(wh.style.format({
        "Units_Sold":"{:,.0f}","Avg_Inventory":"{:.1f}","Lead_Time":"{:.2f}",
        "Stockout":"{:,.0f}","Revenue":"₹{:,.2f}","Profit":"₹{:,.2f}"
    }), use_container_width=True)

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Units Sold by Warehouse**")
        fig, ax = mpl_fig((7,4))
        ax.bar(wh["Warehouse_ID"], wh["Units_Sold"], color="#3b82f6")
        ax.set_ylabel("Units Sold")
        st.pyplot(fig); plt.close()

    with c2:
        st.markdown("**Stockout Events by Warehouse**")
        fig, ax = mpl_fig((7,4))
        ax.bar(wh["Warehouse_ID"], wh["Stockout"], color="#ef4444")
        ax.set_ylabel("Stockout Days")
        st.pyplot(fig); plt.close()

    st.markdown("---")
    st.markdown('<div class="section-header">Supplier Analysis</div>', unsafe_allow_html=True)

    sup = dff.groupby("Supplier_ID").agg(
        SKUs=("SKU_ID","nunique"), Units=("Units_Sold","sum"),
        Order_Qty=("Order_Quantity","sum"), Lead_Time=("Supplier_Lead_Time_Days","mean"),
        Stockout=("Stockout_Proxy","sum"), Revenue=("Revenue","sum")
    ).reset_index()

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Average Lead Time by Supplier**")
        sup_s = sup.sort_values("Lead_Time")
        fig, ax = mpl_fig((8,4))
        ax.barh(sup_s["Supplier_ID"], sup_s["Lead_Time"], color="#6366f1")
        ax.set_xlabel("Days"); ax.invert_yaxis()
        st.pyplot(fig); plt.close()

    with c2:
        st.markdown("**Total Order Quantity by Supplier**")
        sup_s2 = sup.sort_values("Order_Qty", ascending=False)
        fig, ax = mpl_fig((8,4))
        ax.bar(sup_s2["Supplier_ID"], sup_s2["Order_Qty"], color="#f59e0b")
        ax.tick_params(axis="x", rotation=45); ax.set_ylabel("Units Ordered")
        st.pyplot(fig); plt.close()

    st.markdown("**Supplier Performance Table**")
    st.dataframe(sup.style.format({
        "Units":"{:,.0f}","Order_Qty":"{:,.0f}","Lead_Time":"{:.2f}",
        "Stockout":"{:,.0f}","Revenue":"₹{:,.2f}"
    }), use_container_width=True)

# ═══════════════════════════════════════════════════════════════════════════════
# PAGE: AI FORECASTING
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "🤖 AI Forecasting":
    st.markdown('<div class="section-header">AI / ML – Demand Forecasting</div>', unsafe_allow_html=True)

    # Load saved metrics
    if (RES_DIR / "model_metrics.csv").exists():
        metrics = pd.read_csv(RES_DIR / "model_metrics.csv")
        st.markdown("**Model Comparison – Evaluation Metrics**")
        st.dataframe(metrics.style.format({"MAE":"{:.3f}","RMSE":"{:.3f}","R2":"{:.4f}","MAPE":"{:.2f}%"}),
                     use_container_width=True)

        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**RMSE Comparison (lower is better)**")
            fig, ax = mpl_fig((7,4))
            ax.bar(metrics["Model"], metrics["RMSE"], color=COLORS[:len(metrics)])
            ax.set_ylabel("RMSE"); ax.tick_params(axis="x", rotation=15)
            st.pyplot(fig); plt.close()

        with c2:
            st.markdown("**R² Score Comparison (higher is better)**")
            fig, ax = mpl_fig((7,4))
            ax.bar(metrics["Model"], metrics["R2"], color=COLORS[:len(metrics)])
            ax.set_ylabel("R²"); ax.tick_params(axis="x", rotation=15)
            st.pyplot(fig); plt.close()

    # Show saved figures
    col_map = {
        "18_actual_vs_predicted.png": "Actual vs Predicted Demand (Best Model – First 200 Test Points)",
        "20_feature_importance.png":  "Top 10 Feature Importances – Random Forest",
    }
    for fname, caption in col_map.items():
        fp = FIG_DIR / fname
        if fp.exists():
            st.markdown(f"**{caption}**")
            st.image(str(fp), use_container_width=True)

    # Live prediction demo
    st.markdown("---")
    st.markdown("**Live Prediction Demo (Gradient Boosting)**")
    model_path = MODEL_DIR / "best_demand_model.pkl"
    if model_path.exists():
        with open(model_path, "rb") as f:
            model = pickle.load(f)

        le = LabelEncoder()
        col1, col2, col3 = st.columns(3)
        with col1:
            inv_lvl  = st.slider("Inventory Level",     0, 1000, 500)
            lead_t   = st.slider("Lead Time (days)",     1,   20,   8)
            rop      = st.slider("Reorder Point",        0,  600, 300)
        with col2:
            unit_c   = st.slider("Unit Cost (₹)",        5,  100,  15)
            unit_p   = st.slider("Unit Price (₹)",       5,  200,  25)
            promo    = st.selectbox("Promotion",          [0,1])
        with col3:
            day_yr   = st.slider("Day of Year",          1,  366, 180)
            week     = st.slider("Week",                  1,   52,  26)
            dow_enc  = st.slider("Day of Week (0=Mon)",   0,    6,   2)

        feat = np.array([[2, 0, 0, 0,
                          day_yr, dow_enc, week,
                          inv_lvl, lead_t, rop, unit_c, unit_p, promo,
                          20, 20, 20, 20]])
        pred = max(0, model.predict(feat)[0])
        st.success(f"Predicted Units Sold: **{pred:.1f} units**")
    else:
        st.info("Run `python FaheemaMZ_SupplyChainOptimization.py` first to train and save the model.")

# ═══════════════════════════════════════════════════════════════════════════════
# PAGE: RECOMMENDATIONS
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "💡 Recommendations":
    st.markdown('<div class="section-header">Business Recommendations</div>', unsafe_allow_html=True)

    rec_file = RES_DIR / "recommendations.txt"
    if rec_file.exists():
        with open(rec_file, "r", encoding="cp1252", errors="replace") as f:
            recs_raw = f.read()
        lines = [l.strip() for l in recs_raw.split("\n") if l.strip() and not l.startswith("=") and "RECOMMENDATIONS" not in l]
        icons = ["🔴","🏭","🚚","🎯","🤖","📦","🛡️"]
        for i, line in enumerate(lines):
            if line:
                icon = icons[i] if i < len(icons) else "•"
                st.markdown(f"""
                <div style="background:#f7f8fa;border:1px solid #e5e7eb;border-left:4px solid #3b82d4;
                            border-radius:8px;padding:0.9rem 1.2rem;margin-bottom:0.8rem">
                  <span style="font-size:1.1rem">{icon}</span>&nbsp; {line}
                </div>""", unsafe_allow_html=True)
    else:
        st.info("Run the main script first to generate recommendations.")

    # Correlation heatmap
    st.markdown("---")
    st.markdown("**Feature Correlation Heatmap**")
    fp = FIG_DIR / "22_correlation_heatmap.png"
    if fp.exists():
        st.image(str(fp), use_container_width=True)
