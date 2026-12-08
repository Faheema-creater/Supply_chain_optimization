# -*- coding: utf-8 -*-
"""
Supply Chain Optimization Using Data Analytics and AI
======================================================
Author  : Faheema MZ
Project : BCA - Data Analytics with AI Final Project
File    : FaheemaMZ_SupplyChainOptimization.py

Run this script to perform the complete end-to-end supply-chain analysis,
generate all charts into outputs/figures/, save result CSVs into outputs/results/,
and print a full summary to the console.

Usage:
    python FaheemaMZ_SupplyChainOptimization.py
"""

# ─────────────────────────────────────────────
# 1. IMPORTS
# ─────────────────────────────────────────────
import os
import sys
import io
import math
import csv
import json
import statistics
import datetime
import pickle
from collections import defaultdict
from pathlib import Path

# Ensure UTF-8 output on Windows consoles (avoids cp1252 encoding errors)
if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

# Third-party imports (must be installed via requirements.txt)
try:
    import numpy as np
    import pandas as pd
    import matplotlib
    matplotlib.use("Agg")          # non-interactive backend for script execution
    import matplotlib.pyplot as plt
    import matplotlib.dates as mdates
    import seaborn as sns
    from sklearn.linear_model import LinearRegression
    from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
    from sklearn.preprocessing import LabelEncoder
except ImportError as exc:
    sys.exit(f"[ERROR] Missing dependency: {exc}\n"
             "Run:  pip install -r requirements.txt")

# ─────────────────────────────────────────────
# 2. CONFIGURATION
# ─────────────────────────────────────────────
BASE_DIR     = Path(__file__).parent
DATA_FILE    = BASE_DIR / "data" / "supply_chain_dataset1.csv"
FIG_DIR      = BASE_DIR / "outputs" / "figures"
RES_DIR      = BASE_DIR / "outputs" / "results"
MODEL_DIR    = BASE_DIR / "models" / "trained_models"

FIG_DIR.mkdir(parents=True, exist_ok=True)
RES_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
sns.set_theme(style="whitegrid", palette="muted", font_scale=1.0)
plt.rcParams.update({"figure.dpi": 120, "figure.autolayout": True})

SECTION_LINE = "=" * 70


def section(title: str):
    print(f"\n{SECTION_LINE}\n  {title}\n{SECTION_LINE}")


def save_fig(name: str):
    path = FIG_DIR / f"{name}.png"
    plt.savefig(path, bbox_inches="tight")
    plt.close()
    print(f"  [FIGURE] Saved → {path.relative_to(BASE_DIR)}")


# ─────────────────────────────────────────────
# 3. DATASET LOADING & VALIDATION
# ─────────────────────────────────────────────
def load_dataset() -> pd.DataFrame:
    section("DATASET LOADING")
    if not DATA_FILE.exists():
        sys.exit(f"[ERROR] Dataset not found: {DATA_FILE}\n"
                 "Place supply_chain_dataset1.csv in the data/ folder.")

    df = pd.read_csv(DATA_FILE, parse_dates=["Date"])
    print(f"  File     : {DATA_FILE.relative_to(BASE_DIR)}")
    print(f"  Shape    : {df.shape[0]:,} rows × {df.shape[1]} columns")
    print(f"  Columns  : {list(df.columns)}")
    print(f"  Date range: {df['Date'].min().date()}  to  {df['Date'].max().date()}")
    return df


def validate_schema(df: pd.DataFrame) -> None:
    section("SCHEMA VALIDATION")
    expected = [
        "Date", "SKU_ID", "Warehouse_ID", "Supplier_ID", "Region",
        "Units_Sold", "Inventory_Level", "Supplier_Lead_Time_Days",
        "Reorder_Point", "Order_Quantity", "Unit_Cost", "Unit_Price",
        "Promotion_Flag", "Stockout_Flag", "Demand_Forecast"
    ]
    missing_cols = [c for c in expected if c not in df.columns]
    if missing_cols:
        print(f"  [WARNING] Expected columns not found: {missing_cols}")
    else:
        print("  All expected columns are present. [OK]")

    print("\n  Data Types:")
    print(df.dtypes.to_string())

    print("\n  Missing Values:")
    mv = df.isnull().sum()
    print(mv[mv > 0].to_string() if mv.any() else "  None - dataset is complete. [OK]")

    print(f"\n  Duplicate Rows : {df.duplicated().sum():,}")
    print(f"  Stockout_Flag=1: {(df['Stockout_Flag'] == 1).sum():,}  "
          "(note: proxy used - Inventory_Level < Reorder_Point)")


# ─────────────────────────────────────────────
# 4. DATA PREPROCESSING
# ─────────────────────────────────────────────
def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    section("DATA PREPROCESSING")

    # Remove exact duplicates
    before = len(df)
    df = df.drop_duplicates()
    print(f"  Duplicate rows removed : {before - len(df):,}")

    # Ensure correct types
    numeric_cols = [
        "Units_Sold", "Inventory_Level", "Supplier_Lead_Time_Days",
        "Reorder_Point", "Order_Quantity", "Unit_Cost", "Unit_Price",
        "Promotion_Flag", "Stockout_Flag", "Demand_Forecast"
    ]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Drop rows where critical numeric fields are NaN (if any)
    before = len(df)
    df = df.dropna(subset=numeric_cols)
    print(f"  Rows dropped (invalid numerics) : {before - len(df):,}")

    # Derived columns
    df["Revenue"]          = df["Units_Sold"] * df["Unit_Price"]
    df["COGS"]             = df["Units_Sold"] * df["Unit_Cost"]
    df["Gross_Profit"]     = df["Revenue"] - df["COGS"]
    df["Profit_Margin"]    = df["Gross_Profit"] / df["Revenue"].replace(0, np.nan)
    df["Stockout_Proxy"]   = (df["Inventory_Level"] < df["Reorder_Point"]).astype(int)
    df["Forecast_Error"]   = df["Units_Sold"] - df["Demand_Forecast"]
    df["Month"]            = df["Date"].dt.to_period("M")
    df["Week"]             = df["Date"].dt.isocalendar().week.astype(int)
    df["DayOfWeek"]        = df["Date"].dt.day_name()

    print(f"  Final shape : {df.shape[0]:,} rows × {df.shape[1]} columns")
    print("  Derived columns added: Revenue, COGS, Gross_Profit, Profit_Margin, "
          "Stockout_Proxy, Forecast_Error, Month, Week, DayOfWeek")
    return df


# ─────────────────────────────────────────────
# 5. BASIC STATISTICS
# ─────────────────────────────────────────────
def basic_statistics(df: pd.DataFrame) -> dict:
    section("BASIC STATISTICS")
    stats = {
        "total_rows"          : len(df),
        "total_revenue"       : df["Revenue"].sum(),
        "total_cogs"          : df["COGS"].sum(),
        "total_profit"        : df["Gross_Profit"].sum(),
        "avg_profit_margin"   : df["Gross_Profit"].sum() / df["Revenue"].sum(),
        "total_units_sold"    : df["Units_Sold"].sum(),
        "avg_units_sold"      : df["Units_Sold"].mean(),
        "total_inventory"     : df["Inventory_Level"].sum(),
        "avg_inventory"       : df["Inventory_Level"].mean(),
        "stockout_events"     : df["Stockout_Proxy"].sum(),
        "stockout_rate"       : df["Stockout_Proxy"].mean(),
        "avg_lead_time"       : df["Supplier_Lead_Time_Days"].mean(),
        "total_order_qty"     : df["Order_Quantity"].sum(),
        "sku_count"           : df["SKU_ID"].nunique(),
        "warehouse_count"     : df["Warehouse_ID"].nunique(),
        "supplier_count"      : df["Supplier_ID"].nunique(),
        "region_count"        : df["Region"].nunique(),
        "date_range_days"     : (df["Date"].max() - df["Date"].min()).days + 1,
    }
    for k, v in stats.items():
        if isinstance(v, float):
            print(f"  {k:<25} : {v:,.4f}")
        else:
            print(f"  {k:<25} : {v:,}")
    return stats


# ─────────────────────────────────────────────
# 6. EXPLORATORY DATA ANALYSIS – DEMAND
# ─────────────────────────────────────────────
def eda_demand(df: pd.DataFrame):
    section("EDA – DEMAND ANALYSIS")

    # Monthly demand
    monthly = df.groupby("Month")["Units_Sold"].sum().reset_index()
    monthly["Month_str"] = monthly["Month"].astype(str)

    fig, ax = plt.subplots(figsize=(12, 4))
    ax.bar(monthly["Month_str"], monthly["Units_Sold"], color="#3b82f6", edgecolor="white")
    ax.set_title("Monthly Total Units Sold (2024)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Month"); ax.set_ylabel("Units Sold")
    ax.tick_params(axis="x", rotation=45)
    save_fig("01_monthly_demand")

    # Daily demand trend
    daily = df.groupby("Date")["Units_Sold"].sum().reset_index()
    daily_7ma = daily["Units_Sold"].rolling(7).mean()

    fig, ax = plt.subplots(figsize=(14, 4))
    ax.plot(daily["Date"], daily["Units_Sold"], alpha=0.35, color="#94a3b8", linewidth=0.8, label="Daily")
    ax.plot(daily["Date"], daily_7ma, color="#ef4444", linewidth=1.8, label="7-Day MA")
    ax.set_title("Daily Demand Trend with 7-Day Moving Average", fontsize=13, fontweight="bold")
    ax.set_xlabel("Date"); ax.set_ylabel("Units Sold")
    ax.legend(); ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
    save_fig("02_daily_demand_trend")

    # Top 10 SKUs by units sold
    sku_demand = df.groupby("SKU_ID")["Units_Sold"].sum().nlargest(10)
    fig, ax = plt.subplots(figsize=(10, 4))
    sku_demand.sort_values().plot(kind="barh", ax=ax, color="#6366f1")
    ax.set_title("Top 10 SKUs by Total Units Sold", fontsize=13, fontweight="bold")
    ax.set_xlabel("Units Sold"); ax.set_ylabel("SKU")
    save_fig("03_top10_sku_demand")

    # Regional demand
    region_demand = df.groupby("Region")["Units_Sold"].sum().sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(7, 4))
    region_demand.plot(kind="bar", ax=ax, color=["#3b82f6","#10b981","#f59e0b","#ef4444"], edgecolor="white")
    ax.set_title("Total Units Sold by Region", fontsize=13, fontweight="bold")
    ax.set_xlabel("Region"); ax.set_ylabel("Units Sold")
    ax.tick_params(axis="x", rotation=0)
    save_fig("04_regional_demand")

    # Promotion impact
    promo = df.groupby("Promotion_Flag")["Units_Sold"].mean().reset_index()
    promo["Label"] = promo["Promotion_Flag"].map({0: "No Promotion", 1: "Promotion"})
    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar(promo["Label"], promo["Units_Sold"],
                  color=["#94a3b8", "#f59e0b"], edgecolor="white", width=0.4)
    for bar in bars:
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1,
                f"{bar.get_height():.1f}", ha="center", va="bottom", fontsize=10)
    ax.set_title("Average Units Sold: Promotion vs No Promotion", fontsize=13, fontweight="bold")
    ax.set_ylabel("Avg Units Sold")
    save_fig("05_promotion_impact")

    print(f"  Monthly demand range : "
          f"{monthly['Units_Sold'].min():,.0f} – {monthly['Units_Sold'].max():,.0f}")
    promo_lift = (promo.loc[promo["Promotion_Flag"]==1,"Units_Sold"].values[0] /
                  promo.loc[promo["Promotion_Flag"]==0,"Units_Sold"].values[0] - 1) * 100
    print(f"  Promotion demand lift: {promo_lift:.1f}%")
    print(f"  Top SKU by demand    : {sku_demand.idxmax()} ({sku_demand.max():,.0f} units)")


# ─────────────────────────────────────────────
# 7. EDA – INVENTORY
# ─────────────────────────────────────────────
def eda_inventory(df: pd.DataFrame):
    section("EDA – INVENTORY ANALYSIS")

    # Average inventory by SKU
    sku_inv = df.groupby("SKU_ID")["Inventory_Level"].mean().sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(14, 5))
    sku_inv.plot(kind="bar", ax=ax, color="#0ea5e9", edgecolor="white")
    ax.set_title("Average Inventory Level by SKU", fontsize=13, fontweight="bold")
    ax.set_xlabel("SKU"); ax.set_ylabel("Avg Inventory Level")
    ax.tick_params(axis="x", rotation=90)
    save_fig("06_sku_avg_inventory")

    # Inventory vs Reorder Point (sample: top 10 by avg inventory gap)
    sku_agg = df.groupby("SKU_ID").agg(
        avg_inv=("Inventory_Level","mean"),
        avg_rop=("Reorder_Point","mean")
    ).reset_index()
    sku_agg = sku_agg.nlargest(15, "avg_inv")

    fig, ax = plt.subplots(figsize=(12, 5))
    x = range(len(sku_agg))
    ax.bar([i-0.2 for i in x], sku_agg["avg_inv"], width=0.4, label="Avg Inventory", color="#3b82f6")
    ax.bar([i+0.2 for i in x], sku_agg["avg_rop"], width=0.4, label="Avg Reorder Point", color="#f59e0b")
    ax.set_xticks(list(x)); ax.set_xticklabels(sku_agg["SKU_ID"], rotation=45, ha="right")
    ax.set_title("Average Inventory vs Reorder Point (Top 15 SKUs)", fontsize=13, fontweight="bold")
    ax.set_ylabel("Units"); ax.legend()
    save_fig("07_inventory_vs_reorder")

    # Monthly inventory trend
    monthly_inv = df.groupby("Month")["Inventory_Level"].mean().reset_index()
    monthly_inv["Month_str"] = monthly_inv["Month"].astype(str)
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(monthly_inv["Month_str"], monthly_inv["Inventory_Level"],
            marker="o", color="#10b981", linewidth=2)
    ax.set_title("Average Monthly Inventory Level Trend", fontsize=13, fontweight="bold")
    ax.set_xlabel("Month"); ax.set_ylabel("Avg Inventory Level")
    ax.tick_params(axis="x", rotation=45)
    save_fig("08_monthly_inventory_trend")

    print(f"  Overall avg inventory : {df['Inventory_Level'].mean():.1f}")
    print(f"  SKUs below reorder pt : {(df.groupby('SKU_ID')['Stockout_Proxy'].mean() > 0.1).sum()}")


# ─────────────────────────────────────────────
# 8. EDA – STOCKOUT ANALYSIS
# ─────────────────────────────────────────────
def eda_stockout(df: pd.DataFrame):
    section("EDA – STOCKOUT ANALYSIS (Proxy: Inventory < Reorder Point)")

    # Stockout events by SKU
    sku_so = df.groupby("SKU_ID")["Stockout_Proxy"].sum().sort_values(ascending=False).head(15)
    fig, ax = plt.subplots(figsize=(12, 5))
    sku_so.plot(kind="bar", ax=ax, color="#ef4444", edgecolor="white")
    ax.set_title("Stockout Events by SKU (Top 15)", fontsize=13, fontweight="bold")
    ax.set_xlabel("SKU"); ax.set_ylabel("Stockout Days")
    ax.tick_params(axis="x", rotation=45)
    save_fig("09_stockout_by_sku")

    # Stockout events by warehouse
    wh_so = df.groupby("Warehouse_ID")["Stockout_Proxy"].sum().sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(7, 4))
    wh_so.plot(kind="bar", ax=ax, color="#f97316", edgecolor="white")
    ax.set_title("Stockout Events by Warehouse", fontsize=13, fontweight="bold")
    ax.set_xlabel("Warehouse"); ax.set_ylabel("Stockout Days")
    ax.tick_params(axis="x", rotation=0)
    save_fig("10_stockout_by_warehouse")

    # Monthly stockout trend
    monthly_so = df.groupby("Month")["Stockout_Proxy"].sum().reset_index()
    monthly_so["Month_str"] = monthly_so["Month"].astype(str)
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.bar(monthly_so["Month_str"], monthly_so["Stockout_Proxy"], color="#dc2626", edgecolor="white")
    ax.set_title("Monthly Stockout Events (Proxy)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Month"); ax.set_ylabel("Stockout Days")
    ax.tick_params(axis="x", rotation=45)
    save_fig("11_monthly_stockout")

    print(f"  Total stockout events (proxy) : {df['Stockout_Proxy'].sum():,}")
    print(f"  Overall stockout rate         : {df['Stockout_Proxy'].mean()*100:.2f}%")
    print(f"  Highest stockout SKU          : {sku_so.idxmax()} ({sku_so.max():,.0f} days)")


# ─────────────────────────────────────────────
# 9. EDA – REVENUE & PROFITABILITY
# ─────────────────────────────────────────────
def eda_revenue(df: pd.DataFrame):
    section("EDA – REVENUE & PROFITABILITY")

    # Revenue by SKU
    sku_rev = df.groupby("SKU_ID")["Revenue"].sum().nlargest(10)
    fig, ax = plt.subplots(figsize=(10, 4))
    sku_rev.sort_values().plot(kind="barh", ax=ax, color="#8b5cf6")
    ax.set_title("Top 10 SKUs by Revenue", fontsize=13, fontweight="bold")
    ax.set_xlabel("Revenue (₹)"); ax.set_ylabel("SKU")
    save_fig("12_top10_sku_revenue")

    # Monthly revenue & profit
    monthly_fin = df.groupby("Month").agg(
        Revenue=("Revenue","sum"), Profit=("Gross_Profit","sum")
    ).reset_index()
    monthly_fin["Month_str"] = monthly_fin["Month"].astype(str)

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.bar(monthly_fin["Month_str"], monthly_fin["Revenue"], label="Revenue", color="#3b82f6", alpha=0.8)
    ax.bar(monthly_fin["Month_str"], monthly_fin["Profit"],  label="Profit",  color="#10b981", alpha=0.9)
    ax.set_title("Monthly Revenue vs Gross Profit", fontsize=13, fontweight="bold")
    ax.set_xlabel("Month"); ax.set_ylabel("Amount (₹)")
    ax.legend(); ax.tick_params(axis="x", rotation=45)
    save_fig("13_monthly_revenue_profit")

    print(f"  Total Revenue    : ₹{df['Revenue'].sum():,.2f}")
    print(f"  Total Profit     : ₹{df['Gross_Profit'].sum():,.2f}")
    print(f"  Profit Margin    : {df['Gross_Profit'].sum()/df['Revenue'].sum()*100:.2f}%")
    print(f"  Revenue top SKU  : {sku_rev.idxmax()}")


# ─────────────────────────────────────────────
# 10. WAREHOUSE ANALYSIS
# ─────────────────────────────────────────────
def warehouse_analysis(df: pd.DataFrame):
    section("WAREHOUSE ANALYSIS")

    wh_agg = df.groupby("Warehouse_ID").agg(
        Total_Units_Sold   = ("Units_Sold",              "sum"),
        Avg_Inventory      = ("Inventory_Level",          "mean"),
        Total_Order_Qty    = ("Order_Quantity",           "sum"),
        Avg_Lead_Time      = ("Supplier_Lead_Time_Days",  "mean"),
        Stockout_Events    = ("Stockout_Proxy",           "sum"),
        Total_Revenue      = ("Revenue",                  "sum"),
        Total_Profit       = ("Gross_Profit",             "sum"),
    ).reset_index()
    wh_agg["Stockout_Rate"] = (wh_agg["Stockout_Events"] /
                               df.groupby("Warehouse_ID").size().values * 100)
    print(wh_agg.to_string(index=False))
    wh_agg.to_csv(RES_DIR / "warehouse_performance.csv", index=False)

    # Bar chart
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    cols = [("Total_Units_Sold","#3b82f6","Units Sold"),
            ("Avg_Inventory",   "#10b981","Avg Inventory"),
            ("Avg_Lead_Time",   "#f59e0b","Avg Lead Time (Days)"),
            ("Stockout_Events", "#ef4444","Stockout Events")]
    for ax, (col, clr, lbl) in zip(axes.flat, cols):
        ax.bar(wh_agg["Warehouse_ID"], wh_agg[col], color=clr, edgecolor="white")
        ax.set_title(lbl, fontweight="bold"); ax.set_ylabel(lbl)
        ax.set_xlabel("Warehouse")
    fig.suptitle("Warehouse Performance Dashboard", fontsize=14, fontweight="bold")
    save_fig("14_warehouse_performance")

    return wh_agg


# ─────────────────────────────────────────────
# 11. SUPPLIER ANALYSIS
# ─────────────────────────────────────────────
def supplier_analysis(df: pd.DataFrame):
    section("SUPPLIER ANALYSIS")

    sup_agg = df.groupby("Supplier_ID").agg(
        SKUs_Supplied      = ("SKU_ID",                  "nunique"),
        Total_Units_Sold   = ("Units_Sold",              "sum"),
        Total_Order_Qty    = ("Order_Quantity",           "sum"),
        Avg_Lead_Time      = ("Supplier_Lead_Time_Days",  "mean"),
        Stockout_Events    = ("Stockout_Proxy",           "sum"),
        Total_Revenue      = ("Revenue",                  "sum"),
    ).reset_index()
    sup_agg["Stockout_Rate"] = (sup_agg["Stockout_Events"] /
                                df.groupby("Supplier_ID").size().values * 100)
    print(sup_agg.to_string(index=False))
    sup_agg.to_csv(RES_DIR / "supplier_performance.csv", index=False)

    # Supplier lead time comparison
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    sup_agg_sorted = sup_agg.sort_values("Avg_Lead_Time")
    axes[0].barh(sup_agg_sorted["Supplier_ID"], sup_agg_sorted["Avg_Lead_Time"],
                 color="#6366f1", edgecolor="white")
    axes[0].set_title("Average Lead Time by Supplier", fontweight="bold")
    axes[0].set_xlabel("Days")

    sup_agg_sorted2 = sup_agg.sort_values("Total_Order_Qty", ascending=False)
    axes[1].bar(sup_agg_sorted2["Supplier_ID"], sup_agg_sorted2["Total_Order_Qty"],
                color="#f59e0b", edgecolor="white")
    axes[1].set_title("Total Order Quantity by Supplier", fontweight="bold")
    axes[1].set_ylabel("Units Ordered")
    axes[1].tick_params(axis="x", rotation=45)
    fig.suptitle("Supplier Performance Analysis", fontsize=14, fontweight="bold")
    save_fig("15_supplier_analysis")

    fastest = sup_agg.loc[sup_agg["Avg_Lead_Time"].idxmin(), "Supplier_ID"]
    slowest = sup_agg.loc[sup_agg["Avg_Lead_Time"].idxmax(), "Supplier_ID"]
    print(f"  Fastest supplier : {fastest} ({sup_agg['Avg_Lead_Time'].min():.1f} days)")
    print(f"  Slowest supplier : {slowest} ({sup_agg['Avg_Lead_Time'].max():.1f} days)")

    return sup_agg


# ─────────────────────────────────────────────
# 12. INVENTORY OPTIMIZATION
# ─────────────────────────────────────────────
def inventory_optimization(df: pd.DataFrame) -> pd.DataFrame:
    section("INVENTORY OPTIMIZATION")
    print("  Calculating Safety Stock, Reorder Point, EOQ, and Risk Classification…")

    # Per-SKU aggregations needed for formulas
    sku_agg = df.groupby("SKU_ID").agg(
        avg_demand_daily = ("Units_Sold",              "mean"),
        std_demand_daily = ("Units_Sold",              "std"),
        avg_lead_time    = ("Supplier_Lead_Time_Days", "mean"),
        std_lead_time    = ("Supplier_Lead_Time_Days", "std"),
        avg_inventory    = ("Inventory_Level",         "mean"),
        avg_reorder_pt   = ("Reorder_Point",           "mean"),
        total_demand     = ("Units_Sold",              "sum"),
        avg_unit_cost    = ("Unit_Cost",               "mean"),
        avg_order_qty    = ("Order_Quantity",          "mean"),
        stockout_events  = ("Stockout_Proxy",          "sum"),
        total_records    = ("Units_Sold",              "count"),
    ).reset_index()

    # Safety Stock = Z * sqrt(LT * σ_d² + d² * σ_LT²)
    # Z = 1.645 (95 % service level)
    Z = 1.645
    sku_agg["Safety_Stock"] = (
        Z * np.sqrt(
            sku_agg["avg_lead_time"] * sku_agg["std_demand_daily"]**2
            + sku_agg["avg_demand_daily"]**2 * sku_agg["std_lead_time"]**2
        )
    ).round(1)

    # Reorder Point (calculated) = avg_demand * avg_lead_time + Safety_Stock
    sku_agg["Reorder_Point_Calc"] = (
        sku_agg["avg_demand_daily"] * sku_agg["avg_lead_time"] + sku_agg["Safety_Stock"]
    ).round(1)

    # EOQ = sqrt(2 * D * S / H)
    # Assumptions: S (ordering cost) = ₹50 per order, H (holding cost) = 20% of unit cost per year
    S = 50                  # ordering cost per order (assumption)
    HOLDING_PCT = 0.20      # 20% of unit cost per year (assumption)
    annual_demand = sku_agg["avg_demand_daily"] * 365
    holding_cost  = sku_agg["avg_unit_cost"] * HOLDING_PCT
    sku_agg["EOQ"] = np.sqrt(2 * annual_demand * S / holding_cost).round(1)
    print("  EOQ Assumptions: Ordering cost = ₹50/order, Holding cost = 20% of unit cost/year")

    # Inventory Risk Classification
    def classify_risk(row):
        if row["avg_inventory"] < row["Reorder_Point_Calc"]:
            return "High Risk"
        elif row["avg_inventory"] < row["Reorder_Point_Calc"] * 1.3:
            return "Medium Risk"
        else:
            return "Low Risk"

    sku_agg["Inventory_Risk"] = sku_agg.apply(classify_risk, axis=1)

    risk_counts = sku_agg["Inventory_Risk"].value_counts()
    print(f"\n  Inventory Risk Distribution:\n{risk_counts.to_string()}")
    sku_agg.to_csv(RES_DIR / "inventory_optimization.csv", index=False)

    # Visualization – inventory risk pie
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    colors = {"Low Risk": "#10b981", "Medium Risk": "#f59e0b", "High Risk": "#ef4444"}
    axes[0].pie(
        risk_counts.values,
        labels=risk_counts.index,
        autopct="%1.1f%%",
        colors=[colors.get(l, "#94a3b8") for l in risk_counts.index],
        startangle=90
    )
    axes[0].set_title("Inventory Risk Distribution by SKU", fontweight="bold")

    # Safety stock vs reorder point top 20
    top20 = sku_agg.nlargest(20, "avg_inventory")
    axes[1].bar(top20["SKU_ID"], top20["Safety_Stock"], label="Safety Stock", color="#3b82f6")
    axes[1].bar(top20["SKU_ID"], top20["avg_inventory"], label="Avg Inventory",
                color="#10b981", alpha=0.5)
    axes[1].set_title("Safety Stock vs Avg Inventory (Top 20 SKUs)", fontweight="bold")
    axes[1].set_xlabel("SKU"); axes[1].set_ylabel("Units")
    axes[1].tick_params(axis="x", rotation=90)
    axes[1].legend()
    fig.suptitle("Inventory Optimization Analysis", fontsize=14, fontweight="bold")
    save_fig("16_inventory_optimization")

    # EOQ chart
    fig, ax = plt.subplots(figsize=(14, 5))
    sku_eoq = sku_agg.sort_values("EOQ", ascending=False).head(20)
    ax.bar(sku_eoq["SKU_ID"], sku_eoq["EOQ"], color="#8b5cf6", edgecolor="white")
    ax.set_title("Economic Order Quantity (EOQ) by SKU (Top 20)", fontsize=13, fontweight="bold")
    ax.set_xlabel("SKU"); ax.set_ylabel("EOQ (Units)")
    ax.tick_params(axis="x", rotation=90)
    save_fig("17_eoq_by_sku")

    return sku_agg


# ─────────────────────────────────────────────
# 13. FEATURE ENGINEERING FOR ML
# ─────────────────────────────────────────────
def feature_engineering(df: pd.DataFrame) -> pd.DataFrame:
    section("FEATURE ENGINEERING")

    # Encode categorical variables
    le = LabelEncoder()
    df["SKU_enc"]       = le.fit_transform(df["SKU_ID"])
    df["WH_enc"]        = le.fit_transform(df["Warehouse_ID"])
    df["Supplier_enc"]  = le.fit_transform(df["Supplier_ID"])
    df["Region_enc"]    = le.fit_transform(df["Region"])
    df["DayOfYear"]     = df["Date"].dt.dayofyear
    df["DayOfWeek_enc"] = df["Date"].dt.dayofweek

    # Lag features for time-series context
    df = df.sort_values(["SKU_ID", "Warehouse_ID", "Date"]).reset_index(drop=True)
    for lag in [1, 7, 14]:
        df[f"Demand_Lag_{lag}"] = (
            df.groupby(["SKU_ID", "Warehouse_ID"])["Units_Sold"]
              .shift(lag)
        )

    # Rolling mean
    df["Rolling_Mean_7"] = (
        df.groupby(["SKU_ID", "Warehouse_ID"])["Units_Sold"]
          .transform(lambda x: x.shift(1).rolling(7, min_periods=1).mean())
    )

    print("  Features added: SKU_enc, WH_enc, Supplier_enc, Region_enc,")
    print("                  DayOfYear, DayOfWeek_enc, Demand_Lag_1/7/14, Rolling_Mean_7")
    return df


# ─────────────────────────────────────────────
# 14. DEMAND FORECASTING (ML)
# ─────────────────────────────────────────────
def demand_forecasting(df: pd.DataFrame) -> dict:
    section("AI / ML – DEMAND FORECASTING")

    feature_cols = [
        "SKU_enc", "WH_enc", "Supplier_enc", "Region_enc",
        "DayOfYear", "DayOfWeek_enc", "Week",
        "Inventory_Level", "Supplier_Lead_Time_Days",
        "Reorder_Point", "Unit_Cost", "Unit_Price",
        "Promotion_Flag",
        "Demand_Lag_1", "Demand_Lag_7", "Demand_Lag_14",
        "Rolling_Mean_7"
    ]
    target_col = "Units_Sold"

    # Drop rows with NaN lags (first few per group)
    df_ml = df.dropna(subset=feature_cols).copy()
    print(f"  ML dataset size : {len(df_ml):,} rows (after dropping lag NaN rows)")

    X = df_ml[feature_cols].values
    y = df_ml[target_col].values

    # Chronological split (80/20) – no data leakage
    split_idx = int(len(df_ml) * 0.80)
    X_train, X_test = X[:split_idx], X[split_idx:]
    y_train, y_test = y[:split_idx], y[split_idx:]
    print(f"  Train size : {len(X_train):,}  |  Test size : {len(X_test):,}  (chronological split)")

    models = {
        "Linear Regression"     : LinearRegression(),
        "Random Forest"         : RandomForestRegressor(n_estimators=100, random_state=RANDOM_STATE, n_jobs=-1),
        "Gradient Boosting"     : GradientBoostingRegressor(n_estimators=100, random_state=RANDOM_STATE),
    }

    results = {}
    best_model_name = None
    best_rmse = float("inf")

    for name, model in models.items():
        print(f"\n  Training: {name} …", end=" ", flush=True)
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        y_pred = np.clip(y_pred, 0, None)  # demand cannot be negative

        mae  = mean_absolute_error(y_test, y_pred)
        mse  = mean_squared_error(y_test, y_pred)
        rmse = math.sqrt(mse)
        r2   = r2_score(y_test, y_pred)
        mape = np.mean(np.abs((y_test - y_pred) / np.where(y_test == 0, 1, y_test))) * 100

        results[name] = {
            "model": model, "y_pred": y_pred,
            "MAE": mae, "MSE": mse, "RMSE": rmse, "R2": r2, "MAPE": mape
        }
        print(f"MAE={mae:.2f}  RMSE={rmse:.2f}  R²={r2:.4f}  MAPE={mape:.1f}%")

        if rmse < best_rmse:
            best_rmse = rmse
            best_model_name = name

    print(f"\n  Best Model : {best_model_name} (RMSE={best_rmse:.2f})")

    # Save best model
    best_model = results[best_model_name]["model"]
    model_path = MODEL_DIR / "best_demand_model.pkl"
    with open(model_path, "wb") as f:
        pickle.dump(best_model, f)
    print(f"  Model saved → {model_path.relative_to(BASE_DIR)}")

    # Visualization – Actual vs Predicted (best model, first 200 test points)
    y_pred_best = results[best_model_name]["y_pred"]
    n_show = min(200, len(y_test))
    fig, ax = plt.subplots(figsize=(14, 5))
    ax.plot(range(n_show), y_test[:n_show],  color="#3b82f6", linewidth=1.2, label="Actual")
    ax.plot(range(n_show), y_pred_best[:n_show], color="#ef4444", linewidth=1.2,
            linestyle="--", label=f"Predicted ({best_model_name})")
    ax.set_title(f"Actual vs Predicted Demand – {best_model_name} (First {n_show} Test Points)",
                 fontsize=13, fontweight="bold")
    ax.set_xlabel("Test Sample Index"); ax.set_ylabel("Units Sold")
    ax.legend()
    save_fig("18_actual_vs_predicted")

    # Model comparison bar chart
    model_names = list(results.keys())
    rmse_vals   = [results[n]["RMSE"] for n in model_names]
    r2_vals     = [results[n]["R2"]   for n in model_names]

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].bar(model_names, rmse_vals, color=["#3b82f6","#10b981","#f59e0b"], edgecolor="white")
    axes[0].set_title("Model Comparison – RMSE (lower is better)", fontweight="bold")
    axes[0].set_ylabel("RMSE"); axes[0].tick_params(axis="x", rotation=15)

    axes[1].bar(model_names, r2_vals, color=["#3b82f6","#10b981","#f59e0b"], edgecolor="white")
    axes[1].set_title("Model Comparison – R² Score (higher is better)", fontweight="bold")
    axes[1].set_ylabel("R²"); axes[1].tick_params(axis="x", rotation=15)
    fig.suptitle("ML Model Evaluation", fontsize=14, fontweight="bold")
    save_fig("19_model_comparison")

    # Feature importance (Random Forest)
    rf_model = results["Random Forest"]["model"]
    importances = pd.Series(rf_model.feature_importances_, index=feature_cols).nlargest(10)
    fig, ax = plt.subplots(figsize=(8, 5))
    importances.sort_values().plot(kind="barh", ax=ax, color="#6366f1")
    ax.set_title("Top 10 Feature Importances – Random Forest", fontsize=13, fontweight="bold")
    ax.set_xlabel("Importance")
    save_fig("20_feature_importance")

    # Save metrics
    metrics_df = pd.DataFrame([
        {"Model": n, "MAE": v["MAE"], "RMSE": v["RMSE"], "R2": v["R2"], "MAPE": v["MAPE"]}
        for n, v in results.items()
    ])
    metrics_df.to_csv(RES_DIR / "model_metrics.csv", index=False)

    return {
        "results"        : results,
        "best_model_name": best_model_name,
        "y_test"         : y_test,
        "df_ml"          : df_ml,
        "feature_cols"   : feature_cols,
        "split_idx"      : split_idx
    }


# ─────────────────────────────────────────────
# 15. DEMAND FORECAST HORIZON
# ─────────────────────────────────────────────
def forecast_horizon(df: pd.DataFrame, ml_results: dict):
    section("DEMAND FORECAST HORIZON VISUALIZATION")
    # Aggregate daily actual vs forecast already in data
    daily = df.groupby("Date").agg(
        Actual_Demand=("Units_Sold","sum"),
        Forecast_Demand=("Demand_Forecast","sum")
    ).reset_index()

    fig, ax = plt.subplots(figsize=(14, 5))
    ax.plot(daily["Date"], daily["Actual_Demand"],   color="#3b82f6", linewidth=1.0, label="Actual Demand")
    ax.plot(daily["Date"], daily["Forecast_Demand"], color="#f59e0b", linewidth=1.0,
            linestyle="--", label="Dataset Forecast (Demand_Forecast column)")
    ax.set_title("Daily Actual vs Dataset Forecast Demand", fontsize=13, fontweight="bold")
    ax.set_xlabel("Date"); ax.set_ylabel("Total Units")
    ax.legend(); ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
    save_fig("21_actual_vs_dataset_forecast")

    mae_forecast  = mean_absolute_error(daily["Actual_Demand"], daily["Forecast_Demand"])
    rmse_forecast = math.sqrt(mean_squared_error(daily["Actual_Demand"], daily["Forecast_Demand"]))
    print(f"  Dataset forecast column – MAE={mae_forecast:.2f}  RMSE={rmse_forecast:.2f}")
    print("  (This is the Demand_Forecast column provided in the raw dataset)")


# ─────────────────────────────────────────────
# 16. BUSINESS RECOMMENDATIONS
# ─────────────────────────────────────────────
def generate_recommendations(df: pd.DataFrame, wh_agg, sup_agg, inv_opt: pd.DataFrame,
                              ml_results: dict, stats: dict) -> list:
    section("BUSINESS RECOMMENDATIONS")

    recs = []

    # Stockout recommendation
    so_rate = stats["stockout_rate"] * 100
    recs.append(f"1. INVENTORY RISK: {so_rate:.1f}% of inventory records fall below the reorder "
                f"point. Immediate replenishment action is recommended for "
                f"{inv_opt[inv_opt['Inventory_Risk']=='High Risk'].shape[0]} high-risk SKUs.")

    # Best warehouse
    best_wh = wh_agg.loc[wh_agg["Stockout_Events"].idxmin(), "Warehouse_ID"]
    worst_wh = wh_agg.loc[wh_agg["Stockout_Events"].idxmax(), "Warehouse_ID"]
    recs.append(f"2. WAREHOUSE OPERATIONS: {best_wh} has the fewest stockout events and should "
                f"serve as a benchmark. {worst_wh} requires operational review to reduce "
                f"stockout frequency.")

    # Supplier recommendation
    fastest = sup_agg.loc[sup_agg["Avg_Lead_Time"].idxmin(), "Supplier_ID"]
    slowest = sup_agg.loc[sup_agg["Avg_Lead_Time"].idxmax(), "Supplier_ID"]
    lead_diff = sup_agg["Avg_Lead_Time"].max() - sup_agg["Avg_Lead_Time"].min()
    recs.append(f"3. SUPPLIER STRATEGY: Lead time variance across suppliers is {lead_diff:.1f} days. "
                f"Prioritise orders through {fastest} (fastest, "
                f"{sup_agg['Avg_Lead_Time'].min():.1f} days) and negotiate improvement "
                f"with {slowest} ({sup_agg['Avg_Lead_Time'].max():.1f} days).")

    # Promotion recommendation
    promo_avg    = df[df["Promotion_Flag"]==1]["Units_Sold"].mean()
    no_promo_avg = df[df["Promotion_Flag"]==0]["Units_Sold"].mean()
    lift = (promo_avg / no_promo_avg - 1) * 100
    recs.append(f"4. PROMOTIONS: Promotional periods drive {lift:.1f}% higher average daily sales "
                f"(avg {promo_avg:.1f} vs {no_promo_avg:.1f} without promotion). "
                f"Scale inventory pre-promotion to prevent stockouts.")

    # ML model recommendation
    best_name = ml_results["best_model_name"]
    best_r2   = ml_results["results"][best_name]["R2"]
    best_rmse = ml_results["results"][best_name]["RMSE"]
    recs.append(f"5. AI DEMAND FORECASTING: The {best_name} model achieves R²={best_r2:.4f} "
                f"and RMSE={best_rmse:.2f} units on unseen test data. "
                f"Integrate this model into procurement planning for more accurate ordering.")

    # EOQ recommendation
    avg_eoq = inv_opt["EOQ"].mean()
    recs.append(f"6. ORDER QUANTITY OPTIMIZATION: The calculated average EOQ across SKUs is "
                f"{avg_eoq:.0f} units. Compare against actual order quantities and adjust "
                f"procurement plans to minimise holding and ordering costs.")

    # Safety stock recommendation
    avg_ss = inv_opt["Safety_Stock"].mean()
    recs.append(f"7. SAFETY STOCK: Average recommended safety stock is {avg_ss:.0f} units per SKU "
                f"at a 95% service level. SKUs with safety stock below current inventory gaps "
                f"should be replenished immediately.")

    for rec in recs:
        print(f"\n  {rec}")

    # Save to file
    with open(RES_DIR / "recommendations.txt", "w") as f:
        f.write("SUPPLY CHAIN OPTIMIZATION – BUSINESS RECOMMENDATIONS\n")
        f.write("=" * 60 + "\n\n")
        for rec in recs:
            f.write(rec + "\n\n")

    return recs


# ─────────────────────────────────────────────
# 17. CORRELATION HEATMAP
# ─────────────────────────────────────────────
def correlation_heatmap(df: pd.DataFrame):
    section("CORRELATION ANALYSIS")
    num_cols = ["Units_Sold","Inventory_Level","Supplier_Lead_Time_Days","Reorder_Point",
                "Order_Quantity","Unit_Cost","Unit_Price","Promotion_Flag","Demand_Forecast"]
    corr = df[num_cols].corr()
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdYlGn", center=0,
                linewidths=0.5, ax=ax, annot_kws={"size": 8})
    ax.set_title("Correlation Matrix – Numerical Features", fontsize=13, fontweight="bold")
    save_fig("22_correlation_heatmap")
    print("  Top correlations with Units_Sold:")
    top = corr["Units_Sold"].drop("Units_Sold").abs().nlargest(5)
    print(top.to_string())


# ─────────────────────────────────────────────
# 18. MISSING-VALUE CHART
# ─────────────────────────────────────────────
def missing_value_chart(df_raw: pd.DataFrame):
    mv = df_raw.isnull().sum()
    mv = mv[mv > 0]
    if mv.empty:
        fig, ax = plt.subplots(figsize=(6, 3))
        ax.text(0.5, 0.5, "No Missing Values Found\nDataset is Complete ✓",
                ha="center", va="center", fontsize=14, color="#10b981",
                transform=ax.transAxes)
        ax.set_axis_off()
        ax.set_title("Missing Value Analysis", fontweight="bold")
    else:
        fig, ax = plt.subplots(figsize=(10, 4))
        mv.plot(kind="bar", ax=ax, color="#ef4444")
        ax.set_title("Missing Values per Column")
    save_fig("00_missing_values")


# ─────────────────────────────────────────────
# 19. MAIN EXECUTION
# ─────────────────────────────────────────────
def main():
    print("\n" + "="*70)
    print("  SUPPLY CHAIN OPTIMIZATION – DATA ANALYTICS & AI PROJECT")
    print("  Author: Faheema MZ  |  BCA – Data Analytics with AI")
    print("="*70)

    # Step 1 – Load
    df_raw = load_dataset()

    # Step 2 – Validate
    validate_schema(df_raw)

    # Step 3 – Missing value chart (before preprocessing)
    missing_value_chart(df_raw)

    # Step 4 – Preprocess
    df = preprocess(df_raw)

    # Step 5 – Basic statistics
    stats = basic_statistics(df)

    # Step 6 – EDA
    eda_demand(df)
    eda_inventory(df)
    eda_stockout(df)
    eda_revenue(df)
    correlation_heatmap(df)

    # Step 7 – Warehouse & Supplier
    wh_agg  = warehouse_analysis(df)
    sup_agg = supplier_analysis(df)

    # Step 8 – Inventory optimization
    inv_opt = inventory_optimization(df)

    # Step 9 – Feature engineering
    df = feature_engineering(df)

    # Step 10 – ML forecasting
    ml_results = demand_forecasting(df)

    # Step 11 – Forecast horizon visualization
    forecast_horizon(df, ml_results)

    # Step 12 – Recommendations
    recs = generate_recommendations(df, wh_agg, sup_agg, inv_opt, ml_results, stats)

    # Final summary
    section("PROJECT EXECUTION COMPLETE")
    print(f"  Figures saved  : {FIG_DIR.relative_to(BASE_DIR)}/  ({len(list(FIG_DIR.glob('*.png')))} files)")
    print(f"  Results saved  : {RES_DIR.relative_to(BASE_DIR)}/")
    print(f"  Model saved    : {MODEL_DIR.relative_to(BASE_DIR)}/best_demand_model.pkl")
    print(f"\n  To launch the interactive dashboard, run:")
    print(f"      python -m streamlit run app.py")
    print(f"\n  Key Results:")
    print(f"    Total Records   : {stats['total_rows']:,}")
    print(f"    Total Revenue   : ₹{stats['total_revenue']:,.2f}")
    print(f"    Total Profit    : ₹{stats['total_profit']:,.2f}")
    print(f"    Profit Margin   : {stats['avg_profit_margin']*100:.2f}%")
    print(f"    Stockout Rate   : {stats['stockout_rate']*100:.2f}%")
    best = ml_results["best_model_name"]
    print(f"    Best ML Model   : {best} (R²={ml_results['results'][best]['R2']:.4f}, "
          f"RMSE={ml_results['results'][best]['RMSE']:.2f})")


if __name__ == "__main__":
    main()
