# Supply Chain Optimization Using Data Analytics and AI

🔗 **Live dashboard:** https://faheema-supply-chain.streamlit.app

**Author:** Faheema MZ  
**Title:** BCA – Data Analytics with Artificial Intelligence  

---

## Project Description

This project applies end-to-end data analytics and machine learning to a synthetic supply chain dataset (generated for academic use) covering **50 SKUs**, **5 warehouses**, **10 suppliers**, and **4 regions** across the full calendar year 2024 (91,250 records).

Key objectives:
- Analyse demand patterns, inventory levels, and stockout events
- Identify top-performing warehouses and suppliers
- Compute Safety Stock, Reorder Points, and Economic Order Quantities (EOQ)
- Train and compare three ML models (Linear Regression, Random Forest, Gradient Boosting) for demand forecasting
- Deliver business recommendations to reduce stockouts and optimise procurement
- Present all findings through an interactive Streamlit dashboard

---

## Screenshots

![Overview](screenshots/overview.png)
![Demand Analysis](screenshots/demand.png)
![Inventory and Stockout](screenshots/inventory.png)
![AI Forecasting](screenshots/forecasting.png)

---

## Dataset

| Attribute | Value |
|-----------|-------|
| **File**  | `data/supply_chain_dataset1.csv` |
| **Rows**  | 91,250 |
| **Columns** | 15 (Date, SKU, Warehouse, Supplier, Region, Units_Sold, Inventory_Level, Lead_Time, Reorder_Point, Order_Qty, Unit_Cost, Unit_Price, Promotion_Flag, Stockout_Flag, Demand_Forecast) |
| **Date Range** | 2024-01-01 to 2024-12-30 |
| **Source** | Synthetic dataset generated for academic use |

---

## Key Results

| Metric | Value |
|--------|-------|
| Total Revenue | ₹33,426,337.22 |
| Gross Profit | ₹11,088,201.23 |
| Profit Margin | 33.17% |
| Stockout Rate | 5.25% |
| Promotion Demand Lift | +27.7% |
| Best ML Model | Gradient Boosting (R²=0.6888, RMSE=5.11) |
| Avg Safety Stock | 119 units/SKU |
| Avg EOQ | 554 units |

---

## Technologies Used

| Category | Libraries / Tools |
|----------|------------------|
| Language | Python 3.10+ |
| Data Wrangling | pandas, numpy |
| Visualisation | matplotlib, seaborn |
| Machine Learning | scikit-learn (LinearRegression, RandomForestRegressor, GradientBoostingRegressor) |
| Dashboard | Streamlit |
| IDE / Notebook | Jupyter Notebook |
| Report | Microsoft Word (.docx) |

---

## Project Structure

```
FaheemaMZ_supply_chain_optimization/
├── data/
│   └── supply_chain_dataset1.csv          # Raw dataset
├── outputs/
│   ├── figures/                           # 23 chart PNGs
│   └── results/                           # CSV exports + recommendations
├── models/
│   └── trained_models/
│       └── best_demand_model.pkl          # Saved Gradient Boosting model
├── screenshots/                           # Dashboard screenshots used in this README
├── FaheemaMZ_SupplyChainOptimization.py   # Main analysis script
├── FaheemaMZ_SupplyChainOptimization.ipynb # Jupyter Notebook version
├── app.py                                 # Streamlit interactive dashboard
├── requirements.txt                       # Python dependencies
├── README.md                              # This file
└── FaheemaMZ_ProjectReport.docx           # Full project report
```

---

## Setup & Run Instructions

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Run the full analysis script

```bash
python FaheemaMZ_SupplyChainOptimization.py
```

This will:
- Load and validate the dataset
- Perform EDA (demand, inventory, stockout, revenue)
- Run warehouse and supplier analysis
- Compute EOQ, Safety Stock, and Reorder Points
- Train and evaluate 3 ML models
- Save 23 charts to `outputs/figures/`
- Save result CSVs to `outputs/results/`
- Save the best model to `models/trained_models/`

### 3. Launch the interactive dashboard

```bash
streamlit run app.py
```

Open your browser at `http://localhost:8501`

### 4. Run the Jupyter Notebook

```bash
jupyter notebook FaheemaMZ_SupplyChainOptimization.ipynb
```

Run all cells (Kernel → Restart & Run All).

---

## Dashboard Features

| Page | Description |
|------|-------------|
| 📊 Overview | KPI cards, monthly revenue, regional pie, demand trend |
| 📈 Demand Analysis | Monthly/daily demand, top SKUs, day-of-week pattern |
| 🏪 Inventory & Stockout | Stockout events, EOQ table, safety stock |
| 💰 Revenue & Profit | Revenue breakdown by SKU, region, and month |
| 🏭 Warehouse & Supplier | Performance tables and lead-time comparisons |
| 🤖 AI Forecasting | Model metrics, actual vs predicted, live prediction demo |
| 💡 Recommendations | 7 data-driven business recommendations |

All pages include **sidebar filters** by Region, Warehouse, SKU, and Date Range.

---

## Business Recommendations Summary

1. **Inventory Risk** – 5.2% of records are below the reorder point; immediate action needed
2. **Warehouse Benchmark** – WH_4 has the lowest stockout rate; use as operational model
3. **Supplier Strategy** – Prioritise SUP_5 (fastest: 7.0 days); negotiate with SUP_4 (slowest: 8.6 days)
4. **Promotions** – Promotional periods drive +27.7% sales; pre-stage inventory before campaigns
5. **AI Forecasting** – Gradient Boosting model (R²=0.69) ready for procurement integration
6. **EOQ** – Average EOQ of 554 units should guide order quantity decisions
7. **Safety Stock** – Maintain avg 119 units/SKU at 95% service level

---

## Notes

- The dataset is synthetic, so the figures show the analysis method and not real business performance.
- The saved model was trained with scikit-learn 1.9.1, which is pinned in `requirements.txt` so the model loads correctly.

---

## Contact

**Faheema MZ**  
LinkedIn: https://www.linkedin.com/in/mzfaheema  
GitHub: https://github.com/Faheema-creater  
Email: mzfaheema@gmail.com
