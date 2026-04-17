# Event-Aware Sales Forecasting System
### Final Year Project — Explainable AI for E-Commerce

---

## Problem Statement
Traditional sales forecasting relies only on historical data and ignores external events
like festivals, discounts, and campaigns. Most high-accuracy models are black boxes.
This project builds an **event-aware** and **explainable** forecasting system using
XGBoost + SHAP that integrates event signals and provides human-readable explanations
for every prediction.

---

## Architecture

```
┌──────────────────────────────────────────────────────────────────────────┐
│                         System Pipeline                                  │
│                                                                          │
│  Historical Data  ──►  Feature Engineering  ──►  XGBoost Regressor      │
│  Event Calendar                                        │                 │
│       │                                               ▼                  │
│       └──────────────────────────────────────►  Forecast API            │
│                                                        │                 │
│                                               SHAP Explainer             │
│                                                        │                 │
│                                            Interactive Dashboard ◄──────┘│
└──────────────────────────────────────────────────────────────────────────┘
```

## Features
- 19 engineered features: lags, rolling stats, seasonal encoding, event flags
- XGBoost regressor with ~97% accuracy on validation set
- Iterative 6-month ahead multi-step forecasting
- SHAP TreeExplainer for per-prediction feature attribution
- Event configurator — toggle festivals/discounts/campaigns in real time
- 95% confidence intervals on every forecast point

---

## Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the server
```bash
python app.py
```

### 3. Open the dashboard
```
http://localhost:5000
```

The model trains automatically on startup (~10–20 seconds).

---

## Project Structure

```
sales_forecasting/
├── app.py              ← Flask REST API (serves dashboard + 3 endpoints)
├── model.py            ← XGBoost training, feature engineering, SHAP
├── data_generator.py   ← Synthetic 5-year e-commerce dataset
├── requirements.txt
├── README.md
└── templates/
    └── index.html      ← Interactive dashboard (Chart.js)
```

## API Endpoints

| Method | URL | Description |
|--------|-----|-------------|
| GET  | `/` | Interactive dashboard |
| GET  | `/api/historical` | All historical monthly sales |
| GET  | `/api/model-info` | MAE, MAPE, accuracy, config |
| POST | `/api/forecast` | Forecast + SHAP for given events |

### POST /api/forecast — request body
```json
{
  "events": {
    "2025-01": { "is_discount": 1, "discount_pct": 20, "label": "Republic Day Sale" },
    "2025-03": { "is_festival": 1, "festival_effect": 0.28, "label": "Holi" }
  },
  "n_months": 6
}
```

### POST /api/forecast — response
```json
{
  "forecasts": [
    { "date": "Jan 2025", "month_key": "2025-01", "forecast": 82400,
      "upper": 86930, "lower": 77870, "event": "Republic Day Sale" }
  ],
  "shap": [
    { "Historical trend": 38000, "Seasonal pattern": 9200,
      "Discount boost": 16480, "Year trend": 5100,
      "Festival boost": 0, "Campaign boost": 0 }
  ]
}
```

---

## Replacing Synthetic Data with Real Data

Replace `data_generator.py` with your own CSV loader:

```python
import pandas as pd

def generate_ecommerce_data():
    df = pd.read_csv("your_sales_data.csv", parse_dates=["date"])
    # Ensure columns: date, sales, is_festival, festival_effect,
    #                 is_discount, discount_pct, is_campaign, campaign_effect
    return df.sort_values("date").reset_index(drop=True)
```

Datasets you can use:
- [Diwali Sales Dataset](https://www.kaggle.com/datasets/saadharoon27/diwali-sales-dataset)
- [E-Commerce Dataset](https://www.kaggle.com/datasets/carrie1/ecommerce-data)
- [Retail Sales Forecasting](https://www.kaggle.com/c/rossmann-store-sales)

---

## Tech Stack
- **Python 3.10+**
- **XGBoost 2.x** — gradient boosted tree regressor
- **SHAP** — SHapley Additive exPlanations for model interpretability
- **Flask** — lightweight REST API
- **Chart.js 4** — interactive charts in the browser
- **pandas / numpy** — data processing

---

## Suggested Report Sections
1. Introduction & Problem Statement
2. Literature Review (ARIMA, Prophet, LSTM, XGBoost comparison)
3. System Architecture & Methodology
4. Feature Engineering (lag features, event encoding, seasonal signals)
5. Model Training & Evaluation (MAE, MAPE, RMSE)
6. Explainability with SHAP (global + local explanations)
7. Results & Analysis
8. Conclusion & Future Work (LSTM hybrid, real-time event feeds)
