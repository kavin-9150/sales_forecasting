"""
Flask API for event-aware sales forecasting.
Run:  python app.py
Then open:  http://localhost:5000
"""

from flask import Flask, jsonify, request, render_template
import pandas as pd
import numpy as np

from model import train_model, forecast

app = Flask(__name__)

# ── Train once at startup ──────────────────────────────────────────────────
print("⏳  Training XGBoost model…")
MODEL, EXPLAINER, DF_RAW, MAE, MAPE = train_model()
ACCURACY = round(100 - MAPE, 2)
print(f"✅  Done — MAE ₹{MAE:,.0f}  |  MAPE {MAPE:.2f}%  |  Accuracy {ACCURACY}%")


# ── Routes ─────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/historical")
def api_historical():
    """Return all historical monthly sales for the chart."""
    data = [
        {"date": row["date"].strftime("%b %y"), "sales": int(row["sales"])}
        for _, row in DF_RAW.iterrows()
    ]
    return jsonify({"data": data})


@app.route("/api/model-info")
def api_model_info():
    return jsonify({
        "mae":            round(MAE),
        "mape":           round(MAPE, 2),
        "accuracy":       ACCURACY,
        "algorithm":      "XGBoost",
        "n_features":     19,
        "training_months": len(DF_RAW) - 6,
    })


@app.route("/api/forecast", methods=["POST"])
def api_forecast():
    """
    Body: { "events": { "2025-01": { "is_discount": 1, "discount_pct": 20, "label": "..." }, ... } }
    Returns forecast + SHAP values for each month.
    """
    body         = request.get_json(force=True) or {}
    events_cfg   = body.get("events", {})
    n_months     = int(body.get("n_months", 6))

    results, shap_list = forecast(MODEL, EXPLAINER, DF_RAW, events_cfg, n_months)
    return jsonify({"forecasts": results, "shap": shap_list})


# ── Run ────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    app.run(debug=False, port=5000, host="0.0.0.0")
