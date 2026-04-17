"""
XGBoost model with SHAP explainability for event-aware sales forecasting.
"""

import numpy as np
import pandas as pd
import xgboost as xgb
import shap
import warnings
warnings.filterwarnings("ignore")

from data_generator import generate_ecommerce_data

FEATURES = [
    "year", "month", "quarter",
    "month_sin", "month_cos",
    "lag_1", "lag_2", "lag_3", "lag_6", "lag_12",
    "rolling_mean_3", "rolling_mean_6", "rolling_std_3",
    "is_festival", "festival_effect",
    "is_discount", "discount_pct",
    "is_campaign", "campaign_effect",
]

SHAP_GROUPS = {
    "Historical trend":  ["lag_1", "lag_2", "lag_3", "lag_6", "lag_12",
                          "rolling_mean_3", "rolling_mean_6", "rolling_std_3"],
    "Seasonal pattern":  ["month_sin", "month_cos", "month", "quarter"],
    "Year trend":        ["year"],
    "Festival boost":    ["is_festival", "festival_effect"],
    "Discount boost":    ["is_discount", "discount_pct"],
    "Campaign boost":    ["is_campaign", "campaign_effect"],
}


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy().sort_values("date").reset_index(drop=True)

    df["year"]      = df["date"].dt.year
    df["month"]     = df["date"].dt.month
    df["quarter"]   = df["date"].dt.quarter
    df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12)
    df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12)

    for lag in [1, 2, 3, 6, 12]:
        df[f"lag_{lag}"] = df["sales"].shift(lag)

    df["rolling_mean_3"] = df["sales"].shift(1).rolling(3).mean()
    df["rolling_mean_6"] = df["sales"].shift(1).rolling(6).mean()
    df["rolling_std_3"]  = df["sales"].shift(1).rolling(3).std()

    return df


def _aggregate_shap(shap_vals: np.ndarray, features: list) -> dict:
    """Aggregate raw SHAP values into human-readable groups."""
    raw = dict(zip(features, shap_vals.tolist()))
    grouped = {}
    for group, flist in SHAP_GROUPS.items():
        grouped[group] = round(sum(raw.get(f, 0) for f in flist))
    return grouped


def train_model():
    df_raw   = generate_ecommerce_data()
    df_feat  = engineer_features(df_raw).dropna().reset_index(drop=True)

    val_size = 6
    train_df = df_feat.iloc[:-val_size]
    val_df   = df_feat.iloc[-val_size:]

    X_train, y_train = train_df[FEATURES], train_df["sales"]
    X_val,   y_val   = val_df[FEATURES],   val_df["sales"]

    model = xgb.XGBRegressor(
        n_estimators=300,
        max_depth=4,
        learning_rate=0.04,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=5,
        random_state=42,
        verbosity=0,
    )
    model.fit(X_train, y_train,
              eval_set=[(X_val, y_val)],
              verbose=False)

    preds = model.predict(X_val)
    mae   = float(np.mean(np.abs(preds - y_val)))
    mape  = float(np.mean(np.abs((preds - y_val) / y_val)) * 100)

    explainer = shap.TreeExplainer(model)
    return model, explainer, df_raw, mae, mape


def forecast(model, explainer, df_raw: pd.DataFrame,
             events_config: dict, n_months: int = 6):
    """
    Iteratively forecast n_months ahead.
    events_config: { "2025-01": {is_festival, festival_effect, ...}, ... }
    """
    df_work = df_raw.copy()
    last_date = df_work["date"].max()
    results, shap_list = [], []

    for i in range(n_months):
        next_date = last_date + pd.DateOffset(months=i + 1)
        mk        = next_date.strftime("%Y-%m")
        ev        = events_config.get(mk, {})

        sorted_sales = df_work.sort_values("date")["sales"].values

        row = {
            "year":            next_date.year,
            "month":           next_date.month,
            "quarter":         (next_date.month - 1) // 3 + 1,
            "month_sin":       np.sin(2 * np.pi * next_date.month / 12),
            "month_cos":       np.cos(2 * np.pi * next_date.month / 12),
            "lag_1":           sorted_sales[-1],
            "lag_2":           sorted_sales[-2],
            "lag_3":           sorted_sales[-3],
            "lag_6":           sorted_sales[-6],
            "lag_12":          sorted_sales[-12],
            "rolling_mean_3":  float(np.mean(sorted_sales[-3:])),
            "rolling_mean_6":  float(np.mean(sorted_sales[-6:])),
            "rolling_std_3":   float(np.std(sorted_sales[-3:])),
            "is_festival":     int(ev.get("is_festival", 0)),
            "festival_effect": float(ev.get("festival_effect", 0)),
            "is_discount":     int(ev.get("is_discount", 0)),
            "discount_pct":    float(ev.get("discount_pct", 0)),
            "is_campaign":     int(ev.get("is_campaign", 0)),
            "campaign_effect": float(ev.get("campaign_effect", 0)),
        }

        X     = pd.DataFrame([row])[FEATURES]
        pred  = float(model.predict(X)[0])
        sv    = explainer.shap_values(X)
        shap_grouped = _aggregate_shap(sv[0], FEATURES)

        results.append({
            "date":      next_date.strftime("%b %Y"),
            "month_key": mk,
            "forecast":  round(pred),
            "upper":     round(pred * 1.055),
            "lower":     round(pred * 0.945),
            "event":     ev.get("label", ""),
        })
        shap_list.append(shap_grouped)

        # Feed prediction back for next iteration
        new_row = pd.DataFrame([{
            "date": next_date, "sales": round(pred),
            "is_festival": row["is_festival"], "festival_effect": row["festival_effect"],
            "is_discount":  row["is_discount"],  "discount_pct":  row["discount_pct"],
            "is_campaign":  row["is_campaign"],  "campaign_effect": row["campaign_effect"],
            "event_label":  ev.get("label", ""),
        }])
        df_work = pd.concat([df_work, new_row], ignore_index=True)

    return results, shap_list


if __name__ == "__main__":
    from data_generator import FORECAST_EVENTS
    print("Training model…")
    m, exp, df, mae, mape = train_model()
    print(f"MAE: ₹{mae:,.0f}  MAPE: {mape:.2f}%  Accuracy: {100-mape:.2f}%")

    fc, shaps = forecast(m, exp, df, FORECAST_EVENTS)
    for row in fc:
        print(row)
