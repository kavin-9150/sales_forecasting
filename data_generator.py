"""
Synthetic e-commerce sales data generator.
Produces 5 years of monthly data with realistic event effects.
"""

import numpy as np
import pandas as pd


EVENTS_CALENDAR = {
    1:  {"is_discount": 1, "discount_pct": 20,  "label": "Republic Day Sale"},
    3:  {"is_festival": 1, "festival_effect": 0.28, "label": "Holi"},
    4:  {"is_campaign": 1, "campaign_effect": 0.18, "label": "IPL Season"},
    5:  {"is_campaign": 1, "campaign_effect": 0.15, "label": "IPL Finals"},
    7:  {"is_discount": 1, "discount_pct": 22,  "label": "Mid-Year Sale"},
    8:  {"is_discount": 1, "discount_pct": 15,  "label": "Independence Day"},
    10: {"is_festival": 1, "festival_effect": 0.22, "label": "Navratri/Dussehra"},
    11: {"is_festival": 1, "festival_effect": 0.35, "label": "Diwali"},
    12: {"is_festival": 1, "festival_effect": 0.28, "label": "Christmas"},
}

FORECAST_EVENTS = {
    "2025-01": {"is_discount": 1, "discount_pct": 20,  "label": "Republic Day Sale"},
    "2025-02": {"is_campaign": 1, "campaign_effect": 0.15, "label": "Valentine's Campaign"},
    "2025-03": {"is_festival": 1, "festival_effect": 0.28, "label": "Holi Festival"},
    "2025-04": {"is_campaign": 1, "campaign_effect": 0.22, "label": "IPL Campaign"},
    "2025-05": {"is_discount": 1, "discount_pct": 18,  "label": "Summer Sale"},
    "2025-06": {"is_campaign": 1, "campaign_effect": 0.12, "label": "Mid-Year Campaign"},
}


def generate_ecommerce_data(start_year=2019, end_year=2024):
    np.random.seed(42)
    dates = pd.date_range(start=f"{start_year}-01-01", end=f"{end_year}-12-31", freq="MS")
    n = len(dates)

    base = 40_000
    trend = np.linspace(0, 35_000, n)

    seasonal_offsets = np.array([-5000, -8000, 2000, 3000, 5000, 2000,
                                  4000,  6000,  8000, 14000, 24000, 30000])

    rows = []
    for i, date in enumerate(dates):
        month = date.month
        ev = EVENTS_CALENDAR.get(month, {})

        s = base + trend[i] + seasonal_offsets[month - 1]
        if ev.get("is_festival"):
            s *= 1 + ev["festival_effect"]
        if ev.get("is_discount"):
            s *= 1 + ev["discount_pct"] / 100
        if ev.get("is_campaign"):
            s *= 1 + ev["campaign_effect"]

        s += np.random.normal(0, s * 0.05)

        rows.append({
            "date":            date,
            "sales":           max(0, round(s)),
            "is_festival":     int(ev.get("is_festival", 0)),
            "festival_effect": ev.get("festival_effect", 0.0),
            "is_discount":     int(ev.get("is_discount", 0)),
            "discount_pct":    ev.get("discount_pct", 0.0),
            "is_campaign":     int(ev.get("is_campaign", 0)),
            "campaign_effect": ev.get("campaign_effect", 0.0),
            "event_label":     ev.get("label", ""),
        })

    return pd.DataFrame(rows)


if __name__ == "__main__":
    df = generate_ecommerce_data()
    print(df.tail(12).to_string(index=False))
