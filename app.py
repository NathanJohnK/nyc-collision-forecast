"""Streamlit demo. Run with: streamlit run app.py"""
import json
from pathlib import Path

import pandas as pd
import streamlit as st

from collisions.features import make_features
from collisions.run import fit_for_app

REPORTS = Path(__file__).parent / "reports"
source = "live" if (REPORTS / "live" / "metrics.json").exists() else "csv"
folder = REPORTS / source

st.set_page_config(page_title="NYC collision forecast", layout="centered")


@st.cache_resource
def load(folder, stamp):
    metrics = json.loads((folder / "metrics.json").read_text())
    daily = pd.read_csv(folder / "daily.csv", index_col="date", parse_dates=True)
    model, level = fit_for_app(daily, metrics)
    return metrics, model, level


metrics, model, level = load(folder, (folder / "metrics.json").stat().st_mtime)
data_to = pd.Timestamp(metrics["data_to"])
low, high = metrics["interval_ratios"]

st.title("NYC collision forecast")
st.caption(f"Trained on police-reported collisions up to {data_to:%-d %B %Y}.")

if (folder / "forecast.csv").exists():
    st.subheader("Next two weeks")
    forecast = pd.read_csv(folder / "forecast.csv", index_col="date", parse_dates=True).tail(14)
    st.line_chart(forecast[["low", "predicted", "high"]], y_label="Collisions per day")

st.subheader("Try a day")
day = st.date_input("Date", data_to + pd.Timedelta(days=1), min_value=data_to + pd.Timedelta(days=1),
                    max_value=data_to + pd.Timedelta(days=365))
left, right = st.columns(2)
temp = left.slider("Average temperature (°F)", 0, 100, 45)
rain = right.slider("Rain or melted snow (inches)", 0.0, 3.0, 0.0, 0.1)

index = pd.DatetimeIndex([day])
row = pd.DataFrame({"temp_f": [float(temp)], "rain_in": [rain]}, index=index)
estimate = float(model.predict(make_features(row, level=pd.Series([level], index=index)))[0])
st.metric("Expected collisions", f"{estimate:.0f}")
st.write(f"On 8 days in 10, expect between {estimate * low:.0f} and {estimate * high:.0f}. "
         f"This assumes traffic stays near its recent level of {level:.0f} a day.")

st.subheader("How well it did on the last year")
st.image(str(folder / "backtest.png"))
st.dataframe(pd.DataFrame(metrics["models"]).set_index("model").round(1).rename(
    columns={"validation_mae": "Validation error", "test_mae": "Test error"}))
