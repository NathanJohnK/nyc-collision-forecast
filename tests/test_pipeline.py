import numpy as np
import pandas as pd
import pytest

from collisions import data
from collisions.features import LEVEL_LAG, make_features
from collisions.models import MODELS
from collisions.run import run, split


@pytest.fixture(scope="module")
def csv():
    return data.load_csv()


def test_dates_are_day_first(csv):
    assert csv.loc["2013-01-02", "collisions"] == 480  # 02/01/2013 is 2 January


def test_partial_last_day_is_dropped(csv):
    assert csv.index.max() == pd.Timestamp("2018-12-30")


def test_storm_days_are_kept(csv):
    assert csv.loc["2018-11-15", "collisions"] == 1065
    assert csv.loc["2015-01-27", "collisions"] == 188


def test_weekdays_and_months_match_the_calendar(csv):
    x = make_features(csv)
    assert x.loc["2018-07-06", "fri"] == 1 and x.loc["2018-07-06", "sat"] == 0
    assert x.loc["2018-07-06", "month_7"] == 1
    assert x.loc["2018-07-02", ["tue", "wed", "thu", "fri", "sat", "sun"]].sum() == 0  # Monday


def test_holiday_periods(csv):
    x = make_features(csv)
    assert x.loc["2017-12-25":"2017-12-31", "after_christmas"].tolist() == [0, 1, 1, 1, 1, 1, 1]
    for year, friday in [(2013, "2013-11-29"), (2017, "2017-11-24"), (2018, "2018-11-23")]:
        days = x.loc[f"{year}-11-15":f"{year}-12-10"]
        friday = pd.Timestamp(friday)
        assert list(days.index[days["after_thanksgiving"] == 1]) == [friday]
        assert list(days.index[days["thanksgiving_weekend"] == 1]) == [friday + pd.Timedelta(days=n) for n in (1, 2)]


def test_features_never_see_recent_or_future_collisions(csv):
    day = pd.Timestamp("2018-06-15")
    changed = csv.copy()
    changed.loc[changed.index > day - pd.Timedelta(days=LEVEL_LAG), "collisions"] = 9999
    pd.testing.assert_series_equal(make_features(csv).loc[day], make_features(changed).loc[day])


def test_split_is_in_time_order(csv):
    train, valid, test = split(csv, csv["collisions"])
    assert csv.index[train].max() < csv.index[valid].min()
    assert csv.index[valid].max() < csv.index[test].min()
    assert (train.astype(int) + valid + test == 1).all()


def test_check_rejects_missing_codes_and_gaps(csv):
    bad = csv.copy(); bad.iloc[5, bad.columns.get_loc("temp_f")] = 999.9
    with pytest.raises(ValueError, match="Impossible"):
        data.check(bad)
    with pytest.raises(ValueError, match="missing dates"):
        data.check(csv.drop(csv.index[10]))


def test_chosen_model_beats_baseline_and_is_plausible(csv):
    metrics, backtest, forecast = run(csv)
    error = {r["model"]: r["test_mae"] for r in metrics["models"]}
    assert error[metrics["chosen_model"]] < error["Weekday average (baseline)"]
    assert backtest["predicted"].between(200, 1000).all()
    assert forecast is None


def test_neural_network_learns_and_is_repeatable(csv):
    x = make_features(csv)
    known = x["log_level"].notna()
    x, y = x[known], csv.loc[known, "collisions"]
    train, valid, _ = split(x, y)
    build = MODELS["Neural network, calendar + weather"]
    first = build().fit(x[train], y[train]).predict(x[valid])
    second = build().fit(x[train], y[train]).predict(x[valid])
    baseline = MODELS["Weekday average (baseline)"]().fit(x[train], y[train]).predict(x[valid])
    assert np.allclose(first, second)
    assert np.abs(first - y[valid]).mean() < np.abs(baseline - y[valid]).mean()


# ---------- live path, with the network replaced by made-up responses ----------

TODAY = pd.Timestamp("2026-12-26").date()


@pytest.fixture
def fake_api(monkeypatch):
    rng = np.random.default_rng(0)

    def weather(start, end):
        days = pd.date_range(start, end)
        temp = 55 - 25 * np.cos(2 * np.pi * days.dayofyear / 365)
        return {"daily": {"time": [f"{d:%Y-%m-%d}" for d in days],
                          "temperature_2m_max": list(temp + 7), "temperature_2m_min": list(temp - 7),
                          "precipitation_sum": list(rng.exponential(.1, len(days)))}}

    def get(url, params, headers=None):
        if url == data.COLLISIONS_URL:
            days = pd.date_range(data.LIVE_START, "2026-12-23")
            return [{"date": f"{d:%Y-%m-%dT00:00:00.000}", "collisions": str(rng.poisson(240))} for d in days]
        if url == data.ARCHIVE_URL:
            return weather(params["start_date"], params["end_date"])
        today = pd.Timestamp(TODAY)
        return weather(today - pd.Timedelta(days=params["past_days"]),
                       today + pd.Timedelta(days=params["forecast_days"] - 1))

    monkeypatch.setattr(data, "_get", get)


def test_live_forecasts_two_weeks_ahead(fake_api):
    df = data.load_live(today=TODAY)
    assert df["collisions"].last_valid_index() == pd.Timestamp("2026-12-19")
    _, _, forecast = run(df)
    assert forecast.index.max() == pd.Timestamp("2027-01-09")
    assert forecast["predicted"].notna().all()
    assert (forecast["low"] < forecast["predicted"]).all() and (forecast["predicted"] < forecast["high"]).all()


def test_stale_feed_is_refused(fake_api):
    with pytest.raises(ValueError, match="stale"):
        data.load_live(today=pd.Timestamp("2027-03-01").date())
