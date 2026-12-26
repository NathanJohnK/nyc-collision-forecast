"""Train, choose, test and forecast.

    python -m collisions.run --source csv     # reproducible, 2013-2018
    python -m collisions.run --source live    # NYC Open Data + Open-Meteo
"""
import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .data import ROOT, load
from .features import make_features
from .models import MODELS

INK, BLUE, GREY = "#22303c", "#1f6f9f", "#b8c1c8"


def split(x, y):
    """Oldest data trains, next year chooses the model, last year tests it once."""
    last = y.index.max()
    test_start = last - pd.Timedelta(days=364)
    valid_start = test_start - pd.Timedelta(days=365)
    train = y.index < valid_start
    valid = (y.index >= valid_start) & (y.index < test_start)
    return train, valid, y.index >= test_start


def mae(y, p):
    return float(np.abs(np.asarray(y) - np.asarray(p)).mean())


def weather_gain(y, without, with_, draws=5000, seed=0):
    """Fall in average error from adding weather, with a 95% interval.

    Resamples whole weeks, because errors on neighbouring days are related.
    """
    gain = np.abs(y.to_numpy() - without) - np.abs(y.to_numpy() - with_)
    weeks = [gain[i:i + 7] for i in range(0, len(gain), 7)]
    rng = np.random.default_rng(seed)
    means = [np.concatenate([weeks[i] for i in rng.integers(0, len(weeks), len(weeks))]).mean()
             for _ in range(draws)]
    return float(gain.mean()), *map(float, np.percentile(means, [2.5, 97.5]))


def run(df):
    x_all = make_features(df)
    usable = x_all["log_level"].notna()
    known = usable & df["collisions"].notna()
    x, y = x_all[known], df.loc[known, "collisions"]
    train, valid, test = split(x, y)

    rows, valid_pred, test_pred = [], {}, {}
    for name, build in MODELS.items():
        valid_pred[name] = build().fit(x[train], y[train]).predict(x[valid])
        test_pred[name] = build().fit(x[~test], y[~test]).predict(x[test])
        rows.append({"model": name, "validation_mae": mae(y[valid], valid_pred[name]),
                     "test_mae": mae(y[test], test_pred[name])})
    table = pd.DataFrame(rows)
    chosen = table.loc[table["validation_mae"].idxmin(), "model"]

    # 80% range, from how far off the chosen model was on two earlier unseen years.
    # One year is not enough: a calm year gives ranges that are too narrow.
    valid_start = y[valid].index.min()
    earlier = (y.index >= valid_start - pd.Timedelta(days=365)) & (y.index < valid_start)
    before = y.index < valid_start - pd.Timedelta(days=365)
    earlier_ratio = y[earlier] / MODELS[chosen]().fit(x[before], y[before]).predict(x[earlier])
    valid_ratio = y[valid] / valid_pred[chosen]
    low, high = np.quantile(pd.concat([earlier_ratio, valid_ratio]), [0.1, 0.9])
    pred = test_pred[chosen]
    # The real forecast uses the two most recent years, so it includes the test year.
    test_ratio = y[test] / pred
    next_low, next_high = np.quantile(pd.concat([valid_ratio, test_ratio]), [0.1, 0.9])
    covered = float(((y[test] >= pred * low) & (y[test] <= pred * high)).mean())
    gain, gain_low, gain_high = weather_gain(
        y[test], test_pred["Regression, calendar only"], test_pred["Regression, calendar + weather"])

    backtest = df.loc[y[test].index, ["temp_f", "rain_in"]].assign(
        actual=y[test], predicted=pred, low=pred * low, high=pred * high)
    metrics = {
        "data_from": f"{df.index.min():%Y-%m-%d}", "data_to": f"{y.index.max():%Y-%m-%d}",
        "test_from": f"{y[test].index.min():%Y-%m-%d}", "test_days": int(test.sum()),
        "test_average": float(y[test].mean()), "chosen_model": chosen,
        "models": rows, "interval_target": 0.8, "interval_coverage": covered,
        "interval_ratios": [float(next_low), float(next_high)],
        "weather_gain_per_day": gain, "weather_gain_95ci": [gain_low, gain_high],
    }

    final = MODELS[chosen]().fit(x, y)
    future = x_all[usable & df["collisions"].isna()]
    forecast = None
    if len(future):
        p = final.predict(future)
        forecast = df.loc[future.index, ["temp_f", "rain_in"]].assign(
            predicted=p, low=p * next_low, high=p * next_high)
    return metrics, backtest, forecast


def fit_for_app(df, metrics):
    x = make_features(df)
    known = x["log_level"].notna() & df["collisions"].notna()
    model = MODELS[metrics["chosen_model"]]().fit(x[known], df.loc[known, "collisions"])
    return model, float(df["collisions"].dropna().tail(28).mean())


def plot_backtest(backtest, path):
    fig, ax = plt.subplots(figsize=(11, 4.4))
    ax.fill_between(backtest.index, backtest["low"], backtest["high"], color=BLUE, alpha=.15, lw=0, label="80% range")
    ax.plot(backtest.index, backtest["predicted"], color=BLUE, lw=1.4, label="Predicted")
    ax.scatter(backtest.index, backtest["actual"], s=9, color=INK, zorder=3, label="Actual")
    worst = (backtest["actual"] - backtest["predicted"]).abs().idxmax()
    ax.annotate(f"{worst:%-d %b}: {backtest.loc[worst, 'actual']:.0f}", (worst, backtest.loc[worst, "actual"]),
                xytext=(-10, -2), textcoords="offset points", ha="right", color=INK)
    ax.set(ylabel="Collisions per day", ylim=(0, None))
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, ncol=3, loc="lower left")
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def write(source, df, metrics, backtest, forecast):
    out = ROOT / "reports" / source
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    backtest.round(2).to_csv(out / "backtest.csv")
    df.round(3).to_csv(out / "daily.csv")
    plot_backtest(backtest, out / "backtest.png")
    lines = [f"# Results: {source}", "",
             f"Data: {metrics['data_from']} to {metrics['data_to']}. "
             f"Tested on {metrics['test_days']} days from {metrics['test_from']} "
             f"(average {metrics['test_average']:.0f} collisions a day).", "",
             "| Model | Validation error | Test error |", "|---|---:|---:|"]
    for r in metrics["models"]:
        mark = " **(chosen)**" if r["model"] == metrics["chosen_model"] else ""
        lines.append(f"| {r['model']}{mark} | {r['validation_mae']:.1f} | {r['test_mae']:.1f} |")
    lo, hi = metrics["weather_gain_95ci"]
    lines += ["", "Error is the average miss, in collisions a day.", "",
              f"- The 80% range contained {metrics['interval_coverage']:.0%} of test days.",
              f"- Change in error from adding weather to the regression: {-metrics['weather_gain_per_day']:+.1f} "
              f"collisions a day (95% interval {-hi:+.1f} to {-lo:+.1f}). Negative means weather helped.",
              "", "![Backtest](backtest.png)"]
    if forecast is not None:
        forecast.round(2).to_csv(out / "forecast.csv")
        ahead = forecast.tail(14)
        lines += ["", "## Next 14 days", "", "| Date | Forecast | 80% range |", "|---|---:|---:|"]
        lines += [f"| {d:%a %d %b} | {r.predicted:.0f} | {r.low:.0f}-{r.high:.0f} |" for d, r in ahead.iterrows()]
    (out / "README.md").write_text("\n".join(lines) + "\n")
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", choices=["csv", "live"], default="csv")
    source = parser.parse_args().source
    df = load(source)
    result = run(df)
    out = write(source, df, *result)
    print((out / "README.md").read_text())


if __name__ == "__main__":
    main()
