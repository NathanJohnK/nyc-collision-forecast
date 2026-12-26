"""Turn the daily table into model inputs."""
import numpy as np
import pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar

# Up to 7 days of immature data plus a 14-day forecast, so the "recent level"
# may only use collisions from at least 21 days before the day being predicted.
LEVEL_LAG = 21
LEVEL_WINDOW = 28
FREEZING_F = 34

WEEKDAYS = ["mon", "tue", "wed", "thu", "fri", "sat", "sun"]
CALENDAR = (["log_level", "holiday", "christmas", "after_christmas",
             "after_thanksgiving", "thanksgiving_weekend"]
            + WEEKDAYS[1:] + [f"month_{m}" for m in range(2, 13)])
WEATHER = ["temp", "temp_sq", "rain", "snow"]


def recent_level(collisions):
    """Average of the 28 days ending 21 days earlier. Whole weeks, so no weekday bias."""
    return collisions.rolling(LEVEL_WINDOW).mean().shift(LEVEL_LAG)


def make_features(df, level=None):
    idx = df.index
    level = recent_level(df["collisions"]) if level is None else level
    x = pd.DataFrame(index=idx)
    x["log_level"] = np.log(level)

    holidays = USFederalHolidayCalendar().holidays(idx.min() - pd.Timedelta(days=7), idx.max())
    x["holiday"] = idx.isin(holidays).astype(float)
    x["christmas"] = ((idx.month == 12) & (idx.day == 25)).astype(float)
    x["after_christmas"] = ((idx.month == 12) & (idx.day >= 26)).astype(float)
    x["after_thanksgiving"] = ((idx.month == 11) & (idx.dayofweek == 4)
                               & (idx.day >= 23) & (idx.day <= 29)).astype(float)
    friday_before = idx - pd.to_timedelta(idx.dayofweek - 4, unit="D")
    x["thanksgiving_weekend"] = ((idx.dayofweek >= 5) & (friday_before.month == 11)
                                 & (friday_before.day >= 23) & (friday_before.day <= 29)).astype(float)
    for i, name in enumerate(WEEKDAYS[1:], start=1):
        x[name] = (idx.dayofweek == i).astype(float)
    for month in range(2, 13):
        x[f"month_{month}"] = (idx.month == month).astype(float)

    x["temp"] = (df["temp_f"] - 55) / 10
    x["temp_sq"] = x["temp"] ** 2
    x["rain"] = np.sqrt(df["rain_in"])  # the first tenth of an inch matters most
    x["snow"] = x["rain"] * (df["temp_f"] < FREEZING_F)
    return x[CALENDAR + WEATHER]
