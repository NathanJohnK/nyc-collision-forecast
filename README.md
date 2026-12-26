# NYC collision forecast

How many traffic collisions will New York City have on a given day, and does knowing the weather help?

![Predicted and actual collisions, 2018](reports/csv/backtest.png)

## Results

Tested on the final year (2018, 634 collisions a day on average), after choosing the model on the year before.

| Model | Average miss, collisions a day |
|---|---:|
| Overall average | 86.7 |
| Weekday average (baseline) | 59.0 |
| Regression, calendar only | 46.7 |
| **Regression, calendar + weather (chosen)** | **44.8** |
| Boosted trees, calendar + weather | 49.8 |
| Neural network, calendar + weather | 50.2 |

For current data, see the [latest live run](reports/live/README.md), refreshed every Monday.

- **The calendar does most of the work.** Weekday, month, holidays and the recent average cut the miss from 59.0 to 46.7.
- **Simple beat complex.** The neural network beat the baseline but not the regression. With about 2,000 days to learn from, the extra flexibility did not pay off.
- **Weather adds little.** It saved 1.9 collisions a day in 2018 (95% interval 0.1 to 3.7). The first live run found no gain.
- **The 80% range contained 81% of days** in 2018. Live ranges have been less reliable, so check the figure in the latest run.
- **Storms are a weak spot.** On 15 November 2018 there were 1,065 collisions in a snowstorm, far above the range.

### What the first live run taught me

The first live run missed 23 collisions a day on average, and its 80% range caught only 68% of days. Two problems stood out:

1. **The week after Christmas was forecast far too high.** The same dip appears every year from 2013 to 2018, so the model now has a term for it, and one for Thanksgiving weekend. Both were checked on 2015-2018, where they cut the error every year.
2. **The range was based on a single calm year.** It now uses two, but that barely helped: coverage on the same year went from 68% to 69%. The misses come in long runs, which the model does not yet handle.

Because that live year helped find the first problem, its later scores are slightly flattering. The fair test is how the model does on days from 27 December 2026 onwards.

## Live data

The same code runs on two public feeds:

- **Collisions:** [NYC Open Data](https://data.cityofnewyork.us/Public-Safety/Motor-Vehicle-Collisions-Crashes/h9gi-nx95), police-reported crashes
- **Weather:** [Open-Meteo](https://open-meteo.com/), history plus a two-week forecast

A GitHub Action refreshes the data every Monday, retrains, tests on the latest year and saves a 14-day forecast in `reports/live`.

The live model trains from 2022 onwards. Reported collisions are now far lower than in 2018, so the older data would mislead it. The newest seven days are left out because reports are still being added.

## Run it

```bash
pip install -r requirements.txt
python -m collisions.run --source csv    # the 2018 results
python -m collisions.run --source live   # current data and forecast
streamlit run app.py                     # demo
pytest                                   # tests
```

## How it works

| File | What it does |
|---|---|
| `src/collisions/data.py` | Loads and checks the CSV or the live feeds |
| `src/collisions/features.py` | Weekday, month, holidays, recent average, weather |
| `src/collisions/models.py` | Two baselines, negative binomial regression, boosted trees, neural network |
| `src/collisions/run.py` | Splits by time, picks a model, tests it, forecasts |
| `notebooks/exploration.ipynb` | What the data looks like before modelling |

The recent average only uses collisions from at least 21 days earlier, so a forecast never relies on numbers that would not have existed yet.

## Limitations

- The test uses the weather that actually happened. A real forecast uses predicted weather, so expect it to do slightly worse.
- Counts cover collisions reported to the police, not every collision.
- One citywide number a day hides differences between boroughs and times of day.
- Wind and visibility are left out: wind is missing for most of late 2018.

## Data credits

The 2013-2018 CSV is a ready-made extract joining NYPD collision counts to daily weather. Live weather data is from Open-Meteo, licensed CC BY 4.0 and free for non-commercial use.
