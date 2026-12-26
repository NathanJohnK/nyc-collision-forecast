# Results: csv

Data: 2013-01-01 to 2018-12-30. Tested on 365 days from 2017-12-31 (average 634 collisions a day).

| Model | Validation error | Test error |
|---|---:|---:|
| Overall average | 88.6 | 86.7 |
| Weekday average (baseline) | 64.4 | 59.0 |
| Regression, calendar only | 50.7 | 46.7 |
| Regression, calendar + weather **(chosen)** | 48.9 | 44.8 |
| Boosted trees, calendar + weather | 54.2 | 49.8 |
| Neural network, calendar + weather | 52.9 | 50.2 |

Error is the average miss, in collisions a day.

- The 80% range contained 81% of test days.
- Change in error from adding weather to the regression: -1.9 collisions a day (95% interval -3.7 to -0.1). Negative means weather helped.

![Backtest](backtest.png)
