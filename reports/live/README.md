# Results: live

Data: 2022-01-01 to 2026-12-21. Tested on 365 days from 2025-12-22 (average 231 collisions a day).

| Model | Validation error | Test error |
|---|---:|---:|
| Overall average | 35.9 | 34.4 |
| Weekday average (baseline) | 22.2 | 25.0 |
| Regression, calendar only | 18.9 | 22.4 |
| Regression, calendar + weather **(chosen)** | 18.7 | 22.6 |
| Boosted trees, calendar + weather | 19.8 | 23.2 |
| Neural network, calendar + weather | 19.1 | 22.4 |

Error is the average miss, in collisions a day.

- The 80% range contained 68% of test days.
- Change in error from adding weather to the regression: +0.2 collisions a day (95% interval -0.3 to +0.6). Negative means weather helped.

![Backtest](backtest.png)

## Next 14 days

| Date | Forecast | 80% range |
|---|---:|---:|
| Tue 29 Dec | 200 | 169-224 |
| Wed 30 Dec | 200 | 169-225 |
| Thu 31 Dec | 206 | 174-231 |
| Fri 01 Jan | 195 | 164-219 |
| Sat 02 Jan | 211 | 178-236 |
| Sun 03 Jan | 199 | 168-223 |
| Mon 04 Jan | 216 | 182-242 |
| Tue 05 Jan | 212 | 179-238 |
| Wed 06 Jan | 211 | 178-237 |
| Thu 07 Jan | 219 | 184-245 |
| Fri 08 Jan | 230 | 194-258 |
| Sat 09 Jan | 207 | 175-232 |
| Sun 10 Jan | 195 | 165-219 |
| Mon 11 Jan | 209 | 177-235 |
