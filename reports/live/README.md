# Results: live

Data: 2022-01-01 to 2026-12-19. Tested on 365 days from 2025-12-20 (average 231 collisions a day).

| Model | Validation error | Test error |
|---|---:|---:|
| Overall average | 35.7 | 34.5 |
| Weekday average (baseline) | 22.3 | 25.0 |
| Regression, calendar only | 18.9 | 22.5 |
| Regression, calendar + weather **(chosen)** | 18.7 | 22.6 |
| Boosted trees, calendar + weather | 20.0 | 23.3 |
| Neural network, calendar + weather | 19.2 | 23.3 |

Error is the average miss, in collisions a day.

- The 80% range contained 69% of test days.
- Change in error from adding weather to the regression: +0.1 collisions a day (95% interval -0.3 to +0.6). Negative means weather helped.

![Backtest](backtest.png)

## Next 14 days

| Date | Forecast | 80% range |
|---|---:|---:|
| Sun 27 Dec | 186 | 157-209 |
| Mon 28 Dec | 205 | 173-230 |
| Tue 29 Dec | 200 | 169-224 |
| Wed 30 Dec | 200 | 169-225 |
| Thu 31 Dec | 206 | 174-231 |
| Fri 01 Jan | 195 | 164-219 |
| Sat 02 Jan | 211 | 178-237 |
| Sun 03 Jan | 199 | 168-223 |
| Mon 04 Jan | 215 | 182-242 |
| Tue 05 Jan | 212 | 179-238 |
| Wed 06 Jan | 212 | 179-238 |
| Thu 07 Jan | 218 | 184-245 |
| Fri 08 Jan | 230 | 194-258 |
| Sat 09 Jan | 207 | 175-232 |
