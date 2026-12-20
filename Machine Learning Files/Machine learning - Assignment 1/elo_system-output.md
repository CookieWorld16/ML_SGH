# Engelberg forecast: model output (elo_system.py, ensemble)

Output of `python3 elo_system.py` after running `data_scraper.py`, using results up to **19 December 2026** (including Titisee-Neustadt 12 and 13 Dec and Engelberg 19 Dec).

- **Training rows:** 5,401 jumper-competition rows from 101 competitions
- **Validation:** 40 competitions (2025/26 and 2026/27), scored with the assignment rule (out of 10 per competition)
- **Includes** the `r1_pct` feature (1st-round points as a share of the best 1st-round jump) from `jumps_detailed.csv`
- This is the comparison model. The submitted forecast comes from `Elo-engelberg_forecast.py` (LASSO), see `output.md`.

## Predicted top 5 (ensemble)

| Place | Jumper | Nation |
|---|---|---|
| 1 | NIKAIDO Ren | JPN |
| 2 | LINDVIK Marius | NOR |
| 3 | EMBACHER Stephan | AUT |
| 4 | KOBAYASHI Ryoyu | JPN |
| 5 | ORTNER Maximilian | AUT |

## Validation results

| Model | Mean score | 95% CI of mean | Gain vs baseline | 95% CI of gain |
|---|---|---|---|---|
| Baseline (last-5 form) | 2.58 | 2.15 to 3.00 | | |
| LASSO | 2.90 | 2.40 to 3.40 | +0.32 | -0.00 to +0.65 |
| Logistic | 2.77 | 2.30 to 3.23 | +0.20 | -0.12 to +0.53 |
| Random forest | **3.08** | 2.60 to 3.52 | **+0.50** | +0.15 to +0.85 |
| Ensemble | 2.92 | 2.42 to 3.40 | **+0.35** | +0.03 to +0.70 |

Penalties chosen by cross-validation: LASSO alpha = 0.0138, logistic C = 0.3594.

## Feature effects

Standardised coefficients (LASSO, logistic) and random forest importance.

| Feature | LASSO | Logistic | Forest |
|---|---|---|---|
| elo | 2.05 | 0.35 | 0.025 |
| ewm_fast | 7.07 | 0.55 | 0.348 |
| ewm_slow | -6.25 | -0.75 | 0.020 |
| large_ewm | 3.39 | 0.33 | 0.240 |
| season_avg | 3.77 | 0.21 | 0.097 |
| venue_avg | 1.82 | 0.26 | 0.021 |
| venue_first | -0.79 | -0.19 | 0.001 |
| same_weekend | 2.54 | 0.30 | 0.018 |
| has_same_weekend | -1.00 | -0.28 | 0.003 |
| last_points | 1.57 | 0.04 | 0.074 |
| r1_pct | 1.16 | 0.68 | 0.143 |
| age | -0.16 | -0.05 | 0.009 |

## Forecast detail: top 10

`pts_LASSO` and `pts_RF` are predicted World Cup points; `P_top5` is the logistic model's probability of a top-5 finish.

| # | Jumper | Nation | pts_LASSO | P_top5 | pts_RF | Elo | ewm_fast | same_weekend |
|---|---|---|---|---|---|---|---|---|
| 1 | NIKAIDO Ren | JPN | 53.99 | 0.73 | 44.44 | 1709.39 | 49.20 | 80.0 |
| 2 | LINDVIK Marius | NOR | 60.56 | 0.78 | 42.25 | 1671.60 | 52.48 | 100.0 |
| 3 | EMBACHER Stephan | AUT | 44.91 | 0.48 | 47.70 | 1684.71 | 49.44 | 32.0 |
| 4 | KOBAYASHI Ryoyu | JPN | 41.70 | 0.48 | 42.75 | 1749.67 | 42.36 | 36.0 |
| 5 | ORTNER Maximilian | AUT | 40.31 | 0.43 | 33.96 | 1642.74 | 42.65 | 29.0 |
| 6 | HOERL Jan | AUT | 38.47 | 0.43 | 39.26 | 1784.57 | 29.18 | 40.0 |
| 7 | TSCHOFENIG Daniel | AUT | 34.45 | 0.28 | 39.75 | 1767.74 | 29.52 | 50.0 |
| 8 | TOMASIAK Kacper | POL | 34.74 | 0.31 | 29.27 | 1576.31 | 26.02 | 60.0 |
| 9 | LANISEK Anze | SLO | 31.44 | 0.22 | 27.46 | 1709.42 | 32.80 | 20.0 |
| 10 | ZIMMERMANN Raffael | AUT | 28.56 | 0.16 | 32.31 | 1588.93 | 40.83 | 22.0 |
