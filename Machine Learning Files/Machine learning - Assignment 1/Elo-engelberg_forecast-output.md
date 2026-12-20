# Engelberg forecast: model output (final, LASSO)

Output of `python3 Elo-engelberg_forecast.py`, using results up to **19 December 2026** (including Titisee-Neustadt 12 and 13 Dec and Engelberg 19 Dec).

- **Training rows:** 5,401 jumper-competition rows from 101 competitions
- **Validation:** 40 competitions (2025/26 and 2026/27), scored with the assignment rule (out of 10 per competition)
- **Final model:** LASSO, the best validation score of the four models

## Predicted top 5 (LASSO)

| Place | Jumper | Nation |
|---|---|---|
| 1 | LINDVIK Marius | NOR |
| 2 | NIKAIDO Ren | JPN |
| 3 | EMBACHER Stephan | AUT |
| 4 | KOBAYASHI Ryoyu | JPN |
| 5 | ORTNER Maximilian | AUT |

## Validation results

| Model | Mean score | 95% CI of mean | Gain vs baseline | 95% CI of gain |
|---|---|---|---|---|
| Baseline (last-5 form) | 2.58 | 2.15 to 3.00 | | |
| **LASSO** | **2.85** | 2.35 to 3.35 | **+0.27** | -0.05 to +0.60 |
| Logistic | 2.58 | 2.10 to 3.05 | +0.00 | -0.33 to +0.35 |
| Random forest | 2.77 | 2.27 to 3.25 | +0.20 | -0.15 to +0.57 |
| Ensemble | 2.77 | 2.30 to 3.23 | +0.20 | -0.12 to +0.53 |

Penalties chosen by cross-validation: LASSO alpha = 0.0138, logistic C = 2.7826.

## Feature effects

Standardised coefficients (LASSO, logistic) and random forest importance.

| Feature | LASSO | Logistic | Forest |
|---|---|---|---|
| elo | 2.42 | 0.76 | 0.053 |
| ewm_fast | 7.39 | 0.96 | 0.341 |
| ewm_slow | -6.56 | -1.27 | 0.037 |
| large_ewm | 3.91 | 0.51 | 0.259 |
| season_avg | 3.76 | 0.20 | 0.146 |
| venue_avg | 1.84 | 0.27 | 0.022 |
| venue_first | -0.99 | -0.24 | 0.002 |
| same_weekend | 2.58 | 0.32 | 0.018 |
| has_same_weekend | -1.03 | -0.31 | 0.003 |
| last_points | 1.54 | -0.01 | 0.107 |
| age | -0.07 | -0.03 | 0.011 |

## Forecast detail: top 10

`pts_LASSO` and `pts_RF` are predicted World Cup points; `P_top5` is the logistic model's probability of a top-5 finish; `ens_rank` is the ensemble rank.

| # | Jumper | Nation | pts_LASSO | P_top5 | pts_RF | ens_rank | Elo | ewm_fast | same_weekend |
|---|---|---|---|---|---|---|---|---|---|
| 1 | LINDVIK Marius | NOR | 62.00 | 0.85 | 52.06 | 1 | 1671.60 | 52.48 | 100.0 |
| 2 | NIKAIDO Ren | JPN | 54.64 | 0.75 | 46.53 | 2 | 1709.39 | 49.20 | 80.0 |
| 3 | EMBACHER Stephan | AUT | 44.82 | 0.46 | 48.50 | 3 | 1684.71 | 49.44 | 32.0 |
| 4 | KOBAYASHI Ryoyu | JPN | 42.24 | 0.52 | 42.75 | 4 | 1749.67 | 42.36 | 36.0 |
| 5 | ORTNER Maximilian | AUT | 40.37 | 0.43 | 33.10 | 6 | 1642.74 | 42.65 | 29.0 |
| 6 | HOERL Jan | AUT | 39.07 | 0.48 | 39.16 | 5 | 1784.57 | 29.18 | 40.0 |
| 7 | TSCHOFENIG Daniel | AUT | 34.83 | 0.32 | 40.52 | 7 | 1767.74 | 29.52 | 50.0 |
| 8 | TOMASIAK Kacper | POL | 34.80 | 0.33 | 29.85 | 8 | 1576.31 | 26.02 | 60.0 |
| 9 | LANISEK Anze | SLO | 31.95 | 0.25 | 26.18 | 10 | 1709.42 | 32.80 | 20.0 |
| 10 | DESCHWANDEN Gregor | SUI | 27.35 | 0.13 | 32.47 | 9 | 1595.61 | 20.99 | 45.0 |
