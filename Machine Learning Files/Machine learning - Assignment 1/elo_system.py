"""
=====================================================================
 Men's Ski Jumping World Cup, Engelberg (SUI), 20 December 2026
 Forecast of the top 5
=====================================================================

1. TEAM NICKNAME
   GeogYan

2. TEAM MEMBERS
   George Cui
   Narayan Shastri

3. FORECAST (top 5, Engelberg, 20 Dec 2026)
  1. NIKAIDO Ren (JPN)
  2. LINDVIK Marius (NOR)
  3. EMBACHER Stephan (AUT)
  4. KOBAYASHI Ryoyu (JPN)
  5. ORTNER Maximilian (AUT)

4. METHOD
   Data
   ----
   Official FIS results (fis-ski.com) for every men's individual World Cup
   competition from 2022/23 up to the latest completed competition, top 30
   of each race (everyone who scored World Cup points). Sources:
       season calendar  https://www.fis-ski.com/DB/ski-jumping/calendar-results.html
                        ?eventselection=results&seasoncode=<season>&categorycode=WC&gendercode=M&sectorcode=JP
       one competition  https://www.fis-ski.com/DB/general/results.html?sectorcode=JP&raceid=<raceid>
   Any row of data/results.csv can be checked by opening the second link
   with its raceid. Cleaning: qualifications and team events removed;
   raceid 6931 (Vikersund, 17 Mar 2024) removed because it is a combined
   ranking (winner on 689.2 points) from the same weekend as raceid 6929,
   not a separate competition; venue names unified.
       races.csv     one row per competition (id, season, date, venue, hill type)
       results.csv   rank of each jumper in each competition (top 30)
       athletes.csv  FIS code, name, year of birth, nation
       jumps_detailed.csv  every jump from the official results PDFs
                     (speed, distance, judges, gate, wind, round points),
                     built by data_scraper.py
   get_full_results.py can download ranks 31-50 as well.

   Unit of analysis
   ----------------
   One row = one jumper before one competition. All features are built
   by walking through the competitions in date order and using ONLY
   results from earlier competitions, so there is no look-ahead.
   A jumper is included only if he scored World Cup points in at least
   one of his previous 6 competitions ("realistic starters"); otherwise
   retired or injured jumpers would enter as fake 0-point rows.

   Features
   --------
   elo              Elo-style skill rating. After every competition each
                    pair of scoring jumpers is compared: beating a strong
                    jumper raises the rating more than beating a weak one.
                    A missed competition leaves the rating unchanged
                    (unlike an average, where it would count as 0).
   ewm_fast         exponentially weighted mean of World Cup points,
                    half-life 3 competitions (recent form)
   ewm_slow         same with half-life 10 competitions (longer-term level)
   large_ewm        exponentially weighted points on large hills only
                    (Engelberg is a large hill, HS140)
   season_avg       mean points per competition so far this season
   venue_avg        mean points at this venue on earlier visits;
                    jumpers new to the venue get their ewm_slow instead,
   venue_first      ... and this flag = 1
   same_weekend     points scored at the SAME venue in the previous
                    3 days (back-to-back competitions on one hill are
                    strongly correlated); for Engelberg 20 Dec this is
                    the result of 19 Dec once it is added to the data
   has_same_weekend 1 if there was such a competition
   r1_pct           1st-round points as a share of the best 1st-round jump
                    of that competition (e.g. 0.93), exponentially weighted
                    over his own competitions, half-life 3. Taken from the
                    jump-by-jump official results PDFs (data/jumps_detailed.csv),
                    so it covers everyone who jumped (about 47 per competition,
                    not only the top 30) and shows HOW CLOSE a jumper came,
                    which a rank does not. Missing competitions leave it
                    unchanged; a jumper with no jump data yet gets the median.
   last_points      points in his most recent competition
   age              age in years on the competition day

   Models (all from the course)
   ----------------------------
   A. LASSO regression (LassoCV) on World Cup points. The L1 penalty
      sets useless features to exactly 0 (feature selection).
   B. Logistic regression (LogisticRegressionCV) on "finished top 5",
      ranked by predicted probability. This matches what we are graded on.
   C. Random forest regression on World Cup points: captures non-linear
      effects and interactions (e.g. good form AND good at this venue).
   D. Ensemble: average of the rank each jumper gets in A, B and C.
      The ensemble was chosen in advance as the final model, so the
      choice is not tuned on the test seasons.
   Features are standardised with a StandardScaler fitted on training
   data only. Penalties for A and B are chosen with 5-fold forward-
   chaining cross validation grouped by competition (each fold trains
   only on earlier competitions), so no competition leaks into its own
   training fold. All random parts use random_state=42.

   Validation
   ----------
   Time-based split: train on 2023/24 to 2024/25, test on every
   competition of 2025/26 and 2026/27. For each test competition each
   model's top 5 is scored with the assignment rule (2 points for the
   exact place, 1 point for a top-5 jumper in the wrong place, max 10),
   and compared with a naive baseline that ranks by mean points in the
   last 5 competitions. 95% bootstrap confidence intervals (resampling
   test competitions) show whether the improvement is real.

   Forecast
   --------
   Every model is refitted on all competitions, applied to all
   realistic starters for Engelberg on 20 Dec 2026, and the ensemble
   order gives the predicted top 5.

5. CODE
   Requirements: python 3.9+, pandas, numpy, scikit-learn.
   Run:  python3 data_scraper.py   (rebuilds data/jumps_detailed.csv from the results PDFs)
         python3 elo_system.py     (from this folder)
=====================================================================
"""

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LassoCV, LogisticRegressionCV
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")  # silence version-specific sklearn/scipy notices

DATA = Path(__file__).resolve().parent / "data"
TARGET_VENUE = "Engelberg (SUI)"
TARGET_DATE = pd.Timestamp("2026-12-20")
TARGET_SEASON = 2027          # FIS labels a season by the year it ends
TEST_FROM_SEASON = 2026       # validation: train < 2026, test >= 2026
RANDOM_STATE = 42
MIN_RECENT_SCORES = 1         # starter rule: scored in >= 1 of last 6 competitions
ELO_START, ELO_K = 1500.0, 32.0
HALF_FAST, HALF_SLOW = 3, 10  # half-lives (in competitions) for the weighted averages

WC_POINTS = [100, 80, 60, 50, 45, 40, 36, 32, 29, 26, 24, 22, 20, 18, 16,
             15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1]

FEATURES = ["elo", "ewm_fast", "ewm_slow", "large_ewm", "season_avg",
            "venue_avg", "venue_first", "same_weekend", "has_same_weekend",
            "last_points", "r1_pct", "age"]
MODELS = ["LASSO", "Logistic", "Forest"]


# ------------------------------------------------------------------
# 1. Load data
# ------------------------------------------------------------------
def load_data():
    races = pd.read_csv(DATA / "races.csv", parse_dates=["date"])
    results = pd.read_csv(DATA / "results.csv")
    athletes = pd.read_csv(DATA / "athletes.csv")
    results["points"] = results["rank"].apply(lambda r: WC_POINTS[r - 1] if r <= 30 else 0)
    races = races.sort_values(["date", "raceid"]).reset_index(drop=True)
    return races, results, athletes, load_round1(athletes)


def load_round1(athletes):
    """1st-round points of each jumper as a share of the best 1st-round jump, per competition."""
    jumps = pd.read_csv(DATA / "jumps_detailed.csv").dropna(subset=["raceid", "name"])
    r1 = jumps[jumps["round"] == 1].copy()
    r1["raceid"] = r1["raceid"].astype(int)
    r1["fiscode"] = r1["name"].str.upper().map(dict(zip(athletes["name"].str.upper(), athletes["fiscode"])))
    r1 = r1.dropna(subset=["fiscode"])  # jumpers never in a top 30 are not in athletes.csv
    r1["r1_pct"] = r1["round_pts"] / r1.groupby("raceid")["round_pts"].transform("max")
    return {rid: dict(zip(g["fiscode"].astype(int), g["r1_pct"])) for rid, g in r1.groupby("raceid")}


# ------------------------------------------------------------------
# 2. Feature engineering: walk through competitions in date order
# ------------------------------------------------------------------
def ewm_update(old, x, half_life):
    """Exponentially weighted mean: the newest value gets weight a, the history 1-a."""
    a = 1 - 0.5 ** (1 / half_life)
    return x if old is None else a * x + (1 - a) * old


class JumperState:
    """Everything we know about one jumper at a given moment."""
    def __init__(self):
        self.elo = ELO_START
        self.ewm_fast = self.ewm_slow = self.large_ewm = None
        self.scored_flags = []      # 1/0 for every competition since his first score
        self.season_pts = {}        # season -> list of points
        self.venue_pts = {}         # venue -> list of (date, points)
        self.last_points = 0.0
        self.r1_pct = None          # weighted 1st-round score share (None = no jump data yet)
        self.started = False

    def is_starter(self):
        return self.started and sum(self.scored_flags[-6:]) >= MIN_RECENT_SCORES


def snapshot(state, fis, race, born):
    """Features for one jumper just before `race`, taken from his state."""
    visits = state.venue_pts.get(race["venue"], [])
    weekend = [p for d, p in visits if (race["date"] - d).days <= 3]
    earlier = [p for d, p in visits if (race["date"] - d).days > 3]
    season = state.season_pts.get(race["season"], [])
    return {
        "fiscode": fis,
        "elo": state.elo,
        "ewm_fast": state.ewm_fast,
        "ewm_slow": state.ewm_slow,
        "large_ewm": state.large_ewm if state.large_ewm is not None else state.ewm_slow,
        "season_avg": np.mean(season) if season else 0.0,
        "venue_avg": np.mean(earlier) if earlier else state.ewm_slow,
        "venue_first": 0 if earlier else 1,
        "same_weekend": weekend[-1] if weekend else 0.0,
        "has_same_weekend": 1 if weekend else 0,
        "last_points": state.last_points,
        "r1_pct": np.nan if state.r1_pct is None else state.r1_pct,
        "age": race["date"].year - born,
    }


def update_states(states, race, res, round1):
    """Update every jumper's state with the result of `race`."""
    for f, share in round1.get(race["raceid"], {}).items():
        s = states.setdefault(f, JumperState())
        s.r1_pct = ewm_update(s.r1_pct, share, HALF_FAST)
    pts = dict(zip(res["fiscode"], res["points"]))
    ranks = dict(zip(res["fiscode"], res["rank"]))
    # Elo: compare every pair of jumpers in the top 30
    fis = list(ranks)
    ratings = {f: states.setdefault(f, JumperState()).elo for f in fis}
    delta = {f: 0.0 for f in fis}
    for i, a in enumerate(fis):
        for b in fis[i + 1:]:
            expected_a = 1 / (1 + 10 ** ((ratings[b] - ratings[a]) / 400))
            actual_a = 1.0 if ranks[a] < ranks[b] else 0.5 if ranks[a] == ranks[b] else 0.0
            delta[a] += actual_a - expected_a
            delta[b] -= actual_a - expected_a
    k = ELO_K / max(len(fis) - 1, 1)
    for f in fis:
        states[f].elo += k * delta[f]
    # Point-based states for every jumper whose career has started
    for f, s in states.items():
        if f not in pts and not s.started:
            continue
        s.started = True
        p = float(pts.get(f, 0))
        s.ewm_fast = ewm_update(s.ewm_fast, p, HALF_FAST)
        s.ewm_slow = ewm_update(s.ewm_slow, p, HALF_SLOW)
        if race["hill"] == "Large":
            s.large_ewm = ewm_update(s.large_ewm, p, HALF_FAST)
        s.scored_flags.append(1 if f in pts else 0)
        s.season_pts.setdefault(race["season"], []).append(p)
        s.venue_pts.setdefault(race["venue"], []).append((race["date"], p))
        s.last_points = p


def build_dataset(races, results, athletes, round1, target):
    """Training rows for every competition, plus feature rows for the target race."""
    born = dict(zip(athletes["fiscode"], athletes["born"]))
    states, rows = {}, []
    for _, race in races.iterrows():
        res = results[results["raceid"] == race["raceid"]]
        pts = dict(zip(res["fiscode"], res["points"]))
        rk = dict(zip(res["fiscode"], res["rank"]))
        for f, s in states.items():
            if s.is_starter():
                row = snapshot(s, f, race, born[f])
                row.update(raceid=race["raceid"], season=race["season"], date=race["date"],
                           points=pts.get(f, 0), rank=rk.get(f, 99))
                rows.append(row)
        update_states(states, race, res, round1)
    data = pd.DataFrame(rows)
    data["top5"] = (data["rank"] <= 5).astype(int)
    data = data[data["season"] > races["season"].min()].reset_index(drop=True)  # first season = warm-up
    cand = pd.DataFrame([snapshot(s, f, target, born[f]) for f, s in states.items() if s.is_starter()])
    fill = data["r1_pct"].median()  # jumpers without jump data yet
    data["r1_pct"] = data["r1_pct"].fillna(fill)
    cand["r1_pct"] = cand["r1_pct"].fillna(fill)
    return data, cand


def add_baseline(data, results, races):
    """Naive baseline feature: mean World Cup points in the last 5 competitions."""
    grid = races[["raceid"]].merge(results[["raceid", "fiscode", "points"]], how="left")
    wide = grid.pivot_table(index="raceid", columns="fiscode", values="points", fill_value=0)
    wide = wide.reindex(races["raceid"]).fillna(0)
    last5 = wide.shift(1).rolling(5, min_periods=1).mean()
    long = last5.stack().rename("form_last5").reset_index()
    return data.merge(long, on=["raceid", "fiscode"], how="left").fillna({"form_last5": 0})


# ------------------------------------------------------------------
# 3. Models
# ------------------------------------------------------------------
def time_splits(train, n_splits=5):
    """Forward-chaining CV folds grouped by competition."""
    order = train.sort_values(["date", "raceid"])["raceid"].drop_duplicates().to_numpy()
    return [(np.where(train["raceid"].isin(order[tr]))[0], np.where(train["raceid"].isin(order[va]))[0])
            for tr, va in TimeSeriesSplit(n_splits=n_splits).split(order)]


def fit_models(train):
    train = train.reset_index(drop=True)
    scaler = StandardScaler().fit(train[FEATURES])
    X = scaler.transform(train[FEATURES])
    cv = time_splits(train)
    models = {
        "LASSO": LassoCV(cv=cv, max_iter=20000).fit(X, train["points"]),
        "Logistic": LogisticRegressionCV(Cs=10, cv=cv, max_iter=5000,
                                         scoring="neg_log_loss").fit(X, train["top5"]),
        "Forest": RandomForestRegressor(n_estimators=400, min_samples_leaf=20, max_features=0.5,
                                        random_state=RANDOM_STATE, n_jobs=-1).fit(X, train["points"]),
    }
    return scaler, models


def predict(scaler, models, df, group):
    """One score per model (higher = better) and the ensemble (mean rank, negated)."""
    X = scaler.transform(df[FEATURES])
    out = df.copy()
    out["LASSO"] = models["LASSO"].predict(X)
    out["Logistic"] = models["Logistic"].predict_proba(X)[:, 1]
    out["Forest"] = models["Forest"].predict(X)
    out["Ensemble"] = -sum(out.groupby(group)[m].rank(ascending=False) for m in MODELS) / len(MODELS)
    return out


def top5_score(pred_order, actual_ranks):
    """Assignment scoring: 2 for exact place, 1 if in actual top 5 but wrong place."""
    score = 0
    for place, fis in enumerate(pred_order[:5], start=1):
        r = actual_ranks.get(fis, 99)
        if r <= 5:
            score += 2 if r == place else 1
    return score


def evaluate(data):
    train = data[data["season"] < TEST_FROM_SEASON]
    test = data[data["season"] >= TEST_FROM_SEASON]
    scaler, models = fit_models(train)
    pred = predict(scaler, models, test, test["raceid"])
    pred["Baseline"] = pred["form_last5"]
    names = ["Baseline"] + MODELS + ["Ensemble"]
    scores = {m: [] for m in names}
    for _, g in pred.groupby("raceid"):
        actual = dict(zip(g["fiscode"], g["rank"]))
        for m in names:
            scores[m].append(top5_score(g.sort_values(m, ascending=False)["fiscode"].tolist(), actual))
    scores = {m: np.array(v) for m, v in scores.items()}
    n = len(scores["Baseline"])
    boot = np.random.default_rng(RANDOM_STATE).integers(0, n, size=(5000, n))
    print(f"Validation on {n} competitions (2025/26 and 2026/27), assignment score out of 10")
    print(f"  {'model':9s}  mean   95% CI of mean   gain vs baseline (95% CI)")
    for m in names:
        ci = np.percentile(scores[m][boot].mean(1), [2.5, 97.5])
        gain = (scores[m] - scores["Baseline"])[boot].mean(1)
        gci = np.percentile(gain, [2.5, 97.5])
        gtxt = "" if m == "Baseline" else f"{scores[m].mean() - scores['Baseline'].mean():+.2f} ({gci[0]:+.2f} to {gci[1]:+.2f})"
        print(f"  {m:9s} {scores[m].mean():5.2f}   {ci[0]:.2f} to {ci[1]:.2f}     {gtxt}")
    print(f"\n  LASSO alpha (CV) {models['LASSO'].alpha_:.4f} | Logistic C (CV) {models['Logistic'].C_[0]:.4f}")
    print("  Standardised coefficients and random forest importance:")
    print(f"    {'feature':17s} {'LASSO':>7s} {'Logistic':>9s} {'Forest':>7s}")
    for i, f in enumerate(FEATURES):
        print(f"    {f:17s} {models['LASSO'].coef_[i]:7.2f} {models['Logistic'].coef_[0][i]:9.2f} "
              f"{models['Forest'].feature_importances_[i]:7.3f}")
    return scores


# ------------------------------------------------------------------
# 4. Forecast Engelberg
# ------------------------------------------------------------------
def forecast(data, cand, races, athletes):
    scaler, models = fit_models(data)
    pred = predict(scaler, models, cand, pd.Series(0, index=cand.index))
    pred = pred.merge(athletes, on="fiscode").sort_values("Ensemble", ascending=False).reset_index(drop=True)
    pred.index += 1
    print("\nForecast for", TARGET_VENUE, TARGET_DATE.date(),
          "(using results up to", races["date"].max().date(), ")")
    show = pred[["name", "nation", "LASSO", "Logistic", "Forest", "elo", "ewm_fast", "same_weekend"]].head(10)
    show = show.rename(columns={"LASSO": "pts_LASSO", "Logistic": "P_top5", "Forest": "pts_RF"})
    print(show.round(2).to_string())
    print("\nPREDICTED TOP 5 (ensemble)")
    for place, row in pred.head(5).iterrows():
        print(f"  {place}. {row['name']} ({row['nation']})")
    return pred


if __name__ == "__main__":
    races, results, athletes, round1 = load_data()
    target = pd.Series({"date": TARGET_DATE, "season": TARGET_SEASON, "venue": TARGET_VENUE, "hill": "Large"})
    data, cand = build_dataset(races, results, athletes, round1, target)
    data = add_baseline(data, results, races)
    print(f"Training rows: {len(data)} from {data['raceid'].nunique()} competitions\n")
    evaluate(data)
    forecast(data, cand, races, athletes)