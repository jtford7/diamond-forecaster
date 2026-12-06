from pathlib import Path
from datetime import datetime, timezone
import json, sqlite3, hashlib
import requests
import pandas as pd
import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss

DATA = Path("data")
DATA.mkdir(exist_ok=True)
API = "https://statsapi.mlb.com/api/v1"
FEATURES = ["h_win", "h_rs", "h_ra", "h_first", "a_win", "a_rs", "a_ra", "a_first"]
VERSION = "team-form-logistic-v1"

def get(path, params=None):
    r = requests.get(API + path, params=params, timeout=60)
    r.raise_for_status()
    return r.json()

def schedule(start, end):
    obj = get("/schedule", {"sportId": 1, "startDate": str(start), "endDate": str(end),
                            "hydrate": "linescore,probablePitcher"})
    rows = []
    for day in obj.get("dates", []):
        for g in day.get("games", []):
            if g.get("gameType") != "R":
                continue
            h, a = g["teams"]["home"], g["teams"]["away"]
            final = g["status"].get("abstractGameState") == "Final"
            innings = g.get("linescore", {}).get("innings", [])
            first = next((i for i in innings if i.get("num") == 1), {})
            hr, ar = first.get("home", {}).get("runs"), first.get("away", {}).get("runs")
            hs, ass = h.get("score"), a.get("score")
            completed = final and hs is not None and ass is not None and hs != ass
            rows.append(dict(game_id=g["gamePk"], date=g.get("officialDate", day["date"]),
                start=g["gameDate"], home_id=h["team"]["id"], away_id=a["team"]["id"],
                home=h["team"]["name"], away=a["team"]["name"],
                home_pitcher=h.get("probablePitcher", {}).get("fullName", "Unknown"),
                away_pitcher=a.get("probablePitcher", {}).get("fullName", "Unknown"),
                status=g["status"].get("detailedState", "Unknown"), final=completed,
                home_runs=hs if completed else np.nan, away_runs=ass if completed else np.nan,
                home_win=int(hs > ass) if completed else np.nan,
                first_run=int(hr + ar > 0) if completed and hr is not None and ar is not None else np.nan))
    return pd.DataFrame(rows)

def download_seasons(first, last, progress=None):
    parts = []
    for year in range(first, last + 1):
        for month in range(3, 12):
            start = pd.Timestamp(year, month, 1)
            end = start + pd.offsets.MonthEnd(0)
            chunk = schedule(start.date(), end.date())
            if not chunk.empty:
                parts.append(chunk)
            if progress:
                progress(f"Downloaded {year}-{month:02}")
    if not parts:
        raise ValueError("No regular-season games returned.")
    df = pd.concat(parts).drop_duplicates("game_id").sort_values(["date", "game_id"])
    df.to_csv(DATA / "games.csv", index=False)
    return df

def load_games():
    p = DATA / "games.csv"
    if not p.exists():
        return pd.DataFrame()
    return pd.read_csv(p)

def form(prior, team):
    games = prior[(prior.home_id == team) | (prior.away_id == team)].sort_values(["date", "game_id"]).tail(30)
    if games.empty:
        return [.5, 4.5, 4.5, .5]
    home = games.home_id == team
    wins = np.where(home, games.home_win, 1 - games.home_win)
    scored = np.where(home, games.home_runs, games.away_runs)
    allowed = np.where(home, games.away_runs, games.home_runs)
    # Five-game prior smooths small samples; first_run is any-team scoring.
    n = len(games)
    first = games.first_run.dropna()
    return [(wins.sum()+2.5)/(n+5), (scored.sum()+22.5)/(n+5),
            (allowed.sum()+22.5)/(n+5), (first.sum()+2.5)/(len(first)+5)]

def make_features(games):
    completed = games[games.final == True].copy()
    rows = []
    for day, group in games.sort_values(["date", "game_id"]).groupby("date", sort=True):
        # Exclude the entire current date, including doubleheader results.
        prior = completed[completed.date < day]
        teams = set(group.home_id) | set(group.away_id)
        lookup = {t: form(prior, t) for t in teams}
        for _, game in group.iterrows():
            record = game.to_dict()
            record.update(dict(zip(FEATURES, lookup[game.home_id] + lookup[game.away_id])))
            rows.append(record)
    return pd.DataFrame(rows)

def fit_models(train):
    models = {}
    for target in ["home_win", "first_run"]:
        usable = train.dropna(subset=[target])
        if len(usable) < 100 or usable[target].nunique() < 2:
            raise ValueError(f"Insufficient labeled training games for {target}.")
        model = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                              LogisticRegression(C=.5, max_iter=1000))
        model.fit(usable[FEATURES], usable[target].astype(int))
        models[target] = model
    return models

def fingerprint(train):
    data = train[["game_id", *FEATURES, "home_win", "first_run"]].to_csv(index=False)
    return hashlib.sha256((VERSION+data).encode()).hexdigest()[:16]

def backtest(features, year, progress=None):
    test = features[(features.date.str[:4] == str(year)) & (features.final == True)]
    output = []
    for month, group in test.groupby(test.date.str[:7], sort=True):
        cutoff = month + "-01"
        train = features[(features.date < cutoff) & (features.final == True)]
        models = fit_models(train)
        group = group.copy()
        for target, model in models.items():
            group["p_" + target] = model.predict_proba(group[FEATURES])[:, 1]
        group["training_cutoff"] = train.date.max()
        group["model_id"] = fingerprint(train)
        group["mode"] = "historical"
        output.append(group)
        if progress:
            progress(f"Evaluated {month}: {len(group)} games")
    if not output:
        raise ValueError("No completed games for selected season.")
    result = pd.concat(output)
    result.to_csv(DATA / f"backtest_{year}.csv", index=False)
    return result

def metrics(df, target):
    usable = df.dropna(subset=[target, "p_"+target])
    if usable.empty:
        return None
    y = usable[target].astype(int)
    p = usable["p_"+target].clip(1e-6, 1-1e-6)
    picked = p != .5
    acc = accuracy_score(y[picked], (p[picked] > .5).astype(int)) if picked.any() else np.nan
    return dict(games=len(y), picks=int(picked.sum()), correct=int(((p > .5).astype(int)[picked] == y[picked]).sum()),
                accuracy=acc, brier=brier_score_loss(y, p), logloss=log_loss(y, p, labels=[0,1]))

def connection():
    c = sqlite3.connect(DATA / "predictions.sqlite")
    c.execute("CREATE TABLE IF NOT EXISTS predictions (id INTEGER PRIMARY KEY, game_id INTEGER, created TEXT, start TEXT, model_id TEXT, payload TEXT)")
    return c

def save_live(row):
    start = pd.Timestamp(row["start"])
    if start <= pd.Timestamp.now(tz="UTC") or row.get("status") != "Scheduled":
        raise ValueError("Only scheduled games before first pitch can be saved.")
    payload = json.dumps(row, default=str, allow_nan=True)
    with connection() as c:
        c.execute("INSERT INTO predictions (game_id, created, start, model_id, payload) VALUES (?, ?, ?, ?, ?)",
                  (int(row["game_id"]), datetime.now(timezone.utc).isoformat(), row["start"], row["model_id"], payload))

def live_records(games):
    with connection() as c:
        records = c.execute("SELECT game_id, created, payload FROM predictions ORDER BY created").fetchall()
    if not records:
        return pd.DataFrame()
    rows = []
    for gid, stamp, payload in records:
        r = json.loads(payload)
        r["created"] = stamp
        rows.append(r)
    df = pd.DataFrame(rows).drop_duplicates("game_id", keep="last")
    if not games.empty:
        labels = games[["game_id", "home_win", "first_run", "final"]]
        df = df.drop(columns=["home_win", "first_run", "final"], errors="ignore").merge(labels, on="game_id", how="left")
    return df

def roster(team, season):
    obj = get(f"/teams/{team}/roster", {"rosterType": "fullSeason", "season": season})
    return pd.DataFrame([dict(player_id=r["person"]["id"], name=r["person"]["fullName"],
                             position=r["position"]["abbreviation"]) for r in obj.get("roster", [])])

def player_stats(player, year):
    obj = get(f"/people/{player}/stats", {"stats": "season", "group": "hitting,pitching", "season": year})
    return [{"group": block.get("group", {}).get("displayName"), **s.get("stat", {})}
            for block in obj.get("stats", []) for s in block.get("splits", [])]
