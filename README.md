# Diamond Forecaster

A Streamlit app that forecasts MLB games. It downloads public MLB game data, builds team features, and trains two simple models: one predicts whether the home team wins, and the other predicts whether any run scores in the first inning.

There's no public deployment. It runs locally.

## What it does

- Downloads 2024–2026 game data from the public MLB Stats API.
- Builds a "replay" of the 2026 season. The models retrain monthly on earlier games only, so every replayed prediction uses data from before that game.
- Has pages for the 2026 season, model performance (with calibration plots), a matchup explorer, and today's games.
- Saves live predictions before first pitch and scores them after the games finish.
- Optionally imports a Statcast CSV for browsing players.

The models are two logistic regressions on trailing 30-game team stats: win rate, runs scored and allowed, and first-inning scoring rate. `SETUP-NOTES.md` covers the full method and its limitations.

## Tech stack

Python, Streamlit, pandas, NumPy, scikit-learn, requests, joblib, SQLite.

## Run it

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

Then open the local address Streamlit prints. Downloaded data goes into `data/`, which isn't committed.

## How AI was used

An AI coding assistant built the app from Jacob's spec. Jacob defined the models, the no-lookahead rules and the limitations, and reviewed the code.
