# Diamond Forecast — runnable starter

## Local launch (macOS/zsh)
Unzip this folder, then open a terminal in it:

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
python3 -m streamlit run app.py
```

Open the localhost address printed by Streamlit. Leave the server running while using the local website. Control-C stops it. For later launches activate the environment and run the last command again.

## First run
1. Setup: download 2024–2026 game data (network required).
2. Build the 2026 replay. This also saves game features.
3. Open 2026 Season, Performance, and Matchup Explorer.
4. Optionally import your Statcast CSV and use Player Explorer.
5. Games: load today's games; save a prediction before its scheduled start.
6. Performance: select live predictions and refresh results after games finish.
7. After updating game records, rebuild features before making new predictions.

## What this model actually does
Two logistic regression classifiers: home win and any first-inning run. Inputs are trailing-30-game team win rate, runs scored/allowed, and frequency of games with any first-inning run. Five-game prior smoothing is applied. Features exclude all results from the current date. Replay models retrain monthly using only earlier completed games. No random train/test split. Opening-day replay requires earlier seasons.

The first-inning target is either team scoring, NOT both teams scoring. Predictions are uncalibrated logistic probabilities; calibration plots diagnose their behavior but do not certify them. All hyperparameters are fixed. Do not repeatedly tune against the displayed 2026 test results and then present them as an untouched test.

## Limitations — read before publishing
- Starter baseline, not the full individual hitter/pitcher model. Pitcher names are display-only. Imported Statcast is browser-only.
- No projected/confirmed lineups, handedness features, pitch-mix interactions, weather, park adjustment, bullpen availability, expected runs, or future similar-game comparison yet.
- Regular season only. Incomplete games/ties are excluded; missing first-inning labels excluded per target. Missing API linescores can reduce coverage.
- Historical labels come from current API records, not archived pregame snapshots. Replay has strictly prior-date team features, but is not a time-stamped forecast published in 2026. Corrections/rescheduled-game edge cases may affect data chronology.
- Live saves use a conservative scheduled-start gate. Actual delayed starts are not supported. SQLite preserves every version; latest saved pre-start version is official. Repeated reruns never overwrite versions. Predicted starter labels are saved but not model inputs.
- Similarity uses earlier replay games only. It is descriptive and can be noisy. It has not been validated as a forecasting strategy.
- Remote logos are OFF by default. Verify asset/data permissions before enabling or distributing. This is not an MLB-endorsed application.
- API schema and endpoint availability may change. Errors are displayed; retry a failed download. Network requests cannot be tested in the code-generation environment.
- Full-season CSV player scans can be slow and memory-heavy. No upload row-limit beyond Streamlit settings. Use local files for very large datasets.
- This starter has no authentication. Run privately. Do not expose upload/write operations publicly without adding access controls.
- Streamlit hosted filesystems are not durable databases. Use managed persistent storage before relying on hosted prediction history. Do not commit private data, models, or credentials.

## Planned next phase
Build plate-appearance tables keyed by game_id/player ID; retain last pitch of each plate appearance. Derive lagged hitter/pitcher features, handedness splits, pitch-mix interactions and sample sizes. Join historical actual lineups and pregame archived roster snapshots. Train/test chronologically, add calibration trained only on earlier data, freeze a final holdout, then release player-aware models with a new model ID. Add a prospective 2027 similar-game panel, expected runs, and official pregame snapshot policy.

## Deployment
For a demo, commit app.py, core.py and requirements.txt to a private GitHub repository and deploy app.py with Streamlit Community Cloud. Historical downloads/replays can be expensive; precompute them locally. Add durable storage and authentication for a reliable shared/live app.
