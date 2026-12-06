from datetime import date
from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.preprocessing import StandardScaler
import core

st.set_page_config(page_title="Diamond Forecast", page_icon="⚾", layout="wide")
st.title("⚾ Diamond Forecast")
st.caption("Team-form baseline • Historical replay • Live prediction ledger • Player explorer")
page = st.sidebar.radio("Pages", ["Setup", "2026 Season", "Games", "Performance", "Matchup Explorer", "Player Explorer"])
st.sidebar.warning("Baseline only: predictions do not yet use individual pitchers, lineups, Statcast or bullpen availability.")
logos = st.sidebar.checkbox("Show remote MLB logos", value=False)
st.sidebar.caption("Enable only if your use of the image assets is permitted. Text fallbacks remain available.")
games = core.load_games()

def team_header(name, team_id):
    if logos:
        st.image(f"https://www.mlbstatic.com/team-logos/{int(team_id)}.svg", width=75)
    st.subheader(name)

def replay(year=2026):
    p = core.DATA / f"backtest_{year}.csv"
    return pd.read_csv(p) if p.exists() else pd.DataFrame()

def show_metrics(df, target):
    m = core.metrics(df, target)
    if m is None:
        st.info("No settled predictions available.")
        return
    cols = st.columns(4)
    cols[0].metric("Correct picks", f"{m['correct']} / {m['picks']}")
    cols[1].metric("Accuracy", f"{m['accuracy']:.1%}")
    cols[2].metric("Brier score ↓", f"{m['brier']:.3f}")
    cols[3].metric("Log loss ↓", f"{m['logloss']:.3f}")
    d = df.dropna(subset=[target, "p_"+target]).copy()
    if target == "home_win":
        d["probability"] = np.maximum(d.p_home_win, 1-d.p_home_win)
        d["observed"] = ((d.p_home_win > .5).astype(int) == d.home_win).astype(int)
        label = "Predicted winner confidence (exactly 50% omitted)"
        d = d[d.p_home_win != .5]
        bins = [.5,.6,.7,.8,.9,1.000001]
    else:
        d["probability"], d["observed"] = d.p_first_run, d.first_run
        label = "Probability of any first-inning run"
        bins = np.linspace(0,1.000001,11)
    d["bucket"] = pd.cut(d.probability, bins, right=False)
    table = d.groupby("bucket", observed=True).agg(games=("observed","size"),
                  predicted=("probability","mean"), actual=("observed","mean"))
    table.index = table.index.astype(str)
    st.caption(label)
    st.dataframe(table, use_container_width=True)
    st.line_chart(table[["predicted", "actual"]])
    y = df[target].dropna()
    if len(y):
        st.caption(f"Descriptive majority-outcome accuracy in this evaluation sample: {max(y.mean(), 1-y.mean()):.1%}. Not a pregame forecasting baseline.")

if page == "Setup":
    st.markdown("### 1. Download historical regular-season game data")
    st.write("Default: 2024–2026. Earlier seasons provide training data for opening day 2026. Requests may take several minutes.")
    c1,c2 = st.columns(2)
    first=c1.number_input("First season", 2015, 2035, 2024)
    last=c2.number_input("Last season", 2015, 2035, 2026)
    if st.button("Download / refresh game data"):
        if first > last:
            st.error("First season must not exceed last season.")
        else:
            status=st.empty()
            try:
                with st.spinner("Downloading MLB game records…"):
                    df=core.download_seasons(first,last,status.info)
                st.success(f"Saved {len(df):,} games. Reopen pages to see updated data.")
            except Exception as e:
                st.error(str(e))
    st.markdown("### 2. Run a historical replay")
    year=st.number_input("Replay season",2015,2035,2026)
    if st.button("Build replay predictions"):
        if games.empty:
            st.error("Download game data first.")
        else:
            status=st.empty()
            try:
                with st.spinner("Building strictly prior-date features and monthly walk-forward models…"):
                    features=core.make_features(games)
                    features.to_csv(core.DATA / "features.csv",index=False)
                    result=core.backtest(features,year,status.info)
                st.success(f"Evaluated {len(result):,} completed games. Open the Season page.")
            except Exception as e:
                st.error(str(e))
    st.markdown("### 3. Import your Statcast CSV (optional)")
    st.write("This powers a pitch-data browser only. It does not change the baseline prediction model.")
    upload=st.file_uploader("Statcast CSV",type="csv")
    if upload and st.button("Import Statcast"):
        p=core.DATA / "statcast.csv"
        with open(p,"wb") as f:
            f.write(upload.getbuffer())
        st.success("Saved. Open Player Explorer.")

elif page == "2026 Season":
    year=st.number_input("Season",2015,2035,2026)
    df=replay(year)
    st.header(f"{year} Season Replay")
    st.caption("Historical estimates, not forecasts actually published in that season. Models refit monthly; inputs exclude all games on the prediction date.")
    if df.empty:
        st.info("Run the replay on Setup first.")
    else:
        teams=sorted(set(df.home)|set(df.away))
        team=st.selectbox("Team",["All"]+teams)
        if team != "All":
            df=df[(df.home==team)|(df.away==team)]
        months=sorted(df.date.str[:7].unique())
        month=st.selectbox("Month",["All"]+months)
        if month != "All": df=df[df.date.str.startswith(month)]
        hide=st.checkbox("Hide actual results")
        df=df.copy()
        df["predicted_winner"]=np.where(df.p_home_win>.5,df.home,np.where(df.p_home_win<.5,df.away,"No pick"))
        df["winner_probability"]=np.maximum(df.p_home_win,1-df.p_home_win)
        df["correct"]=np.where(df.p_home_win==.5,None,(df.p_home_win>.5).astype(int)==df.home_win)
        cols=["game_id","date","away","home","predicted_winner","winner_probability","p_first_run"]
        if not hide: cols += ["home_runs","away_runs","first_run","correct"]
        st.dataframe(df[cols],hide_index=True,use_container_width=True)
        st.download_button("Export displayed games",df[cols].to_csv(index=False),f"replay_{year}.csv","text/csv")
        if not hide:
            show_metrics(df,"home_win")

elif page == "Games":
    selected=st.date_input("Game date",date.today())
    st.caption("Future dates show scheduled games only if MLB has published them. Probable pitchers are informational and are NOT model inputs.")
    if st.button("Load games"):
        try:
            st.session_state["daily"]=core.schedule(selected,selected)
        except Exception as e: st.error(str(e))
    daily=st.session_state.get("daily",pd.DataFrame())
    if daily.empty:
        st.info("Select a date and load games.")
    elif not (core.DATA / "features.csv").exists():
        st.info("Build historical features through Setup first.")
    else:
        features=pd.read_csv(core.DATA / "features.csv")
        for _,g in daily.iterrows():
            with st.container(border=True):
                left,right=st.columns(2)
                with left:
                    team_header(g.away,g.away_id)
                    st.caption(g.away_pitcher)
                with right:
                    team_header(g.home,g.home_id)
                    st.caption(g.home_pitcher)
                st.caption(f"{g.status} • {g.start}")
                # Exclude same-date results and train only on historical labeled games.
                prior=games[(games.final==True)&(games.date<g.date)]
                train=features[(features.final==True)&(features.date<g.date)]
                try:
                    models=core.fit_models(train)
                    r=g.to_dict()
                    r.update(dict(zip(core.FEATURES,core.form(prior,g.home_id)+core.form(prior,g.away_id))))
                    X=pd.DataFrame([r])[core.FEATURES]
                    for target,model in models.items(): r["p_"+target]=float(model.predict_proba(X)[0,1])
                    r["training_cutoff"]=train.date.max()
                    r["model_id"]=core.fingerprint(train)
                    r["mode"]="live"
                    st.write(f"Home win: {r['p_home_win']:.1%} | Any first-inning run: {r['p_first_run']:.1%}")
                    st.caption(f"Training through {r['training_cutoff']} • Model {r['model_id']}")
                    if st.button("Save timestamped prediction",key=f"save_{g.game_id}"):
                        core.save_live(r)
                        st.success("Saved immutable prediction version.")
                except Exception as e: st.warning(str(e))

elif page == "Performance":
    mode=st.radio("Evaluation source",["Historical replay","Saved live predictions"],horizontal=True)
    if mode=="Historical replay":
        df=replay(st.number_input("Season",2015,2035,2026))
    else:
        if st.button("Refresh results for saved games"):
            old=core.live_records(games)
            if not old.empty:
                try:
                    fresh=core.schedule(old.date.min(),old.date.max())
                    if not fresh.empty:
                        merged=pd.concat([games,fresh]).drop_duplicates("game_id",keep="last")
                        merged.to_csv(core.DATA / "games.csv",index=False)
                        games=merged
                        st.success("Results refreshed. Rebuild features in Setup before forecasting with the refreshed history.")
                except Exception as e: st.error(str(e))
        df=core.live_records(games)
        st.caption("One official record per game: latest saved pre-start prediction. Historical replay is never counted here. Predictions cannot be saved once scheduled start has passed.")
    target=st.selectbox("Prediction target",["home_win","first_run"])
    if df.empty: st.info("No predictions yet.")
    else:
        show_metrics(df,target)
        st.dataframe(df,hide_index=True,use_container_width=True)

elif page == "Matchup Explorer":
    st.header("Similar historical matchups")
    st.caption("Similarity uses team-form features only. The example outcomes are descriptive, not an independent prediction model.")
    df=replay(2026)
    if df.empty: st.info("Build the 2026 replay first.")
    else:
        options={int(r.game_id):f"{r.date}: {r.away} at {r.home}" for _,r in df.iterrows()}
        gid=st.selectbox("Historical matchup",list(options),format_func=lambda i: options[i])
        query=df[df.game_id==gid].iloc[0]
        candidates=df[df.date<query.date].copy()
        n=st.slider("Maximum examples",5,50,20)
        if candidates.empty:
            st.info("No earlier replay games available.")
        else:
            scaler=StandardScaler().fit(candidates[core.FEATURES])
            a=scaler.transform(candidates[core.FEATURES])
            b=scaler.transform(pd.DataFrame([query])[core.FEATURES])[0]
            candidates["distance"]=np.linalg.norm(a-b,axis=1)
            matched=candidates.nsmallest(n,"distance")
            st.write(f"{len(matched)} earlier games • Home wins {matched.home_win.mean():.1%} • Any first-inning run {matched.first_run.mean():.1%}")
            st.dataframe(matched[["date","away","home","distance","home_runs","away_runs","first_run"]],hide_index=True)
            st.write("Similarity inputs",{f:round(float(query[f]),3) for f in core.FEATURES})

elif page == "Player Explorer":
    st.header("Players and statistics")
    season=st.number_input("Player season",2015,2035,2026)
    if games.empty: st.info("Download games to populate teams.")
    else:
        teams=pd.concat([games[["home_id","home"]].rename(columns={"home_id":"id","home":"name"}),
                         games[["away_id","away"]].rename(columns={"away_id":"id","away":"name"})]).drop_duplicates("id").sort_values("name")
        names=dict(zip(teams.id,teams.name))
        team=st.selectbox("Team",list(names),format_func=lambda i:names[i])
        try:
            @st.cache_data(ttl=3600)
            def cached_roster(t,s): return core.roster(t,s)
            roster=cached_roster(team,season)
            st.dataframe(roster,hide_index=True)
            if not roster.empty:
                labels=dict(zip(roster.player_id,roster.name+" ("+roster.position+")"))
                player=st.selectbox("Player",list(labels),format_func=lambda i:labels[i])
                if st.button("Load season statistics"):
                    st.session_state["player_stats"]=(player,season,core.player_stats(player,season))
                cached=st.session_state.get("player_stats")
                if cached and cached[:2]==(player,season):
                    for stats in cached[2]:
                        st.subheader(stats.get("group","Statistics"))
                        st.json(stats)
                p=core.DATA / "statcast.csv"
                if p.exists() and st.button("Find this player in imported Statcast"):
                    matches=[]
                    for chunk in pd.read_csv(p,chunksize=100000,low_memory=False):
                        mask=pd.Series(False,index=chunk.index)
                        for col in ["batter","pitcher"]:
                            if col in chunk: mask |= pd.to_numeric(chunk[col],errors="coerce").eq(player)
                        matches.append(chunk[mask])
                    result=pd.concat(matches) if matches else pd.DataFrame()
                    st.write(f"{len(result):,} pitch records in imported file (all imported dates)")
                    st.dataframe(result.head(1000),use_container_width=True)
                    st.download_button("Export player pitches",result.to_csv(index=False),"player_pitches.csv","text/csv")
        except Exception as e: st.error(str(e))
