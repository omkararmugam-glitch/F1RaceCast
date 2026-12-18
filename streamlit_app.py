"""Streamlit version of the F1 Race Predictor.

    streamlit run streamlit_app.py

Uses the same f1predict package as the FastAPI app. If no trained model exists yet
(e.g. a fresh Streamlit Community Cloud deploy) it downloads the data and trains one first.
"""
import hashlib
import importlib
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

import altair as alt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

import f1predict  # noqa: E402,F401  (sets MLflow environment defaults)

PKG = ROOT / "src" / "f1predict"
# Reload order: each module after the modules it imports.
MODULES = ["config", "weather", "data", "features", "metrics", "model", "train", "registry", "monitor", "explain",
           "simulate", "upload", "ledger", "service"]

st.set_page_config(page_title="F1 Race Predictor", page_icon="🏁", layout="wide")

TEAM = {"red-bull": "#3671C6", "ferrari": "#E8002D", "mercedes": "#27F4D2", "mclaren": "#FF8000", "aston-martin": "#229971",
        "alpine": "#0093CC", "williams": "#64C4FF", "haas": "#B6BABD", "racing-bulls": "#6692FF", "rb": "#6692FF",
        "kick-sauber": "#52E252", "audi": "#BB0A30", "cadillac": "#C9A227", "sauber": "#9B0000", "alfa-romeo": "#C92D4B",
        "alphatauri": "#4E7C9B", "toro-rosso": "#469BFF", "racing-point": "#F596C8", "force-india": "#F596C8", "renault": "#FFD800"}
color = lambda t: TEAM.get(t, "#888888")  # noqa: E731

st.markdown("""<style>
.block-container {padding-top: 1.6rem;}
div[data-testid="stMetricValue"] {font-weight: 800;}
.podium {display:flex; gap:.4rem; align-items:flex-end;}
.podium .s {flex:1; text-align:center;}
.podium .b {border-radius:8px 8px 2px 2px; color:#fff; font-weight:800; font-size:1.3rem; padding-top:.3rem;}
.podium .c {font-weight:800; letter-spacing:.04em;}
.podium .t {font-size:.75rem; opacity:.7;}
</style>""", unsafe_allow_html=True)


def code_version() -> str:
    """Hash of the f1predict source. A new deploy changes it, which rebuilds the cached predictor."""
    h = hashlib.sha256()
    for f in sorted(PKG.glob("*.py")) + sorted(PKG.glob("assets/*.csv")):
        h.update(f.read_bytes())
    return h.hexdigest()[:12]


@st.cache_resource(show_spinner=False, ttl=6 * 3600)   # rebuilt every 6 h so new race results show up
def load_app(version: str):
    """Load the package fresh for this code version. Streamlit Cloud keeps the Python process alive
    across git pushes, so without the reload it would keep serving old modules and objects."""
    mods = {}
    for name in MODULES:
        mod = importlib.import_module(f"f1predict.{name}")
        mods[name] = importlib.reload(mod)
    if mods["train"].champion_is_stale():
        with st.spinner("First start: downloading F1 data and training the model (about a minute)…"):
            mods["train"].run()
            mods["monitor"].run()
    predictor = mods["service"].Predictor()
    resolver = mods["upload"].Resolver.build(predictor.d)
    return mods, predictor, resolver


ACC = [("head_to_head_acc", "Head-to-head (which of two drivers finishes ahead)"),
       ("head_to_head_finishers_acc", "Head-to-head, finishers only"),
       ("podium_acc", "Podium yes/no, per driver"), ("points_finish_acc", "Points (top 10) yes/no, per driver"),
       ("within3_acc", "Within 3 places"), ("exact_acc", "Exact position")]


def accuracy_table(m, b):
    if "head_to_head_acc" not in m:
        return
    st.markdown("##### How often is it right?")
    st.dataframe(pd.DataFrame([{"Accuracy view": label, "Model": f"{m[k]:.1%}", "Grid only": f"{b[k]:.1%}",
                                "Difference": f"{(m[k] - b[k]) * 100:+.1f} pts"} for k, label in ACC]), hide_index=True, width="stretch")
    st.caption(f"{m['dnf_rate']:.0%} of drivers in these races retired. Retirements and incidents can't be known before the start, "
               "which caps every pre-race model.")


def podium_html(title, rows, key):
    by = {r[key]: r for r in rows if r.get(key) in (1, 2, 3)}
    h = {1: 90, 2: 66, 3: 50}
    cells = "".join(
        f"<div class='s'><div class='c'>{by[p]['code']}</div><div class='t'>{by[p]['team']}</div>"
        f"<div class='b' style='height:{h[p]}px;background:{color(by[p]['constructorId'])}'>{p}</div></div>"
        for p in (2, 1, 3) if p in by)
    return f"<div style='text-align:center;font-size:.75rem;opacity:.7;text-transform:uppercase;letter-spacing:.08em'>{title}</div><div class='podium'>{cells}</div>"


def slope_chart(rows, with_actual):
    stages = [("Grid", "grid"), ("Predicted", "predicted_position")] + ([("Actual", "actual_position")] if with_actual else [])
    long = pd.DataFrame([{"driver": r["code"], "name": r["driver"], "team": r["team"], "stage": s, "order": i, "pos": r[k],
                          "constructorId": r["constructorId"]} for r in rows for i, (s, k) in enumerate(stages)])
    teams = sorted(long.constructorId.unique())
    scale = alt.Scale(domain=teams, range=[color(t) for t in teams])
    sel = alt.selection_point(fields=["driver"], on="pointerover", empty=True)
    base = alt.Chart(long).encode(
        x=alt.X("stage:N", sort=[s for s, _ in stages], axis=alt.Axis(title=None, labelAngle=0, orient="top")),
        y=alt.Y("pos:Q", scale=alt.Scale(reverse=True, domain=[0.5, len(rows) + .5]), axis=None),
        color=alt.Color("constructorId:N", scale=scale, legend=None), detail="driver:N",
        opacity=alt.condition(sel, alt.value(1), alt.value(.12)),
        tooltip=["name", "team", "stage", "pos"])
    lines = base.mark_line(strokeWidth=2.5, interpolate="monotone")
    pts = base.mark_circle(size=50).add_params(sel)
    first = base.transform_filter(alt.datum.order == 0).mark_text(align="right", dx=-8, fontWeight="bold").encode(text="driver")
    last = base.transform_filter(alt.datum.order == len(stages) - 1).mark_text(align="left", dx=8, fontWeight="bold").encode(text="driver")
    return (lines + pts + first + last).properties(height=max(360, 19 * len(rows)))


def why(factors, k=2):
    if not factors:
        return "close to the grid"
    return " · ".join(f"{'▲' if f['effect'] > 0 else '▼'} {f['label']} ({f['effect']:+.1f})" for f in factors[:k])


def why_chart(r):
    fs = pd.DataFrame(r["factors"])
    if fs.empty:
        st.caption("No single factor moves this driver much from their grid slot.")
        return
    fs["direction"] = np.where(fs.effect > 0, "moves up", "moves down")
    st.altair_chart(alt.Chart(fs).mark_bar(cornerRadiusEnd=3).encode(
        y=alt.Y("label:N", sort="-x", title=None), x=alt.X("effect:Q", title="Places gained (+) or lost (−) vs a typical value"),
        color=alt.Color("direction:N", scale=alt.Scale(domain=["moves up", "moves down"], range=["#22c55e", "#ef4444"]), legend=None),
        tooltip=["label", alt.Tooltip("effect", format="+.2f")]).properties(height=40 * len(fs) + 30), width="stretch")


def arrow(d):
    return "–" if d == 0 else (f"▲ {d}" if d > 0 else f"▼ {-d}")


mods, p, resolver = load_app(code_version())
config, upload, read_report = mods["config"], mods["upload"], mods["service"].read_report
card = p.model_card()

with st.sidebar:
    st.markdown("## 🏁 F1 Race Predictor")
    page = st.radio("View", ["Race predictions", "Next races", "Grid builder", "Season simulator", "Test a dataset", "Model & MLOps"], label_visibility="collapsed")
    st.caption(f"Model v{card.get('model_version', '?')} · data through {card['data']['latest_year']} round {card['data']['latest_round']}")
    st.caption("Predicts each driver's finishing position and points once the starting grid is known. "
               "Data: [F1DB](https://github.com/f1db/f1db).")

# ------------------------------------------------------------------ race
if page == "Race predictions":
    c1, c2 = st.columns([1, 3])
    year = c1.selectbox("Season", p.seasons())
    races = p.races(year)
    labels = {f"R{r['round']} · {r['name']}": r["round"] for r in races}
    rnd = labels[c2.selectbox("Race", list(labels)[::-1])]
    d = p.predict_race(year, rnd)
    rows, has_actual = d["results"], d["results"][0].get("actual_position") is not None

    st.markdown(f"<div style='color:#e10600;font-weight:700;letter-spacing:.12em;font-size:.75rem'>{year} · ROUND {rnd}</div>"
                f"<h1 style='margin:0'>{d['name']} Grand Prix</h1><div style='opacity:.7'>{d['circuit']} · {d.get('date', '')}"
                f"{' · ' + str(d['laps']) + ' laps' if d.get('laps') else ''}</div>", unsafe_allow_html=True)
    if "metrics" in d:
        m = d["metrics"]
        k = st.columns(4)
        k[0].metric("Winner predicted", "Yes" if m["winner_hit"] else "No")
        k[1].metric("Podium correct", f"{round(m['podium_hit'] * 3)}/3")
        k[2].metric("Top 10 correct", f"{round(m['top10_hit'] * 10)}/10")
        k[3].metric("Avg. position error", f"{m['position_mae']:.2f}")
        st.info("The live model was retrained on every past race, including this one, so this comparison flatters it. "
                "Honest scores on races it never saw are under Model & MLOps.", icon="ℹ️")

    left, right = st.columns([2, 3])
    with left:
        a, b = st.columns(2)
        a.markdown(podium_html("Predicted", rows, "predicted_position"), unsafe_allow_html=True)
        if has_actual:
            b.markdown(podium_html("Actual", rows, "actual_position"), unsafe_allow_html=True)
            st.markdown("##### Biggest surprises")
            sur = sorted(rows, key=lambda r: -abs(r["actual_position"] - r["predicted_position"]))[:5]
            for r in sur:
                diff = r["predicted_position"] - r["actual_position"]
                st.markdown(f"**{r['code']}** predicted P{r['predicted_position']} → finished P{r['actual_position']}"
                            f"{' (retired)' if r['dnf'] else ''} &nbsp; `{arrow(diff)}`")
    with right:
        st.altair_chart(slope_chart(rows, has_actual), width="stretch")

    df = pd.DataFrame(rows)
    table = pd.DataFrame({"Pred": df.predicted_position, "Driver": df.driver, "Team": df.team, "Grid": df.grid,
                          "vs grid": [arrow(g - pp) for g, pp in zip(df.grid, df.predicted_position)], "Pred pts": df.predicted_points,
                          "Retire risk": [f"{x:.0%}" for x in df.retire_risk]})
    if has_actual:
        table["Actual"] = df.actual_position
        table["Miss"] = ["DNF" if r["dnf"] else f"{r['actual_position'] - r['predicted_position']:+d}" for r in rows]
        table["Actual pts"] = df.actual_points
    table["Why (main factors)"] = [why(r.get("factors")) for r in rows]
    st.dataframe(table, hide_index=True, width="stretch", height=36 * (len(table) + 1))
    st.markdown("##### Why? Pick a driver")
    pick = st.selectbox("Driver", [r["driver"] for r in rows], label_visibility="collapsed")
    r = next(x for x in rows if x["driver"] == pick)
    st.caption(f"{r['driver']} starts P{r['grid']} and is expected to finish around P{r['expected_finish']:.1f}. "
               "Each bar: how many places this factor is worth compared with a typical value for this race.")
    why_chart(r)

# ------------------------------------------------------------------ next races
elif page == "Next races":
    up = p.upcoming()
    if not up:
        st.info("No upcoming races in the calendar.")
        st.stop()
    labels = {f"{r['year']} R{r['round']} · {r['name']} · {r['date']}": r["raceId"] for r in up}
    pick = st.selectbox("Upcoming race", list(labels))
    with st.spinner("Predicting…"):
        d = p.predict_upcoming(labels[pick])
    rows = d["results"]
    st.markdown(f"<div style='color:#e10600;font-weight:700;letter-spacing:.12em;font-size:.75rem'>{d['year']} · ROUND {d['round']} · {d['date']}</div>"
                f"<h1 style='margin:0'>{d['name']} Grand Prix</h1><div style='opacity:.7'>{d['circuit']} · calendar: {d['source']}</div>",
                unsafe_allow_html=True)
    w = d.get("weather")
    k = st.columns(3)
    k[0].metric("Predicted winner", rows[0]["driver"])
    k[1].metric("Average retirement risk", f"{np.mean([r['retire_risk'] for r in rows]):.0%}")
    k[2].metric("Weather", f"{w['air_temp']}°C, {w['rain']} mm" if w else "no forecast yet",
                help="Open-Meteo forecast for the race window; available from about 16 days before the race")
    st.info(f"Pre-qualifying forecast: the grid is projected from each driver's last 5 starts. {d['lineup_note']}", icon="ℹ️")
    left, right = st.columns([2, 3])
    with left:
        st.markdown(podium_html("Predicted podium", rows, "predicted_position"), unsafe_allow_html=True)
    with right:
        risk = pd.DataFrame(rows).sort_values("retire_risk", ascending=False).head(6)
        teams = sorted(risk.constructorId.unique())
        st.markdown("##### Biggest retirement risks")
        st.altair_chart(alt.Chart(risk).mark_bar(cornerRadiusEnd=4).encode(
            y=alt.Y("code:N", sort="-x", title=None), x=alt.X("retire_risk:Q", title="Chance of not finishing", axis=alt.Axis(format="%")),
            color=alt.Color("constructorId:N", scale=alt.Scale(domain=teams, range=[color(t) for t in teams]), legend=None),
            tooltip=["driver", "team", alt.Tooltip("retire_risk", format=".0%")]).properties(height=220), width="stretch")
    df = pd.DataFrame(rows)
    st.dataframe(pd.DataFrame({"Pred": df.predicted_position, "Driver": df.driver, "Team": df.team, "Projected grid": df.grid,
                               "vs grid": [arrow(g - pp) for g, pp in zip(df.grid, df.predicted_position)],
                               "Pred pts": df.predicted_points, "Retire risk": [f"{x:.0%}" for x in df.retire_risk],
                               "Why (main factors)": [why(r.get("factors")) for r in rows]}),
                 hide_index=True, width="stretch", height=36 * (len(df) + 1))

    st.markdown("##### Live track record")
    st.caption("Forecasts are saved before each race (weekly, committed to git so the timestamp is provable) and scored once the result is in.")
    rec = p.live_record()
    expect = ("Back-test on 2025–26 for what to expect: pre-qualifying forecasts get head-to-head right about 77% of the time "
              "(finishers), race-day predictions with the real grid about 83%.")
    if not rec["races"]:
        st.info((f"{rec['snapshots']} forecasts saved so far (first on {rec['first_snapshot']}). " if rec["snapshots"] else "No forecasts saved yet. ")
                + "The first score appears after the next race's result is published. " + expect)
    else:
        parts = [("Pre-qualifying forecast", rec["pre_qualifying"]), ("Race-day (real grid)", rec["race_day"])]
        st.dataframe(pd.DataFrame([{"Prediction": n, "Head-to-head": f"{x['model']['head_to_head_finishers_acc']:.0%}",
                                    "Baseline": f"{x['baseline']['head_to_head_finishers_acc']:.0%} ({x['baseline_name']})",
                                    "Position error": round(x["model"]["position_mae"], 2), "Baseline error": round(x["baseline"]["position_mae"], 2),
                                    "Winner": f"{x['model']['winner_hit']:.0%}"} for n, x in parts if x]), hide_index=True, width="stretch")
        st.dataframe(pd.DataFrame([{"Race": f"{x['year']} R{x['round']} · {x['race']}", "Forecast saved": x["forecast_made"],
                                    "Predicted winner": x["predicted_winner"], "Actual winner": x["actual_winner"],
                                    "Head-to-head": f"{x['pre_qualifying']['head_to_head_finishers_acc']:.0%}"} for x in rec["races"]]),
                     hide_index=True, width="stretch")
        st.caption(f"{rec['pending']} saved race(s) still waiting for results. {expect}")

# ------------------------------------------------------------------ grid builder
elif page == "Grid builder":
    st.title("Build a starting grid")
    st.caption("Set the grid, pick a circuit, and the model predicts the race as if it were run next, using everyone's latest form.")
    ent = p.entry_list()
    drivers = {d["name"]: d for d in ent["drivers"]}
    if "order" not in st.session_state:
        st.session_state.order = list(drivers)
    c1, c2, c3, c4 = st.columns([3, 1, 1, 1])
    circuits = {c["name"]: c["circuitId"] for c in ent["circuits"]}
    names = list(circuits)
    default = next((i for i, n in enumerate(names) if circuits[n] == "monza"), 0)
    circuit = c1.selectbox("Circuit", names, index=default)
    if c2.button("Latest grid", width="stretch"):
        st.session_state.order = list(drivers)
    if c3.button("Shuffle", width="stretch"):
        random.shuffle(st.session_state.order)
    if c4.button("Reverse", width="stretch"):
        st.session_state.order = st.session_state.order[::-1]

    left, right = st.columns([2, 3])
    with left:
        st.markdown("##### Starting grid")
        st.caption("Change any slot; each driver can appear once.")
        grid_df = pd.DataFrame({"Grid": range(1, len(st.session_state.order) + 1), "Driver": st.session_state.order})
        edited = st.data_editor(grid_df, hide_index=True, width="stretch", height=36 * (len(grid_df) + 1),
                                column_config={"Grid": st.column_config.NumberColumn(disabled=True),
                                               "Driver": st.column_config.SelectboxColumn(options=list(drivers), required=True)},
                                key=f"grid-{hash(tuple(st.session_state.order))}")
    order = edited.Driver.tolist()
    with right:
        if len(set(order)) != len(order):
            dupes = sorted({x for x in order if order.count(x) > 1})
            st.error(f"Each driver can only start once. Duplicated: {', '.join(dupes)}")
        else:
            st.session_state.order = order
            res = p.predict_custom(circuits[circuit], [{"driverId": drivers[n]["driverId"], "constructorId": drivers[n]["constructorId"],
                                                        "grid": i + 1} for i, n in enumerate(order)])
            rows = res["results"]
            st.markdown(podium_html("Predicted podium", rows, "predicted_position"), unsafe_allow_html=True)
            df = pd.DataFrame(rows)
            df["label"] = df.predicted_position.astype(str) + ". " + df.code
            df["strength"] = len(df) + 1 - df.expected_finish
            teams = sorted(df.constructorId.unique())
            chart = alt.Chart(df).mark_bar(cornerRadiusEnd=4).encode(
                y=alt.Y("label:N", sort=list(df.label), title=None),
                x=alt.X("strength:Q", title="Predicted pace (longer = better expected finish)", axis=alt.Axis(labels=False)),
                color=alt.Color("constructorId:N", scale=alt.Scale(domain=teams, range=[color(t) for t in teams]), legend=None),
                tooltip=[alt.Tooltip("driver", title="Driver"), alt.Tooltip("team", title="Team"), alt.Tooltip("grid", title="Grid"),
                         alt.Tooltip("expected_finish", title="Expected finish"), alt.Tooltip("predicted_points", title="Points")])
            st.altair_chart(chart.properties(height=24 * len(df)), width="stretch")
            st.caption(f"{res['circuit']} · treated as round {res['round']} of {res['year']}")
            st.markdown("##### Why?")
            st.dataframe(pd.DataFrame([{"Pred": r["predicted_position"], "Driver": r["driver"], "Grid": r["grid"], "Main factors": why(r["factors"], 3)}
                                       for r in rows]), hide_index=True, width="stretch")

# ------------------------------------------------------------------ season simulator
elif page == "Season simulator":
    st.title("Season simulator")
    st.caption("Starts from the real standings after the chosen round and replays the rest of the calendar thousands of times: "
               "the model's expected finish for every driver, race-day randomness, retirement risk, and season-long form swings. "
               "Only data up to that round is used. Grand Prix and sprint points are simulated (no fastest-lap bonus).")
    c1, c2, c3 = st.columns([1, 3, 1])
    known = p.seasons()
    future = sorted({r["year"] for r in p.upcoming()} - set(known), reverse=True)
    year = c1.selectbox("Season", future + known)
    races = p.races(year) if year in known else []
    if races:
        rnd = c2.slider("Start after round (0 = before the season)", 0, len(races), max(1, len(races) // 2),
                        format="%d", help="the standings after this round are the starting point")
    else:
        rnd = 0
        c2.caption("Next season: pre-season odds from the announced calendar")
    n = c3.selectbox("Simulations", [1000, 2000, 5000], index=1)
    st.caption(f"After round {rnd}: {races[rnd - 1]['name']}" if rnd else
               "Before the season: last season's line-up, nobody has points yet. Driver moves for the new season are not in the data.")
    with st.spinner("Simulating…"):
        s = p.simulate(year, rnd, n)
    ds = pd.DataFrame(s["drivers"])
    lead = ds.iloc[0]
    st.subheader(f"{lead.driver}: {lead.p_champion:.0%} title chance" + (f" · {s['rounds_left']} races left" if s["rounds_left"] else ""))
    left, right = st.columns([3, 2])
    with left:
        top = ds[ds.p_champion >= 0.001].head(8) if (ds.p_champion >= 0.001).any() else ds.head(5)
        teams = sorted(top.constructorId.unique())
        st.altair_chart(alt.Chart(top).mark_bar(cornerRadiusEnd=4).encode(
            y=alt.Y("code:N", sort="-x", title=None), x=alt.X("p_champion:Q", title="Title chance", axis=alt.Axis(format="%")),
            color=alt.Color("constructorId:N", scale=alt.Scale(domain=teams, range=[color(t) for t in teams]), legend=None),
            tooltip=["driver", "team", alt.Tooltip("p_champion", format=".1%", title="Title"), alt.Tooltip("expected_points", title="Expected points")]
        ).properties(height=40 * len(top) + 30), width="stretch")
    with right:
        if s["actual_final"]:
            st.markdown("##### What actually happened")
            st.dataframe(pd.DataFrame(s["actual_final"][:5])[["position", "driver", "points"]], hide_index=True, width="stretch")
            st.caption("Back-tested on every season since 2014 from one third, half and two thirds of the way through, "
                       "the simulator's favourite became champion 72% of the time.")
        else:
            st.caption("Season not finished in the data yet.")
    st.markdown("##### Projected standings")
    st.dataframe(pd.DataFrame({"Driver": ds.driver, "Team": ds.team, "Points now": ds.points_now,
                               "Expected final": ds.expected_points.round(0).astype(int),
                               "Range (10th–90th pct)": [f"{a:.0f}–{b:.0f}" for a, b in zip(ds.points_p10, ds.points_p90)],
                               "Title": [f"{x:.1%}" if x >= 0.001 else "–" for x in ds.p_champion],
                               "Top 3": [f"{x:.0%}" if x >= 0.001 else "–" for x in ds.p_top3], "Expected wins": ds.expected_wins}),
                 hide_index=True, width="stretch")

# ------------------------------------------------------------------ dataset upload
elif page == "Test a dataset":
    UploadError = upload.UploadError

    st.title("Test the model on a dataset")
    st.caption("Upload a CSV of races. With actual results you get accuracy against the grid-only baseline; without them you get predictions to download.")
    left, right = st.columns([1, 1])
    with left:
        up = st.file_uploader("CSV file (one row per driver per race)", type=["csv", "txt"])
        sample = upload.sample_csv(p.d)
        c1, c2 = st.columns(2)
        use_sample = c1.button("Try the sample dataset", width="stretch")
        c2.download_button("Download sample CSV", sample, "f1_sample_dataset.csv", "text/csv", width="stretch")
    with right:
        st.markdown("""
| Column | |
|---|---|
| `driver` **(required)** | name, F1DB id or code: *Max Verstappen*, *max-verstappen*, *VER* |
| `grid` **(required)** | starting position |
| `finish` | actual finishing position; DNF / Ret / R = did not finish. Needed for scoring |
| `team` | team name, e.g. *Red Bull Racing* (else the driver's latest team) |
| `race` | any label that groups rows into races |
| `year`, `round`, `date` | place the race in time so only earlier history is used |
| `circuit` | track or Grand Prix name, e.g. *Monza* |
""")
    if use_sample:
        st.session_state.upload = ("f1_sample_dataset.csv", sample.encode())
    if up is not None:
        st.session_state.upload = (up.name, up.getvalue())
    if "upload" in st.session_state:
        name, raw = st.session_state.upload
        try:
            with st.spinner(f"Scoring {name}…"):
                r = upload.evaluate(raw, p.d, resolver, p.model)
        except UploadError as exc:
            st.error(f"Could not use {name}: {exc}")
            st.stop()
        st.subheader(name)
        st.caption(f"{r['n_races']} race(s) · {r['n_rows']} driver rows · "
                   + ("has actual results, so it is scored" if r["has_actual"] else "no finish column, so predictions only"))
        if r["races_in_model_training"]:
            st.warning(f"{r['races_in_model_training']} of these races are in the data the live model was trained on, so its scores on them "
                       "are optimistic. Races after the model's data cut-off are an honest test.")
        for w in r["warnings"]:
            st.info(w)
        if r["has_actual"]:
            c, b = r["model"], r["baseline"]
            fm, fb = r.get("finishers", {}).get("model", c), r.get("finishers", {}).get("baseline", b)
            k = st.columns(5)
            for col, (label, m_, b_, key, lower, fmt) in zip(k, [
                    ("Head-to-head accuracy (finishers)", c, b, "head_to_head_finishers_acc", False, "{:.0%}"),
                    ("Position error, finishers", fm, fb, "position_mae", True, "{:.2f}"),
                    ("Position error, everyone", c, b, "position_mae", True, "{:.2f}"),
                    ("Podium correct, finishers", fm, fb, "podium_hit", False, "{:.0%}"),
                    ("Winner correct", c, b, "winner_hit", False, "{:.0%}")]):
                col.metric(label, fmt.format(m_[key]), delta=f"{fmt.format(m_[key] - b_[key])} vs grid-only ({fmt.format(b_[key])})",
                           delta_color="inverse" if lower else "normal")
            rt = r.get("retirements", {"n": 0})
            st.markdown("##### Retirements, scored separately")
            if rt["n"]:
                st.caption(f"{rt['n']} cars retired ({rt['rate']:.0%} of entries). A pre-race model cannot know which car will crash or "
                           "break down, so the 'finishers' scores leave them out and re-rank everyone else. "
                           f"The retirement-risk model gave cars that retired {rt['avg_risk_retired']:.0%} average risk vs "
                           f"{rt['avg_risk_finished']:.0%} for finishers; of the {rt['n']} cars it rated riskiest, "
                           f"{rt['caught_by_risk_model']:.0%} did retire ({rt['rate']:.0%} if picked at random).")
                st.dataframe(pd.DataFrame(rt["list"][:6]).rename(columns={"race": "Race", "driver": "Driver", "grid": "Grid",
                             "predicted_position": "Predicted", "retire_risk": "Retire risk"}), hide_index=True, width="stretch")
            else:
                st.caption("No retirements in this file, so every miss is a racing miss.")
            accuracy_table(c, b)
            pr = pd.DataFrame(r["per_race"])
            pr["result"] = ["model better" if m < bm else "model worse" if m > bm else "tie" for m, bm in zip(pr.position_mae, pr.baseline_position_mae)]
            chart = alt.Chart(pr).mark_bar().encode(
                x=alt.X("race:N", sort=list(pr.race), title=None, axis=alt.Axis(labelAngle=-45)),
                y=alt.Y("position_mae:Q", title="Avg places off per driver"),
                color=alt.Color("result:N", scale=alt.Scale(domain=["model better", "model worse", "tie"], range=["#22c55e", "#e10600", "#8b93a3"]),
                                legend=alt.Legend(orient="top", title=None)),
                tooltip=["race", alt.Tooltip("position_mae", title="Model error", format=".2f"),
                         alt.Tooltip("baseline_position_mae", title="Grid-only error", format=".2f")])
            tick = alt.Chart(pr).mark_tick(color="#d0d4dc", thickness=2).encode(x=alt.X("race:N", sort=list(pr.race)), y="baseline_position_mae:Q")
            st.markdown("##### Error on each race (tick = grid-only error)")
            st.altair_chart((chart + tick).properties(height=280), width="stretch")
        preds = pd.DataFrame(r["predictions"])
        races = list(dict.fromkeys(preds.race))
        pick = st.selectbox("Race", ["All races"] + races) if len(races) > 1 else races[0]
        show = preds if pick == "All races" else preds[preds.race == pick]
        show = show.assign(likely=[f"P{a}–{b}" for a, b in zip(show.likely_from, show.likely_to)]) if "likely_from" in show else show
        st.dataframe(show.drop(columns=[c for c in ("driver_id", "team_id", "likely_from", "likely_to") if c in show]),
                     hide_index=True, width="stretch",
                     column_config={"retire_risk": st.column_config.NumberColumn("retire risk", format="percent"),
                                    "likely": st.column_config.TextColumn("likely range", help="10th–90th percentile finishing place if the car finishes")})
        st.download_button("Download predictions CSV", r["csv"], name.rsplit(".", 1)[0] + "_predictions.csv", "text/csv")

# ------------------------------------------------------------------ MLOps
else:
    st.title("How good is the model?")
    c, b = card["candidate"], card["baseline"]
    st.caption(f"Held-out test: {card['test_seasons'][0]}–{card['test_seasons'][1]}, {c['n_races']} races the model never trained on, "
               "compared with “everyone finishes where they start”.")
    k = st.columns(5)
    for col, (label, key, lower, fmt) in zip(k, [("Head-to-head accuracy (finishers)", "head_to_head_finishers_acc", False, "{:.0%}"), ("Position error", "position_mae", True, "{:.2f}"),
                                                ("Top 10 correct", "top10_hit", False, "{:.0%}"), ("Podium correct", "podium_hit", False, "{:.0%}"),
                                                ("Winner correct", "winner_hit", False, "{:.0%}")]):
        delta = c[key] - b[key]
        col.metric(label, fmt.format(c[key]), delta=(fmt.format(delta) if key != "position_mae" else f"{delta:.2f}") + " vs grid-only",
                   delta_color="inverse" if lower else "normal")

    accuracy_table(c, b)
    stages = ["Data", "Features", "Train", "Gate", "Registry", "Serve", "Monitor"]
    mon = read_report("monitoring.json") or {}
    status = {"Gate": "✅ passed" if card["gate"]["passed"] else "❌ failed", "Monitor": {"ok": "✅ ok", "warn": "⚠️ warn", "alert": "🔴 alert"}.get(mon.get("status"), "–")}
    st.markdown(" → ".join(f"**{s}** {status.get(s, '✅')}" for s in stages))

    races = pd.read_csv(config.REPORT_DIR / "test_race_metrics.csv")
    races["race"] = races.year.astype(str) + " R" + races["round"].astype(str)
    if "baseline_position_mae" in races:
        races["result"] = ["model better" if m < bm else "model worse" if m > bm else "tie" for m, bm in zip(races.position_mae, races.baseline_position_mae)]
    else:
        races["result"] = "model"
    bars = alt.Chart(races).mark_bar().encode(
        x=alt.X("race:N", sort=list(races.race), title=None, axis=alt.Axis(labelAngle=-60)),
        y=alt.Y("position_mae:Q", title="Avg places off per driver"),
        color=alt.Color("result:N", scale=alt.Scale(domain=["model better", "model worse", "tie"], range=["#22c55e", "#e10600", "#8b93a3"]),
                        legend=alt.Legend(orient="top", title=None)),
        tooltip=["race", alt.Tooltip("position_mae", title="Model error", format=".2f")] +
                ([alt.Tooltip("baseline_position_mae", title="Grid-only error", format=".2f")] if "baseline_position_mae" in races else []))
    layers = bars
    if "baseline_position_mae" in races:
        layers += alt.Chart(races).mark_tick(color="#d0d4dc", thickness=2).encode(x=alt.X("race:N", sort=list(races.race)), y="baseline_position_mae:Q")
    st.markdown("##### Error on each held-out race (tick = grid-only error)")
    st.altair_chart(layers.properties(height=280), width="stretch")

    left_col, r = st.columns(2)
    with left_col:
        st.markdown("##### Promotion gate")
        names = {"beats_grid_baseline": "Beats the grid-only baseline", "min_rank_correlation": "Rank correlation at least 0.6",
                 "beats_grid_head_to_head": "Beats the grid on head-to-head accuracy",
                 "retirement_model_beats_base_rate": "Retirement-risk model beats the average retirement rate",
                 "no_regression_vs_champion": "No worse than the previous model"}
        for key, ok in card["gate"]["checks"].items():
            st.markdown(f"{'✅' if ok else '❌'} {names.get(key, key)}")
        st.markdown("##### What drives the prediction")
        imp = pd.DataFrame([{"feature": k, "importance": v} for k, v in card["feature_importance"].items() if v > 0])
        st.altair_chart(alt.Chart(imp).mark_bar(color="#e10600", cornerRadiusEnd=3).encode(
            y=alt.Y("feature:N", sort="-x", title=None), x=alt.X("importance:Q", title="Error increase when shuffled")).properties(height=260),
            width="stretch")
    with r:
        st.markdown(f"##### Drift monitor · {mon.get('status', 'not run').upper()}")
        if mon:
            st.caption(f"Last {mon['window']['races']} races vs. training data. Action: {mon['recommendation']}.")
            drift = pd.DataFrame(mon["drift"])
            st.altair_chart(alt.Chart(drift).mark_bar().encode(
                y=alt.Y("feature:N", sort="-x", title=None), x=alt.X("psi:Q", title="PSI (0.1 watch, 0.25 alert)"),
                color=alt.Color("status:N", scale=alt.Scale(domain=["ok", "warn", "alert"], range=["#22c55e", "#f59e0b", "#ef4444"]), legend=None),
                tooltip=["feature", alt.Tooltip("psi", format=".3f"), "ref_mean", "cur_mean"]).properties(height=300), width="stretch")
    st.markdown("##### Retirement-risk model")
    if "dnf_brier" in c:
        st.dataframe(pd.DataFrame([
            {"Measure": "Brier score (lower is better)", "Model": f"{c['dnf_brier']:.3f}", "Average rate": f"{c['dnf_brier_base_rate']:.3f}"},
            {"Measure": "Log loss (lower is better)", "Model": f"{c['dnf_log_loss']:.3f}", "Average rate": f"{c['dnf_log_loss_base_rate']:.3f}"},
            {"Measure": "Ranking quality (AUC, 0.5 = coin flip)", "Model": f"{c['dnf_auc']:.2f}", "Average rate": "0.50"},
            {"Measure": "Riskiest cars that did retire", "Model": f"{c['dnf_precision_at_k']:.0%}", "Average rate": f"{c['dnf_rate']:.0%}"}]),
            hide_index=True, width="stretch")
        st.caption("Most retirements are crashes and failures nobody can see coming, so it only modestly beats the average rate. "
                   "It feeds the season simulator and the retire-risk column.")
    st.caption("**Tyre wear:** every pit stop since 2014 (F1DB) gives how many stops a circuit needs and how fast each team's stops are. "
               "Tyre compounds per stint are not in F1DB. **Weather:** "
               + (f"rain and temperature from Open-Meteo for {c['rain_coverage']:.0%} of races." if c.get("rain_coverage") else
                  "the Open-Meteo fetcher is built in, but no weather is cached yet, so the model trains without it.")
               + " Upcoming races within 16 days get a live forecast.")

    st.markdown("##### Compare models & roll back")
    reg = mods["registry"]
    vs = reg.versions()
    st.dataframe(pd.DataFrame([{"Model": f"v{v['model_version'] or '?'} · {v['run_id'][:8]}", "Status": v["status"],
                                "Settings": f"lr {v['params']['learning_rate']}, depth {v['params']['max_depth']}" if v["params"] else "",
                                "Head-to-head": v["metrics"]["head_to_head_finishers_acc"], "Position error": v["metrics"]["position_mae"],
                                "Points yes/no": v["metrics"]["points_finish_acc"], "Winner": v["metrics"]["winner_hit"],
                                "Retire AUC": v["metrics"]["dnf_auc"], "Can serve": v["compatible"], "Trained": (v["created_at"] or "")[:16]}
                               for v in vs]), hide_index=True, width="stretch")
    a, b2 = st.columns(2)
    with a:
        others = [v for v in vs if v["status"] != "champion" and v["compatible"]]
        if others:
            choice = st.selectbox("Serve another model", [f"v{v['model_version'] or '?'} · {v['run_id'][:8]} ({v['status']})" for v in others])
            target = others[[f"v{v['model_version'] or '?'} · {v['run_id'][:8]} ({v['status']})" for v in others].index(choice)]
            if st.button("Roll back / promote", type="primary"):
                try:
                    p.promote(target["run_id"])
                    st.success(f"Now serving {target['run_id'][:8]}. The previous champion is archived, so you can switch back the same way.")
                    st.rerun()
                except reg.RegistryError as exc:
                    st.error(str(exc))
        else:
            st.caption("Only one model so far. Train a challenger to compare settings side by side.")
    with b2:
        x, y_ = st.columns(2)
        lr = x.selectbox("Learning rate", [0.03, 0.05, 0.1], index=1)
        depth = y_.selectbox("Depth", [3, 4, 6], index=1)
        if st.button("Train a challenger"):
            with st.spinner("Training (about 30 seconds)…"):
                mods["train"].run(params={"learning_rate": lr, "max_depth": depth}, promote="never")
            st.rerun()
    st.caption("On Streamlit Cloud, challengers and switches made here last until the app restarts. "
               "The weekly GitHub job commits the official champion and its archive, so those survive restarts.")
    ev = reg.events(5)
    if ev:
        st.caption("Recent switches: " + "; ".join(f"{e['action']} to {e['run_id'][:8]} ({e['at'][:16]})" for e in ev))

    with st.expander("Model card (raw)"):
        st.code(json.dumps({k: card[k] for k in ("run_id", "params", "test_seasons", "candidate", "baseline", "gate")}, indent=2), language="json")
