import datetime
from zoneinfo import ZoneInfo
import requests
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
from scipy.stats import norm, nbinom

st.set_page_config(page_title="NBA Monte Carlo Engine", page_icon="🏀", layout="wide")
st.title("🏀 NBA Monte Carlo Player Simulation Engine")

# ==========================================
# 1. CACHED MULTI-SEASON DATA LOADER
# ==========================================
@st.cache_data(ttl=3600, show_spinner="Loading 2025-26 & 2026-27 NBA box scores...")
def load_nba_data():
    host = "github.com"
    base_path = "/sportsdataverse/sportsdataverse-data/releases/download/espn_nba_player_boxscores/"
    
    df_26 = pd.read_parquet("https://" + host + base_path + "player_box_2026.parquet")
    df_27 = pd.read_parquet("https://" + host + base_path + "player_box_2027.parquet")
    
    hist = pd.concat([df_26, df_27], ignore_index=True)
    hist = hist[(hist["season_type"] == 2) & (pd.to_numeric(hist["minutes"], errors="coerce") > 5)].copy()
    
    raw_map = [
        ("PTS", "points"),
        ("REB", "rebounds"),
        ("AST", "assists"),
        ("FG3M", "three_point_field_goals_made"),
        ("TOV", "turnovers"),
        ("BLK", "blocks"),
        ("STL", "steals"),
        ("FGA", "field_goals_attempted"),
        ("FG3A", "three_point_field_goals_attempted"),
    ]
    for col, src in raw_map:
        hist[col] = pd.to_numeric(hist[src], errors="coerce").fillna(0)
        
    hist["PRA"] = hist["PTS"] + hist["REB"] + hist["AST"]
    hist["RA"] = hist["REB"] + hist["AST"]
    hist["MIN_NUM"] = pd.to_numeric(hist["minutes"], errors="coerce")
    hist["GAME_DT"] = pd.to_datetime(hist["game_date"])
    hist = hist.sort_values(["athlete_display_name", "GAME_DT"]).reset_index(drop=True)

    reg = hist[hist["season"] == 2027].copy()

    p_profiles = reg.groupby("athlete_display_name", as_index=False).agg(TOT_AST=("AST", "sum"), TOT_REB=("REB", "sum"))
    p_profiles["AST_REB_RATIO"] = p_profiles["TOT_AST"] / np.maximum(p_profiles["TOT_REB"], 1.0)
    p_profiles["ARCHETYPE"] = np.where(
        p_profiles["AST_REB_RATIO"] >= 0.85, "GUARD",
        np.where(p_profiles["AST_REB_RATIO"] <= 0.35, "BIG", "WING")
    )
    reg = reg.merge(p_profiles[["athlete_display_name", "ARCHETYPE"]], on="athlete_display_name", how="left")

    tg = reg.groupby(["game_id", "team_abbreviation"], as_index=False).agg(
        PTS=("PTS", "sum"), REB=("REB", "sum"), AST=("AST", "sum"), FG3M=("FG3M", "sum"),
        FGA=("FGA", "sum"), FTA=("free_throws_attempted", "sum"),
        OREB=("offensive_rebounds", "sum"), TOV=("TOV", "sum"),
        BLK=("BLK", "sum"), STL=("STL", "sum"), FG3A=("FG3A", "sum")
    )
    tg["POSS"] = tg["FGA"] + 0.44 * tg["FTA"] - tg["OREB"] + tg["TOV"]

    oa = pd.merge(
        tg[["game_id", "team_abbreviation", "POSS", "PTS"]],
        tg[["game_id", "team_abbreviation", "PTS", "REB", "AST", "FG3M", "TOV", "BLK", "STL", "FGA", "FG3A", "POSS"]],
        on="game_id"
    )
    oa = oa[oa["team_abbreviation_x"] != oa["team_abbreviation_y"]].copy()
    oa["GAME_PACE"] = 0.5 * (oa["POSS_x"] + oa["POSS_y"])
    pf = 100.0 / np.maximum(oa["GAME_PACE"], 1.0)
    oa["DEF_RTG"] = oa["PTS_y"] * pf
    oa["REB_100"] = oa["REB"] * pf
    oa["AST_100"] = oa["AST"] * pf
    oa["FG3_100"] = oa["FG3M"] * pf
    oa["TOV_100"] = oa["TOV"] * pf
    oa["BLK_100"] = oa["BLK"] * pf
    oa["STL_100"] = oa["STL"] * pf
    oa["FGA_100"] = oa["FGA"] * pf
    oa["FG3A_100"] = oa["FG3A"] * pf

    ts = oa.groupby("team_abbreviation_x", as_index=False).agg(
        PACE=("GAME_PACE", "mean"), TEAM_PPG=("PTS_x", "mean"), DEF_RTG=("DEF_RTG", "mean"),
        REB_100=("REB_100", "mean"), AST_100=("AST_100", "mean"), FG3_100=("FG3_100", "mean"),
        TOV_100=("TOV_100", "mean"), BLK_100=("BLK_100", "mean"), STL_100=("STL_100", "mean"),
        FGA_100=("FGA_100", "mean"), FG3A_100=("FG3A_100", "mean")
    ).rename(columns={"team_abbreviation_x": "team_abbreviation"})

    rank_cols = [
        ("DEF_RTG", "DEF_RANK"), ("REB_100", "REB_RANK"), ("AST_100", "AST_RANK"),
        ("FG3_100", "FG3_RANK"), ("TOV_100", "TOV_RANK"), ("BLK_100", "BLK_RANK"),
        ("STL_100", "STL_RANK"), ("FGA_100", "FGA_RANK"), ("FG3A_100", "FG3A_RANK")
    ]
    for col, r_col in rank_cols:
        ts[r_col] = ts[col].rank(ascending=True)

    game_opps = oa[["game_id", "team_abbreviation_x", "team_abbreviation_y"]].rename(
        columns={"team_abbreviation_x": "OPP_TEAM", "team_abbreviation_y": "team_abbreviation"}
    )
    dvp_base = reg.merge(game_opps, on=["game_id", "team_abbreviation"], how="inner")
    core_9 = ["PTS", "REB", "AST", "FG3M", "TOV", "BLK", "STL", "FGA", "FG3A"]
    for s in core_9:
        dvp_base[f"{s}_PM"] = dvp_base[s] / dvp_base["MIN_NUM"]

    dvp_team = dvp_base.groupby(["OPP_TEAM", "ARCHETYPE"], as_index=False).agg(
        **{f"{s}_PM": (f"{s}_PM", "mean") for s in core_9}
    )
    dvp_lg = dvp_base.groupby("ARCHETYPE", as_index=False).agg(
        **{f"LG_{s}": (f"{s}_PM", "mean") for s in core_9}
    )
    dvp = dvp_team.merge(dvp_lg, on="ARCHETYPE")
    for s in core_9:
        dvp[f"{s}_DVP_MULT"] = np.clip(dvp[f"{s}_PM"] / np.maximum(dvp[f"LG_{s}"], 0.005), 0.90, 1.12)

    return reg, hist, ts, dvp


@st.cache_data(ttl=900, show_spinner="Fetching upcoming NBA schedule & odds...")
def get_upcoming_slate(days_ahead=7):
    # Keep abbreviations aligned with sportsdataverse parquet files
    abbr_fix = {"GSW": "GS", "NYK": "NY", "SAS": "SA", "NOP": "NO", "UTA": "UTAH", "WAS": "WSH"}
    slate = {}
    et_tz = ZoneInfo("America/New_York")
    base_dt = datetime.datetime.now(et_tz)

    for offset in range(days_ahead):
        dt_obj = base_dt + datetime.timedelta(days=offset)
        date_str = dt_obj.strftime("%Y%m%d")
        try:
            url = f"https://site.api.espn.com/apis/site/v2/sports/basketball/nba/scoreboard?dates={date_str}"
            data = requests.get(url, timeout=6).json()
            for ev in data.get("events", []):
                comp = ev["competitions"][0]
                status_state = comp.get("status", {}).get("type", {}).get("state", "pre")
                # Skip completed games so we always grab the team's NEXT unplayed/live game
                if status_state == "post":
                    continue

                home = next(c for c in comp["competitors"] if c["homeAway"] == "home")
                away = next(c for c in comp["competitors"] if c["homeAway"] == "away")
                h_a = abbr_fix.get(home["team"]["abbreviation"], home["team"]["abbreviation"])
                a_a = abbr_fix.get(away["team"]["abbreviation"], away["team"]["abbreviation"])

                # Parse start time into ET
                raw_date = ev.get("date", "")
                try:
                    game_dt_et = datetime.datetime.fromisoformat(raw_date.replace("Z", "+00:00")).astimezone(et_tz)
                    date_label = game_dt_et.strftime("%a, %b %d • %I:%M %p ET")
                    game_date_norm = pd.Timestamp(game_dt_et.date())
                except Exception:
                    date_label = dt_obj.strftime("%a, %b %d")
                    game_date_norm = pd.Timestamp(dt_obj.date())

                odds_l = comp.get("odds", [])
                sp_h, ou = (
                    (float(odds_l[0].get("spread", 0.0)), float(odds_l[0].get("overUnder", 224.0)))
                    if odds_l else (0.0, 224.0)
                )

                # Only store the FIRST upcoming game found for each team
                if h_a not in slate:
                    slate[h_a] = {
                        "opp": a_a,
                        "spread": sp_h,
                        "total": ou,
                        "home": True,
                        "date_label": date_label,
                        "game_date": game_date_norm,
                        "matchup": f"{a_a} @ {h_a}"
                    }
                if a_a not in slate:
                    slate[a_a] = {
                        "opp": h_a,
                        "spread": -sp_h,
                        "total": ou,
                        "home": False,
                        "date_label": date_label,
                        "game_date": game_date_norm,
                        "matchup": f"{a_a} @ {h_a}"
                    }
        except Exception:
            continue
    return slate


# ==========================================
# 2. SIDEBAR CONTROLS
# ==========================================
reg_df, hist_df, ts_df, dvp_df = load_nba_data()
slate = get_upcoming_slate()

st.sidebar.header("⚙️ Simulation Controls")
player_list = sorted(reg_df["athlete_display_name"].unique())
default_idx = player_list.index("Amen Thompson") if "Amen Thompson" in player_list else 0
player_name = st.sidebar.selectbox("Select Player", player_list, index=default_idx)

stat_options = [
    "Points", "Rebounds", "Assists", "PRA", "Reb + Ast",
    "3-Pointers Made", "Turnovers", "Blocks", "Steals",
    "FG Attempted", "3PT Attempted"
]
stat_category = st.sidebar.selectbox("Stat Category", stat_options, index=3)
benchmark_value = st.sidebar.number_input("Benchmark Line", min_value=0.5, max_value=80.0, value=27.5, step=0.5)
chart_window = st.sidebar.selectbox("Game Log Window (L5–Season)", ["L5", "L10", "L20", "2026-27 Season", "H2H vs Opp"], index=1)

p_team = reg_df[reg_df["athlete_display_name"] == player_name]["team_abbreviation"].iloc[-1]
teammates = sorted(reg_df[(reg_df["team_abbreviation"] == p_team) & (reg_df["athlete_display_name"] != player_name)]["athlete_display_name"].unique())
injured_teammates = st.sidebar.multiselect("Injured Teammates (OUT)", teammates)

st.sidebar.subheader("Matchup Overrides")
opp_options = ["AUTO"] + sorted(ts_df["team_abbreviation"].unique())
override_opponent = st.sidebar.selectbox("Opponent", opp_options)
override_location = st.sidebar.selectbox("Location", ["AUTO", "HOME", "AWAY", "NEUTRAL"])
foul_trouble_risk = st.sidebar.selectbox("Foul Trouble Risk", ["Low", "Medium", "High"])
override_minutes = st.sidebar.number_input("Minutes Override (0 = Auto)", min_value=0.0, max_value=48.0, value=0.0, step=0.5)
override_spread = st.sidebar.number_input("Spread Override (999 = Auto)", value=999.0, step=0.5)
override_total = st.sidebar.number_input("Total Override (0 = Auto)", value=0.0, step=0.5)

# ==========================================
# 3. RUN SIMULATION & DISPLAY DASHBOARD
# ==========================================
player_df = reg_df[reg_df["athlete_display_name"] == player_name].sort_values("GAME_DT").copy()
p_arch = player_df["ARCHETYPE"].iloc[-1]
p_row = ts_df[ts_df["team_abbreviation"] == p_team].iloc[0]

neutral_total = round(float(p_row["TEAM_PPG"]) * 2.0, 1)
game_info = slate.get(
    p_team,
    {
        "opp": "ORL",
        "spread": 0.0,
        "total": neutral_total,
        "home": True,
        "date_label": "TBD (No game in next 7 days)",
        "game_date": pd.Timestamp.now().normalize(),
        "matchup": f"{p_team} vs ORL"
    }
)

o_clean = game_info["opp"] if override_opponent == "AUTO" else override_opponent
espn_abbr_map = {"SAS": "SA", "GSW": "GS", "NYK": "NY", "NOP": "NO", "UTA": "UTAH", "WAS": "WSH"}
o_clean = espn_abbr_map.get(o_clean, o_clean)

expected_margin = game_info["spread"] if override_spread == 999.0 else override_spread
expected_total = game_info["total"] if override_total == 0.0 else override_total
o_row = ts_df[ts_df["team_abbreviation"] == o_clean].iloc[0]

lg_avg_pace = float(ts_df["PACE"].mean())
expected_game_pace = 0.5 * (float(p_row["PACE"]) + float(o_row["PACE"]))
pace_mult = float(np.clip(expected_game_pace / lg_avg_pace, 0.93, 1.07))
implied_team_pts = (expected_total / 2.0) - (expected_margin / 2.0)
pts_env_ratio = float(np.clip(implied_team_pts / float(p_row["TEAM_PPG"]), 0.90, 1.10))
env_mult = 0.30 * pace_mult + 0.70 * pts_env_ratio

# Check Back-to-Back relative to the actual next scheduled game date
team_games_dates = reg_df[reg_df["team_abbreviation"] == p_team]["GAME_DT"].drop_duplicates().sort_values()
target_dt = game_info["game_date"]
is_b2b = ((target_dt - team_games_dates.iloc[-1].normalize()).days == 1) if not team_games_dates.empty else False
b2b_mult = 0.975 if is_b2b else 1.0

if override_location == "NEUTRAL":
    loc_str, loc_mult = "NEUTRAL", 1.0
else:
    is_home = game_info["home"] if override_location == "AUTO" else (override_location == "HOME")
    loc_str = "HOME" if is_home else "AWAY"
    loc_mult = 1.0
    if "home_away" in player_df.columns:
        sub_loc = player_df[player_df["home_away"].astype(str).str.lower() == loc_str.lower()]
        if len(sub_loc) >= 5:
            all_pra_m = (player_df["PRA"] / player_df["MIN_NUM"]).mean()
            loc_pra_m = (sub_loc["PRA"] / sub_loc["MIN_NUM"]).mean()
            loc_mult = float(np.clip(loc_pra_m / max(all_pra_m, 0.05), 0.95, 1.05))

core_stats = ["PTS", "REB", "AST", "FG3M", "TOV", "BLK", "STL", "FGA", "FG3A"]
on_off_notes = []
stat_on_off = {s: 1.0 for s in core_stats}
combined_min_delta = 0.0
p_tg = player_df[player_df["team_abbreviation"] == p_team]

for tm_full in injured_teammates:
    tm_df = reg_df[(reg_df["team_abbreviation"] == p_team) & (reg_df["athlete_display_name"] == tm_full)]
    if not tm_df.empty:
        tm_games = set(tm_df["game_id"].unique())
        off_g = p_tg[~p_tg["game_id"].isin(tm_games)]
        on_g = p_tg[p_tg["game_id"].isin(tm_games)]
        if len(off_g) >= 3 and len(on_g) >= 3:
            w = min(1.0, len(off_g) / 12.0)
            m_delta = (off_g["MIN_NUM"].mean() - on_g["MIN_NUM"].mean()) * w
            combined_min_delta += m_delta
            for s in core_stats:
                on_s = (on_g[s] / on_g["MIN_NUM"]).mean()
                off_s = (off_g[s] / off_g["MIN_NUM"]).mean()
                stat_on_off[s] *= float(np.clip(1.0 + ((off_s / max(on_s, 0.01)) - 1.0) * w, 0.85, 1.25))
            on_off_notes.append(f"{tm_full} OUT ({len(off_g)} GP)")

combined_min_delta = float(np.clip(combined_min_delta, -3.5, 6.5))
ewma_min = float(player_df["MIN_NUM"].ewm(span=12, adjust=False).mean().iloc[-1])
auto_min = round((ewma_min + combined_min_delta) * 2) / 2
projected_minutes = auto_min if override_minutes == 0.0 else override_minutes

dvp_sub = dvp_df[(dvp_df["OPP_TEAM"] == o_clean) & (dvp_df["ARCHETYPE"] == p_arch)]
dvp_m = {s: float(dvp_sub[f"{s}_DVP_MULT"].iloc[0]) if not dvp_sub.empty else 1.0 for s in core_stats}

rk_mults = {
    "PTS": 1.0 + ((int(o_row["DEF_RANK"]) - 15.5) / 14.5) * 0.025,
    "REB": 1.0 + ((int(o_row["REB_RANK"]) - 15.5) / 14.5) * 0.040,
    "AST": 1.0 + ((int(o_row["AST_RANK"]) - 15.5) / 14.5) * 0.040,
    "FG3M": 1.0 + ((int(o_row["FG3_RANK"]) - 15.5) / 14.5) * 0.045,
    "TOV": 1.0 + ((int(o_row["TOV_RANK"]) - 15.5) / 14.5) * 0.040,
    "BLK": 1.0 + ((int(o_row["BLK_RANK"]) - 15.5) / 14.5) * 0.040,
    "STL": 1.0 + ((int(o_row["STL_RANK"]) - 15.5) / 14.5) * 0.040,
    "FGA": 1.0 + ((int(o_row["FGA_RANK"]) - 15.5) / 14.5) * 0.030,
    "FG3A": 1.0 + ((int(o_row["FG3A_RANK"]) - 15.5) / 14.5) * 0.040,
}

base_context = env_mult * loc_mult * b2b_mult
ctx_power = {"PTS": 1.0, "REB": 0.5, "AST": 0.8, "FG3M": 1.0, "TOV": 0.7, "BLK": 0.4, "STL": 0.6, "FGA": 0.9, "FG3A": 0.9}
stat_mults = {
    s: (base_context ** ctx_power[s]) * stat_on_off[s] * (0.5 * rk_mults[s] + 0.5 * dvp_m[s])
    for s in core_stats
}

N_SIMS = 30000
rng = np.random.default_rng(seed=42)
foul_adj = {"Low": 0.0, "Medium": -1.2, "High": -2.8}[foul_trouble_risk]
base_min = max(5.0, projected_minutes + foul_adj)
hist_min_sd = float(np.clip(player_df["MIN_NUM"].tail(20).std(), 2.2, 6.0)) if len(player_df) >= 5 else 2.5

blowout_prob = float(np.clip((abs(expected_margin) - 8.5) * 0.018, 0.02, 0.25))
ot_prob = float(np.clip(0.06 - abs(expected_margin) * 0.003, 0.01, 0.06))
regime = rng.choice([0, 1, 2], size=N_SIMS, p=[1.0 - blowout_prob - ot_prob, blowout_prob, ot_prob])
t_mins = np.clip(
    np.where(regime == 0, rng.normal(base_min, hist_min_sd, N_SIMS),
    np.where(regime == 1, rng.normal(base_min - 5.5, 2.5, N_SIMS), rng.normal(base_min + 4.5, 1.5, N_SIMS))),
    4.0, 53.0
)

rates_df, proj_rates, dispersion_r = pd.DataFrame(), {}, {}
for stat in core_stats:
    per_min = player_df[stat] / player_df["MIN_NUM"]
    rates_df[stat] = per_min
    proj_rates[stat] = max(0.001, float(per_min.ewm(span=12, adjust=False).mean().iloc[-1]) * stat_mults[stat])
    r36 = per_min * 36.0
    m36 = max(0.25, float(r36.mean()))
    v36 = max(m36 * 1.20, float(r36.var()))
    dispersion_r[stat] = float(np.clip((m36 ** 2) / (v36 - m36), 1.2, 60.0))

clean_rates = rates_df[player_df["MIN_NUM"] >= 15.0] if len(rates_df[player_df["MIN_NUM"] >= 15.0]) >= 10 else rates_df
corr_mat = clean_rates[core_stats].corr().fillna(0).to_numpy(copy=True)
np.fill_diagonal(corr_mat, 1.0)
eigvals, eigvecs = np.linalg.eigh(corr_mat)
corr_mat = eigvecs @ np.diag(np.maximum(eigvals, 1e-4)) @ eigvecs.T
u_corr = norm.cdf(rng.multivariate_normal(np.zeros(len(core_stats)), corr_mat, size=N_SIMS))

sim_stats = {
    stat: nbinom.ppf(u_corr[:, i], dispersion_r[stat], dispersion_r[stat] / (dispersion_r[stat] + np.maximum(0.02, t_mins * proj_rates[stat])))
    for i, stat in enumerate(core_stats)
}

all_sims = {
    "Points": sim_stats["PTS"],
    "Rebounds": sim_stats["REB"],
    "Assists": sim_stats["AST"],
    "PRA": sim_stats["PTS"] + sim_stats["REB"] + sim_stats["AST"],
    "Reb + Ast": sim_stats["REB"] + sim_stats["AST"],
    "3-Pointers Made": sim_stats["FG3M"],
    "Turnovers": sim_stats["TOV"],
    "Blocks": sim_stats["BLK"],
    "Steals": sim_stats["STL"],
    "FG Attempted": sim_stats["FGA"],
    "3PT Attempted": sim_stats["FG3A"],
}
p_sims = all_sims[stat_category]
above_prob = np.mean(p_sims > benchmark_value) * 100.0
below_prob = np.mean(p_sims < benchmark_value) * 100.0

# Top Header & Next Scheduled Game Banner
matchup_display = game_info["matchup"] if override_opponent == "AUTO" else f"{p_team} vs {o_clean} (Override)"
date_display = game_info["date_label"] if override_opponent == "AUTO" else f"Manual Matchup ({game_info['date_label']})"

st.subheader(f"{player_name} ({p_team} | {p_arch}, {loc_str}) vs {o_clean}")
st.info(f"📅 **Next Scheduled Game:** {matchup_display}  |  🕒 **{date_display}**  |  Spread: **{expected_margin:+.1f}**  |  Total: **{expected_total:.1f}**")

c1, c2, c3, c4 = st.columns(4)
c1.metric(f"Projected {stat_category}", f"{np.mean(p_sims):.2f}", f"Median: {int(np.median(p_sims))}")
c2.metric(f"Sim Above {benchmark_value}", f"{above_prob:.1f}%")
c3.metric(f"Sim Below {benchmark_value}", f"{below_prob:.1f}%")
c4.metric("Projected Minutes", f"{projected_minutes:.1f}", f"Loc: {loc_mult:.2f}x")

st.caption(f"Pace: {expected_game_pace:.1f} | Implied Team Pts: {implied_team_pts:.1f} | B2B: {is_b2b} | Positional DvP ({p_arch}): PTS {dvp_m['PTS']:.2f}x, REB {dvp_m['REB']:.2f}x, AST {dvp_m['AST']:.2f}x | Injuries: {', '.join(on_off_notes) if on_off_notes else 'None'}")

# Main Projection Table & Monte Carlo Chart
col_left, col_right = st.columns([1.2, 1])

table_specs = [
    ("Points", "PTS"), ("Rebounds", "REB"), ("Assists", "AST"),
    ("PRA", "PRA"), ("Reb + Ast", "RA"), ("3-Pointers Made", "FG3M"),
    ("Turnovers", "TOV"), ("Blocks", "BLK"), ("Steals", "STL"),
    ("FG Attempted", "FGA"), ("3PT Attempted", "FG3A")
]

with col_left:
    st.markdown("### 📊 Stat Projections")
    rows = []
    for p_lbl, stat_key in table_specs:
        sims = all_sims[p_lbl]
        p25, p50, p75 = np.percentile(sims, [25, 50, 75])
        s_map = player_df[stat_key] / player_df["MIN_NUM"]
        rows.append({
            "Stat": p_lbl,
            "Szn/Min": round(float(s_map.mean()), 3),
            "EWMA/Min": round(float(s_map.ewm(span=12, adjust=False).mean().iloc[-1]), 3),
            "Proj Mean": round(float(np.mean(sims)), 2),
            "Median": int(p50),
            "25%-75%": f"{int(p25)} - {int(p75)}"
        })
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

with col_right:
    st.markdown(f"### 📈 {stat_category} Sim Distribution")
    fig, ax = plt.subplots(figsize=(7, 4.4))
    bins = np.arange(int(p_sims.min()), int(p_sims.max()) + 2) - 0.5
    ax.hist(p_sims, bins=bins, color="#38bdf8", edgecolor="#0f172a", alpha=0.85, density=True)
    ax.axvline(benchmark_value, color="#ef4444", linestyle="dashed", linewidth=2, label=f"Line ({benchmark_value})")
    ax.axvline(np.mean(p_sims), color="#22c55e", linestyle="solid", linewidth=2, label=f"Mean ({np.mean(p_sims):.2f})")
    ax.set_ylabel("Probability")
    ax.legend()
    st.pyplot(fig)

# ==========================================
# 4. OUTLIER-STYLE HISTORICAL BAR CHART & HIT RATES
# ==========================================
stat_col_map = dict(table_specs)
target_col = stat_col_map[stat_category]
p_hist = hist_df[hist_df["athlete_display_name"] == player_name].sort_values("GAME_DT").copy()

norm_map = {"SAS": "SA", "SA": "SA", "GSW": "GS", "GS": "GS", "NYK": "NY", "NY": "NY", "NOP": "NO", "NO": "NO", "UTA": "UTAH", "UTAH": "UTAH", "WAS": "WSH", "WSH": "WSH"}
target_opp = norm_map.get(o_clean, o_clean)

game_teams = hist_df[["game_id", "team_abbreviation"]].drop_duplicates()
opp_lookup = game_teams.merge(game_teams, on="game_id")
opp_lookup = opp_lookup[opp_lookup["team_abbreviation_x"] != opp_lookup["team_abbreviation_y"]].rename(
    columns={"team_abbreviation_x": "team_abbreviation", "team_abbreviation_y": "DERIVED_OPP"}
)
p_hist = p_hist.merge(opp_lookup, on=["game_id", "team_abbreviation"], how="left")
p_hist["OPP_NORM"] = p_hist["DERIVED_OPP"].map(lambda x: norm_map.get(x, x))
p_h2h = p_hist[p_hist["OPP_NORM"] == target_opp].copy()
p_szn_27 = p_hist[p_hist["season"] == 2027].copy()

window_map = {
    "L5": p_szn_27.tail(5),
    "L10": p_szn_27.tail(10),
    "L20": p_szn_27.tail(20),
    "2026-27 Season": p_szn_27,
    "H2H vs Opp": p_h2h
}
chart_df = window_map[chart_window].copy()

st.markdown(f"### 🎯 Historical Prop Log — {chart_window} ({stat_category} vs {benchmark_value})")

if not chart_df.empty:
    vals = chart_df[target_col].values
    above_cnt = int((vals > benchmark_value).sum())
    below_cnt = int((vals < benchmark_value).sum())
    push_cnt = int((vals == benchmark_value).sum())
    total_gp = len(vals)
    hit_pct = (above_cnt / total_gp) * 100.0
    win_avg = float(np.mean(vals))

    m1, m2, m3, m4 = st.columns(4)
    m1.metric(f"{chart_window} Hit Rate", f"{hit_pct:.1f}%", f"{above_cnt} of {total_gp} Games")
    m2.metric(f"{chart_window} Average", f"{win_avg:.1f}", f"{win_avg - benchmark_value:+.1f} vs Line")
    m3.metric("Overs / Unders", f"{above_cnt}W - {below_cnt}L", f"Pushes: {push_cnt}")
    m4.metric("Avg Minutes", f"{chart_df['MIN_NUM'].mean():.1f} min")

    fig_bar, ax_bar = plt.subplots(figsize=(11, 3.6))
    fig_bar.patch.set_facecolor("#0e1117")
    ax_bar.set_facecolor("#0e1117")

    colors = ["#22c55e" if v > benchmark_value else ("#94a3b8" if v == benchmark_value else "#ef4444") for v in vals]
    x_labels = [
        f"{dt.strftime('%m/%d')}\nvs {opp if pd.notna(opp) else ''}"
        for dt, opp in zip(chart_df["GAME_DT"], chart_df["DERIVED_OPP"])
    ]
    x_pos = np.arange(total_gp)
    bars = ax_bar.bar(x_pos, vals, color=colors, width=0.62, edgecolor="#1e293b", zorder=3)

    ax_bar.axhline(benchmark_value, color="#f8fafc", linestyle="--", linewidth=1.8, zorder=4, label=f"Line: {benchmark_value}")
    ax_bar.grid(axis="y", color="#1e293b", linestyle="-", linewidth=0.7, zorder=0)

    top_val = max(max(vals), benchmark_value, 1.0)
    for bar, v in zip(bars, vals):
        ax_bar.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + top_val * 0.025,
            f"{int(v)}",
            ha="center", va="bottom", color="#f8fafc", fontsize=8.5 if total_gp <= 25 else 6.5, fontweight="bold"
        )

    ax_bar.set_xticks(x_pos)
    ax_bar.set_xticklabels(x_labels, color="#cbd5e1", fontsize=8 if total_gp <= 15 else 6.5, rotation=0 if total_gp <= 12 else 45)
    ax_bar.tick_params(axis="y", colors="#cbd5e1")
    ax_bar.set_ylim(0, top_val * 1.18)
    for spine in ["top", "right"]:
        ax_bar.spines[spine].set_visible(False)
    for spine in ["bottom", "left"]:
        ax_bar.spines[spine].set_color("#334155")

    ax_bar.legend(loc="upper right", facecolor="#1e293b", edgecolor="#334155", labelcolor="#f8fafc")
    st.pyplot(fig_bar)
else:
    st.info(f"No games found for {player_name} in window '{chart_window}'.")

def calc_hit_stats(df_sub, label):
    if df_sub.empty:
        return {"Split": label, "Games": 0, "Above": 0, "Below": 0, "Push": 0, "Above %": "0.0%"}
    vals_s = df_sub[target_col]
    a_cnt = int((vals_s > benchmark_value).sum())
    b_cnt = int((vals_s < benchmark_value).sum())
    p_cnt = int((vals_s == benchmark_value).sum())
    return {"Split": label, "Games": len(vals_s), "Above": a_cnt, "Below": b_cnt, "Push": p_cnt, "Above %": f"{(a_cnt / len(vals_s)) * 100.0:.1f}%"}

hit_df = pd.DataFrame([
    calc_hit_stats(p_szn_27.tail(5), "Last 5 Games (L5)"),
    calc_hit_stats(p_szn_27.tail(10), "Last 10 Games (L10)"),
    calc_hit_stats(p_szn_27.tail(20), "Last 20 Games (L20)"),
    calc_hit_stats(p_szn_27, "2026-27 Season"),
    calc_hit_stats(p_h2h, f"vs {o_clean} (2025-27)")
])
st.dataframe(hit_df, use_container_width=True, hide_index=True)
