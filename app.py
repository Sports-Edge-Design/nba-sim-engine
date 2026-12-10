import datetime
from zoneinfo import ZoneInfo
from urllib.parse import quote_plus
import requests
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from scipy.stats import norm, nbinom

st.set_page_config(page_title="NBA Monte Carlo Engine", page_icon="🏀", layout="wide")

# ==========================================
# 0. STYLING + CIRCULAR BOTTOM ICON DOCK
# ==========================================
st.markdown(
    """
    <style>
    .block-container {
        max-width: 1400px !important;
        width: 96% !important;
        margin: 0 auto !important;
        padding-top: 1.5rem !important;
        padding-bottom: 6.5rem !important;
    }
    div[data-testid="stMetricValue"] {
        font-size: 1.5rem !important;
    }

    /* Bottom circular icon dock */
    .st-key-nav_dock {
        position: fixed !important;
        bottom: 18px !important;
        left: 50% !important;
        transform: translateX(-50%) !important;
        z-index: 999 !important;
        background: rgba(15, 23, 42, 0.92) !important;
        border: 1px solid #334155 !important;
        border-radius: 999px !important;
        padding: 8px 14px !important;
        backdrop-filter: blur(10px);
        box-shadow: 0 10px 28px rgba(0, 0, 0, 0.55);
        width: auto !important;
    }
    .st-key-nav_dock [data-testid="stHorizontalBlock"] {
        gap: 12px !important;
        align-items: center !important;
        justify-content: center !important;
    }
    .st-key-nav_dock [data-testid="column"] {
        width: auto !important;
        flex: 0 0 auto !important;
        min-width: 0 !important;
    }

    /* Circular icon buttons */
    .st-key-nav_stats button,
    .st-key-nav_news button,
    .st-key-nav_backtest button {
        width: 52px !important;
        height: 52px !important;
        min-width: 52px !important;
        max-width: 52px !important;
        border-radius: 50% !important;
        padding: 0 !important;
        display: flex !important;
        align-items: center !important;
        justify-content: center !important;
        background-color: #1e293b !important;
        color: #cbd5e1 !important;
        border: 1px solid #334155 !important;
        transition: transform 0.15s ease, background-color 0.15s ease, border-color 0.15s ease;
    }
    .st-key-nav_stats button:hover,
    .st-key-nav_news button:hover,
    .st-key-nav_backtest button:hover {
        transform: translateY(-2px);
        border-color: #64748b !important;
        background-color: #273549 !important;
    }
    .st-key-nav_stats button p,
    .st-key-nav_news button p,
    .st-key-nav_backtest button p {
        font-size: 1.25rem !important;
        line-height: 1 !important;
        margin: 0 !important;
    }

    /* Active page circle highlight */
    .st-key-nav_stats.active-nav button,
    .st-key-nav_news.active-nav button,
    .st-key-nav_backtest.active-nav button {
        background-color: #e11d48 !important;
        color: #ffffff !important;
        border-color: #fb7185 !important;
        box-shadow: 0 0 0 3px rgba(225, 29, 72, 0.25);
    }

    .nav-caption {
        text-align: center;
        font-size: 0.72rem;
        color: #94a3b8;
        margin-top: 4px;
        letter-spacing: 0.02em;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

if "active_page" not in st.session_state:
    st.session_state.active_page = "stats"


def set_page(page_key: str):
    st.session_state.active_page = page_key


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
        ("FGM", "field_goals_made"),
        ("FGA", "field_goals_attempted"),
        ("FG3A", "three_point_field_goals_attempted"),
        ("FTA", "free_throws_attempted"),
        ("OREB", "offensive_rebounds"),
    ]
    for col, src in raw_map:
        hist[col] = pd.to_numeric(hist[src], errors="coerce").fillna(0)

    hist["PRA"] = hist["PTS"] + hist["REB"] + hist["AST"]
    hist["RA"] = hist["REB"] + hist["AST"]
    hist["FG2A"] = np.maximum(hist["FGA"] - hist["FG3A"], 0)
    hist["MIN_NUM"] = pd.to_numeric(hist["minutes"], errors="coerce")
    hist["GAME_DT"] = pd.to_datetime(hist["game_date"])
    hist = hist.sort_values(["athlete_display_name", "GAME_DT"]).reset_index(drop=True)

    team_game_totals = hist.groupby(["game_id", "team_abbreviation"], as_index=False).agg(
        TM_MIN=("MIN_NUM", "sum"),
        TM_FGA=("FGA", "sum"),
        TM_FTA=("FTA", "sum"),
        TM_TOV=("TOV", "sum"),
    )
    hist = hist.merge(team_game_totals, on=["game_id", "team_abbreviation"], how="left")
    player_poss_used = hist["FGA"] + 0.44 * hist["FTA"] + hist["TOV"]
    team_poss_used = np.maximum(hist["TM_FGA"] + 0.44 * hist["TM_FTA"] + hist["TM_TOV"], 1.0)
    hist["USG_PCT"] = np.clip(
        100.0 * (player_poss_used * (hist["TM_MIN"] / 5.0)) / (np.maximum(hist["MIN_NUM"], 1.0) * team_poss_used),
        5.0,
        50.0,
    )
    hist["TS_PCT"] = np.where(
        (hist["FGA"] + 0.44 * hist["FTA"]) > 0,
        100.0 * hist["PTS"] / (2.0 * (hist["FGA"] + 0.44 * hist["FTA"])),
        0.0,
    )

    reg = hist[hist["season"] == 2027].copy()

    p_profiles = reg.groupby("athlete_display_name", as_index=False).agg(
        TOT_AST=("AST", "sum"),
        TOT_REB=("REB", "sum"),
    )
    p_profiles["AST_REB_RATIO"] = p_profiles["TOT_AST"] / np.maximum(p_profiles["TOT_REB"], 1.0)
    p_profiles["ARCHETYPE"] = np.where(
        p_profiles["AST_REB_RATIO"] >= 0.85,
        "GUARD",
        np.where(p_profiles["AST_REB_RATIO"] <= 0.35, "BIG", "WING"),
    )
    reg = reg.merge(p_profiles[["athlete_display_name", "ARCHETYPE"]], on="athlete_display_name", how="left")

    tg = reg.groupby(["game_id", "team_abbreviation"], as_index=False).agg(
        PTS=("PTS", "sum"),
        REB=("REB", "sum"),
        AST=("AST", "sum"),
        FG3M=("FG3M", "sum"),
        FGA=("FGA", "sum"),
        FTA=("FTA", "sum"),
        OREB=("OREB", "sum"),
        TOV=("TOV", "sum"),
        BLK=("BLK", "sum"),
        STL=("STL", "sum"),
        FG3A=("FG3A", "sum"),
    )
    tg["POSS"] = tg["FGA"] + 0.44 * tg["FTA"] - tg["OREB"] + tg["TOV"]

    oa = pd.merge(
        tg[["game_id", "team_abbreviation", "POSS", "PTS"]],
        tg[["game_id", "team_abbreviation", "PTS", "REB", "AST", "FG3M", "TOV", "BLK", "STL", "FGA", "FG3A", "POSS"]],
        on="game_id",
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

    ts = (
        oa.groupby("team_abbreviation_x", as_index=False)
        .agg(
            PACE=("GAME_PACE", "mean"),
            TEAM_PPG=("PTS_x", "mean"),
            DEF_RTG=("DEF_RTG", "mean"),
            REB_100=("REB_100", "mean"),
            AST_100=("AST_100", "mean"),
            FG3_100=("FG3_100", "mean"),
            TOV_100=("TOV_100", "mean"),
            BLK_100=("BLK_100", "mean"),
            STL_100=("STL_100", "mean"),
            FGA_100=("FGA_100", "mean"),
            FG3A_100=("FG3A_100", "mean"),
        )
        .rename(columns={"team_abbreviation_x": "team_abbreviation"})
    )

    rank_cols = [
        ("DEF_RTG", "DEF_RANK"),
        ("REB_100", "REB_RANK"),
        ("AST_100", "AST_RANK"),
        ("FG3_100", "FG3_RANK"),
        ("TOV_100", "TOV_RANK"),
        ("BLK_100", "BLK_RANK"),
        ("STL_100", "STL_RANK"),
        ("FGA_100", "FGA_RANK"),
        ("FG3A_100", "FG3A_RANK"),
    ]
    for col, r_col in rank_cols:
        ts[r_col] = ts[col].rank(ascending=True)

    game_opps = oa[["game_id", "team_abbreviation_x", "team_abbreviation_y"]].rename(
        columns={"team_abbreviation_x": "OPP_TEAM", "team_abbreviation_y": "team_abbreviation"}
    )
    dvp_base = reg.merge(game_opps, on=["game_id", "team_abbreviation"], how="inner")
    core_9 = ["PTS", "REB", "AST", "FG3M", "TOV", "BLK", "STL", "FGA", "FG3A"]
    for s in core_9:
        dvp_base[f"{s}_PM"] = dvp_base[s] / np.maximum(dvp_base["MIN_NUM"], 1.0)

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
                if status_state == "post":
                    continue

                home = next(c for c in comp["competitors"] if c["homeAway"] == "home")
                away = next(c for c in comp["competitors"] if c["homeAway"] == "away")
                h_a = abbr_fix.get(home["team"]["abbreviation"], home["team"]["abbreviation"])
                a_a = abbr_fix.get(away["team"]["abbreviation"], away["team"]["abbreviation"])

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
                    if odds_l
                    else (0.0, 224.0)
                )

                if h_a not in slate:
                    slate[h_a] = {
                        "opp": a_a,
                        "spread": sp_h,
                        "total": ou,
                        "home": True,
                        "date_label": date_label,
                        "game_date": game_date_norm,
                        "matchup": f"{a_a} @ {h_a}",
                    }
                if a_a not in slate:
                    slate[a_a] = {
                        "opp": h_a,
                        "spread": -sp_h,
                        "total": ou,
                        "home": False,
                        "date_label": date_label,
                        "game_date": game_date_norm,
                        "matchup": f"{a_a} @ {h_a}",
                    }
        except Exception:
            continue
    return slate


@st.cache_data(ttl=600, show_spinner="Fetching live NBA injury report & news...")
def get_live_injuries_and_news():
    abbr_fix = {"GSW": "GS", "NYK": "NY", "SAS": "SA", "NOP": "NO", "UTA": "UTAH", "WAS": "WSH"}
    injuries_by_team = {}
    news_items = []

    try:
        inj_url = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/injuries"
        inj_data = requests.get(inj_url, timeout=6).json()
        for team_entry in inj_data.get("injuries", []):
            raw_abbr = team_entry.get("team", {}).get("abbreviation", "")
            team_abbr = abbr_fix.get(raw_abbr, raw_abbr)
            team_list = []
            for item in team_entry.get("injuries", []):
                athlete = item.get("athlete", {})
                name = athlete.get("displayName", "")
                status = item.get("status", "Unknown")
                short_comment = item.get("shortComment", "") or item.get("longComment", "")
                details = item.get("details", {})
                inj_type = details.get("type", "")
                return_date = details.get("returnDate", "")
                if name:
                    team_list.append(
                        {
                            "name": name,
                            "status": status,
                            "type": inj_type,
                            "return_date": return_date,
                            "comment": short_comment,
                        }
                    )
            if team_abbr:
                injuries_by_team[team_abbr] = team_list
    except Exception:
        pass

    try:
        news_url = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/news?limit=40"
        news_data = requests.get(news_url, timeout=6).json()
        for art in news_data.get("articles", []):
            headline = art.get("headline", "")
            desc = art.get("description", "")
            published = art.get("published", "")
            cats = art.get("categories", [])
            tags = set()
            for c in cats:
                if c.get("type") == "team":
                    t_abbr = c.get("team", {}).get("abbreviation", "")
                    if t_abbr:
                        tags.add(abbr_fix.get(t_abbr, t_abbr))
                elif c.get("type") == "athlete":
                    a_name = c.get("athlete", {}).get("description", "")
                    if a_name:
                        tags.add(a_name)
            news_items.append(
                {
                    "headline": headline,
                    "description": desc,
                    "published": published,
                    "tags": tags,
                }
            )
    except Exception:
        pass

    return injuries_by_team, news_items


# ==========================================
# 2. SIDEBAR CONTROLS
# ==========================================
reg_df, hist_df, ts_df, dvp_df = load_nba_data()
slate = get_upcoming_slate()
injuries_map, live_news = get_live_injuries_and_news()

st.sidebar.header("⚙️ Simulation Controls")
player_list = sorted(reg_df["athlete_display_name"].unique())
default_idx = player_list.index("Amen Thompson") if "Amen Thompson" in player_list else 0
player_name = st.sidebar.selectbox("Select Player", player_list, index=default_idx)

stat_options = [
    "Points",
    "Rebounds",
    "Assists",
    "PRA",
    "Reb + Ast",
    "3-Pointers Made",
    "Turnovers",
    "Blocks",
    "Steals",
    "FG Attempted",
    "3PT Attempted",
]
stat_category = st.sidebar.selectbox("Stat Category", stat_options, index=3)
benchmark_value = st.sidebar.number_input("Benchmark Line", min_value=0.5, max_value=80.0, value=27.5, step=0.5)
chart_window = st.sidebar.selectbox("Game Log Window (L5–Season)", ["L5", "L10", "L20", "2026-27 Season", "H2H vs Opp"], index=1)

p_team = reg_df[reg_df["athlete_display_name"] == player_name]["team_abbreviation"].iloc[-1]
teammates = sorted(
    reg_df[(reg_df["team_abbreviation"] == p_team) & (reg_df["athlete_display_name"] != player_name)][
        "athlete_display_name"
    ].unique()
)

team_injuries = injuries_map.get(p_team, [])
auto_out_teammates = [
    inj["name"]
    for inj in team_injuries
    if inj["name"] in teammates and inj["status"].lower() in ["out", "suspension", "inactive"]
]

injured_teammates = st.sidebar.multiselect(
    "Injured Teammates (OUT - Auto-Synced)",
    options=teammates,
    default=auto_out_teammates,
    key=f"inj_{p_team}_{player_name}",
)

st.sidebar.subheader("Matchup Overrides")
opp_options = ["AUTO"] + sorted(ts_df["team_abbreviation"].unique())
override_opponent = st.sidebar.selectbox("Opponent", opp_options)
override_location = st.sidebar.selectbox("Location", ["AUTO", "HOME", "AWAY", "NEUTRAL"])
foul_trouble_risk = st.sidebar.selectbox("Foul Trouble Risk", ["Low", "Medium", "High"])
override_minutes = st.sidebar.number_input("Minutes Override (0 = Auto)", min_value=0.0, max_value=48.0, value=0.0, step=0.5)
override_spread = st.sidebar.number_input("Spread Override (999 = Auto)", value=999.0, step=0.5)
override_total = st.sidebar.number_input("Total Override (0 = Auto)", value=0.0, step=0.5)

# ==========================================
# 3. RUN SIMULATION & CALCULATE IMPACTS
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
        "matchup": f"{p_team} vs ORL",
    },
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
pts_env_ratio = float(np.clip(implied_team_pts / max(float(p_row["TEAM_PPG"]), 1.0), 0.90, 1.10))
env_mult = 0.30 * pace_mult + 0.70 * pts_env_ratio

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
            all_pra_m = (player_df["PRA"] / np.maximum(player_df["MIN_NUM"], 1.0)).mean()
            loc_pra_m = (sub_loc["PRA"] / np.maximum(sub_loc["MIN_NUM"], 1.0)).mean()
            loc_mult = float(np.clip(loc_pra_m / max(all_pra_m, 0.05), 0.95, 1.05))

szn_usg = float(player_df["USG_PCT"].mean())
l10_usg = float(player_df["USG_PCT"].tail(10).mean())
szn_ts = float(player_df["TS_PCT"].mean())
total_fga = max(float(player_df["FGA"].sum()), 1.0)
fg3_share = (float(player_df["FG3A"].sum()) / total_fga) * 100.0
fg2_share = 100.0 - fg3_share

core_stats = ["PTS", "REB", "AST", "FG3M", "TOV", "BLK", "STL", "FGA", "FG3A"]
on_off_notes = []
impact_breakdown_rows = []
stat_on_off = {s: 1.0 for s in core_stats}
combined_min_delta = 0.0
combined_usg_delta = 0.0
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
            u_delta = (off_g["USG_PCT"].mean() - on_g["USG_PCT"].mean()) * w
            pts_pm_delta = (
                (off_g["PTS"] / np.maximum(off_g["MIN_NUM"], 1.0)).mean()
                - (on_g["PTS"] / np.maximum(on_g["MIN_NUM"], 1.0)).mean()
            ) * 36.0 * w
            combined_min_delta += m_delta
            combined_usg_delta += u_delta
            for s in core_stats:
                on_s = (on_g[s] / np.maximum(on_g["MIN_NUM"], 1.0)).mean()
                off_s = (off_g[s] / np.maximum(off_g["MIN_NUM"], 1.0)).mean()
                stat_on_off[s] *= float(np.clip(1.0 + ((off_s / max(on_s, 0.01)) - 1.0) * w, 0.85, 1.25))
            on_off_notes.append(f"{tm_full} OUT ({len(off_g)} GP)")
            impact_breakdown_rows.append(
                {
                    "Absent Teammate": tm_full,
                    "Sample (GP)": f"{len(off_g)} off / {len(on_g)} on",
                    "Min Impact": f"{m_delta:+.1f} min",
                    "USG% Impact": f"{u_delta:+.1f}%",
                    "PTS/36 Impact": f"{pts_pm_delta:+.1f}",
                }
            )
        else:
            impact_breakdown_rows.append(
                {
                    "Absent Teammate": tm_full,
                    "Sample (GP)": f"{len(off_g)} off (Low sample)",
                    "Min Impact": "0.0 min",
                    "USG% Impact": "0.0%",
                    "PTS/36 Impact": "0.0",
                }
            )

player_own_inj = next((inj for inj in team_injuries if inj["name"] == player_name), None)
restriction_flag = False
restriction_reason = ""
restriction_min_adj = 0.0

if player_own_inj:
    c_low = player_own_inj["comment"].lower()
    if any(k in c_low for k in ["restriction", "limit", "minute", "ramp", "conditioning"]):
        restriction_flag = True
        restriction_reason = f"Injury report note: {player_own_inj['comment']}"
        restriction_min_adj = -5.0
    elif player_own_inj["status"].lower() in ["questionable", "day-to-day", "probable"]:
        restriction_reason = f"Listed {player_own_inj['status']}: {player_own_inj['comment']}"

if not restriction_flag and len(player_df) >= 5:
    recent_dates = player_df["GAME_DT"].tail(3).values
    if len(recent_dates) >= 2:
        gap_days = (pd.Timestamp(recent_dates[-1]) - pd.Timestamp(recent_dates[-2])).days
        if gap_days >= 10 and player_df["MIN_NUM"].iloc[-1] < (player_df["MIN_NUM"].iloc[:-1].tail(10).mean() - 4.0):
            restriction_flag = True
            restriction_reason = f"Returned from {gap_days}-day absence ({player_df['MIN_NUM'].iloc[-1]:.0f} min last game)"
            restriction_min_adj = -4.0

combined_min_delta = float(np.clip(combined_min_delta, -3.5, 6.5))
ewma_min = float(player_df["MIN_NUM"].ewm(span=12, adjust=False).mean().iloc[-1])
auto_min = max(8.0, round((ewma_min + combined_min_delta + restriction_min_adj) * 2) / 2)
projected_minutes = auto_min if override_minutes == 0.0 else override_minutes
projected_usg = float(np.clip(l10_usg + combined_usg_delta, 8.0, 45.0))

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
    np.where(
        regime == 0,
        rng.normal(base_min, hist_min_sd, N_SIMS),
        np.where(regime == 1, rng.normal(base_min - 5.5, 2.5, N_SIMS), rng.normal(base_min + 4.5, 1.5, N_SIMS)),
    ),
    4.0,
    53.0,
)

rates_df, proj_rates, dispersion_r = pd.DataFrame(), {}, {}
for stat in core_stats:
    per_min = player_df[stat] / np.maximum(player_df["MIN_NUM"], 1.0)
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
    stat: nbinom.ppf(
        u_corr[:, i],
        dispersion_r[stat],
        dispersion_r[stat] / (dispersion_r[stat] + np.maximum(0.02, t_mins * proj_rates[stat])),
    )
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
proj_mean = float(np.mean(p_sims))
proj_med = int(np.median(p_sims))
p25_stat, p75_stat = np.percentile(p_sims, [25, 75])
above_prob = float(np.mean(p_sims > benchmark_value) * 100.0)
below_prob = float(np.mean(p_sims < benchmark_value) * 100.0)
push_prob = float(np.mean(p_sims == benchmark_value) * 100.0)

table_specs = [
    ("Points", "PTS"),
    ("Rebounds", "REB"),
    ("Assists", "AST"),
    ("PRA", "PRA"),
    ("Reb + Ast", "RA"),
    ("3-Pointers Made", "FG3M"),
    ("Turnovers", "TOV"),
    ("Blocks", "BLK"),
    ("Steals", "STL"),
    ("FG Attempted", "FGA"),
    ("3PT Attempted", "FG3A"),
]
stat_col_map = dict(table_specs)
target_col = stat_col_map[stat_category]

# Shared historical game log prep
p_hist = hist_df[hist_df["athlete_display_name"] == player_name].sort_values("GAME_DT").copy()
norm_map = {
    "SAS": "SA",
    "SA": "SA",
    "GSW": "GS",
    "GS": "GS",
    "NYK": "NY",
    "NY": "NY",
    "NOP": "NO",
    "NO": "NO",
    "UTA": "UTAH",
    "UTAH": "UTAH",
    "WAS": "WSH",
    "WSH": "WSH",
}
target_opp = norm_map.get(o_clean, o_clean)

game_teams = hist_df[["game_id", "team_abbreviation"]].drop_duplicates()
opp_lookup = game_teams.merge(game_teams, on="game_id")
opp_lookup = opp_lookup[opp_lookup["team_abbreviation_x"] != opp_lookup["team_abbreviation_y"]].rename(
    columns={"team_abbreviation_x": "team_abbreviation", "team_abbreviation_y": "DERIVED_OPP"}
)
p_hist = p_hist.merge(opp_lookup, on=["game_id", "team_abbreviation"], how="left")
p_hist["OPP_NORM"] = p_hist["DERIVED_OPP"].map(lambda x: norm_map.get(str(x), str(x)))

# ==========================================
# HEADER
# ==========================================
st.title("🏀 NBA Monte Carlo Player Simulation Engine")
matchup_display = game_info["matchup"] if override_opponent == "AUTO" else f"{p_team} vs {o_clean} (Override)"
date_display = game_info["date_label"] if override_opponent == "AUTO" else f"Manual Matchup ({game_info['date_label']})"

st.subheader(f"{player_name} ({p_team} | {p_arch}, {loc_str}) vs {o_clean}")
st.info(
    f"📅 **Next Scheduled Game:** {matchup_display}  |  🕒 **{date_display}**  |  "
    f"Spread: **{expected_margin:+.1f}**  |  Total: **{expected_total:.1f}**"
)

# ==========================================
# PAGE 1: STATS & PROJECTIONS
# ==========================================
if st.session_state.active_page == "stats":
    if restriction_flag:
        st.warning(f"⚠️ **Minutes Restriction Alert:** {restriction_reason} (Auto-adjusted {restriction_min_adj:+.1f} min)")
    elif restriction_reason:
        st.warning(f"🩹 **Player Injury Status:** {restriction_reason}")

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric(f"Projected {stat_category}", f"{proj_mean:.2f}", f"Median: {proj_med}")
    c2.metric(f"Sim Over {benchmark_value}", f"{above_prob:.1f}%", f"{proj_mean - benchmark_value:+.2f} edge")
    c3.metric(f"Sim Under {benchmark_value}", f"{below_prob:.1f}%", f"Push: {push_prob:.1f}%" if push_prob > 0 else "No push")
    c4.metric("Projected Minutes", f"{projected_minutes:.1f}", f"{combined_min_delta + restriction_min_adj:+.1f} adj")
    c5.metric("Projected USG%", f"{projected_usg:.1f}%", f"Szn: {szn_usg:.1f}% ({combined_usg_delta:+.1f}%)")

    lean_side = "OVER" if above_prob > below_prob else ("UNDER" if below_prob > above_prob else "TOSS-UP")
    win_prob = max(above_prob, below_prob)
    confidence_tag = "Strong Lean" if win_prob >= 62.0 else ("Moderate Lean" if win_prob >= 55.0 else "Coin Flip")
    driver_parts = [
        f"{projected_minutes:.1f} proj mins",
        f"{projected_usg:.1f}% proj USG",
        f"vs #{int(o_row['DEF_RANK'])} Def / {dvp_m['PTS']:.2f}x {p_arch} DvP",
    ]
    if on_off_notes:
        driver_parts.append(", ".join(on_off_notes))
    if is_b2b:
        driver_parts.append("B2B fatigue (-2.5%)")

    st.success(
        f"🎲 **Monte Carlo Outcome Summary ({stat_category} vs {benchmark_value}):** "
        f"**{lean_side} {benchmark_value}** ({confidence_tag} — **{above_prob:.1f}% Over** / **{below_prob:.1f}% Under**). "
        f"Across 30,000 simulations, {player_name} averages **{proj_mean:.2f} {stat_category}** (Median: **{proj_med}**, "
        f"50% core range: **{int(p25_stat)}–{int(p75_stat)}**) driven by {' • '.join(driver_parts)}."
    )

    st.caption(
        f"Shot Split: {fg2_share:.0f}% 2PA / {fg3_share:.0f}% 3PA (TS%: {szn_ts:.1f}%) | "
        f"Pace: {expected_game_pace:.1f} | Implied Team Pts: {implied_team_pts:.1f} | B2B: {is_b2b} | "
        f"Positional DvP ({p_arch}): PTS {dvp_m['PTS']:.2f}x, REB {dvp_m['REB']:.2f}x, AST {dvp_m['AST']:.2f}x"
    )

    col_left, col_right = st.columns([1.2, 1])

    with col_left:
        st.markdown("### 📊 Stat Projections")
        rows = []
        for p_lbl, stat_key in table_specs:
            sims = all_sims[p_lbl]
            p25, p50, p75 = np.percentile(sims, [25, 50, 75])
            s_map = player_df[stat_key] / np.maximum(player_df["MIN_NUM"], 1.0)
            rows.append(
                {
                    "Stat": p_lbl,
                    "Szn/Min": round(float(s_map.mean()), 3),
                    "EWMA/Min": round(float(s_map.ewm(span=12, adjust=False).mean().iloc[-1]), 3),
                    "Proj Mean": round(float(np.mean(sims)), 2),
                    "Median": int(p50),
                    "25%-75%": f"{int(p25)} - {int(p75)}",
                }
            )
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    with col_right:
        st.markdown(f"### 📈 {stat_category} Sim Distribution")
        sim_vals, sim_counts = np.unique(p_sims.astype(int), return_counts=True)
        sim_probs = (sim_counts / N_SIMS) * 100.0
        over_cum = [float(np.mean(p_sims > v) * 100.0) for v in sim_vals]
        sim_colors = ["#4ade80" if v > benchmark_value else "#38bdf8" for v in sim_vals]

        fig_sim = go.Figure()
        fig_sim.add_trace(
            go.Bar(
                x=sim_vals,
                y=sim_probs,
                marker_color=sim_colors,
                marker_line=dict(color="#0f172a", width=1),
                customdata=over_cum,
                hovertemplate=(
                    f"<b>{stat_category}: %{{x}}</b><br>"
                    "Exact Prob: %{y:.1f}% | Over %{x}: %{customdata:.1f}%<extra></extra>"
                ),
                name="",
            )
        )
        fig_sim.add_vline(
            x=benchmark_value,
            line_dash="dash",
            line_color="#f87171",
            line_width=2,
            annotation_text=f"Line: {benchmark_value}",
            annotation_position="top right",
            annotation_font_color="#f87171",
        )
        fig_sim.add_vline(
            x=proj_mean,
            line_dash="solid",
            line_color="#4ade80",
            line_width=2,
            annotation_text=f"Mean: {proj_mean:.1f}",
            annotation_position="top left",
            annotation_font_color="#4ade80",
        )
        fig_sim.update_layout(
            template="plotly_dark",
            paper_bgcolor="#0e1117",
            plot_bgcolor="#0e1117",
            height=415,
            margin=dict(l=20, r=20, t=35, b=30),
            xaxis_title=stat_category,
            yaxis_title="Probability (%)",
            hovermode="closest",
            dragmode=False,
            hoverlabel=dict(bgcolor="#1e293b", bordercolor="#475569", font=dict(color="#f8fafc", size=11)),
            showlegend=False,
        )
        st.plotly_chart(fig_sim, use_container_width=True, config={"displayModeBar": False})

    # Historical Prop Log
    st.markdown(f"### 🎯 Historical Prop Log — {chart_window} ({stat_category} vs {benchmark_value})")
    if chart_window == "L5":
        log_df = p_hist.tail(5)
    elif chart_window == "L10":
        log_df = p_hist.tail(10)
    elif chart_window == "L20":
        log_df = p_hist.tail(20)
    elif chart_window == "H2H vs Opp":
        log_df = p_hist[p_hist["OPP_NORM"] == target_opp]
    else:
        log_df = p_hist[p_hist["season"] == 2027]

    if not log_df.empty:
        vals = log_df[target_col].to_numpy()
        hits = int(np.sum(vals > benchmark_value))
        misses = int(np.sum(vals < benchmark_value))
        pushes = int(np.sum(vals == benchmark_value))
        hit_rate = (hits / max(hits + misses, 1)) * 100.0
        avg_val = float(np.mean(vals))
        avg_min = float(log_df["MIN_NUM"].mean())

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Hit Rate", f"{hit_rate:.1f}%", f"{hits} of {len(vals)} Games")
        k2.metric("Window Average", f"{avg_val:.1f}", f"{avg_val - benchmark_value:+.1f} vs Line")
        k3.metric("Overs / Unders", f"{hits}W - {misses}L", f"Pushes: {pushes}")
        k4.metric("Avg Minutes", f"{avg_min:.1f} min", f"USG: {log_df['USG_PCT'].mean():.1f}%")

        labels = [
            f"{pd.Timestamp(dt).strftime('%m/%d')}\nvs {opp}"
            for dt, opp in zip(log_df["GAME_DT"], log_df["OPP_NORM"])
        ]
        bar_colors = ["#4ade80" if v > benchmark_value else "#f87171" for v in vals]

        fig_log = go.Figure()
        fig_log.add_trace(
            go.Bar(
                x=labels,
                y=vals,
                text=vals.astype(int),
                textposition="outside",
                marker_color=bar_colors,
                hovertemplate="<b>%{x}</b><br>" + f"{stat_category}: %{{y}}<extra></extra>",
            )
        )
        fig_log.add_hline(
            y=benchmark_value,
            line_dash="dash",
            line_color="#94a3b8",
            annotation_text=f"Line: {benchmark_value}",
            annotation_position="top right",
        )
        fig_log.update_layout(
            template="plotly_dark",
            paper_bgcolor="#0e1117",
            plot_bgcolor="#0e1117",
            height=360,
            margin=dict(l=20, r=20, t=30, b=30),
            yaxis_title=stat_category,
            hovermode="closest",
            dragmode=False,
            showlegend=False,
        )
        st.plotly_chart(fig_log, use_container_width=True, config={"displayModeBar": False})
    else:
        st.info("No historical games match the selected window yet.")

# ==========================================
# PAGE 2: NEWS, INJURIES & COMMUNITIES
# ==========================================
elif st.session_state.active_page == "news":
    st.markdown(f"### 📰 Live News, Injury Impact & Communities — {player_name}")

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Projected Minutes", f"{projected_minutes:.1f} min", f"{combined_min_delta + restriction_min_adj:+.1f} min impact")
    m2.metric("Projected USG%", f"{projected_usg:.1f}%", f"{combined_usg_delta:+.1f}% from OUTs")
    m3.metric("Active OUT Teammates", f"{len(injured_teammates)}", p_team)
    opp_inj = injuries_map.get(o_clean, [])
    m4.metric("Opponent Listed Injuries", f"{len(opp_inj)}", o_clean)

    col_inj, col_news = st.columns([1, 1.2])

    with col_inj:
        st.markdown(f"#### 🏥 {p_team} Injury Report")
        if team_injuries:
            for item in team_injuries:
                st.write(
                    f"**{item['name']}** — `{item['status']}`"
                    + (f" ({item['comment']})" if item["comment"] else "")
                )
        else:
            st.info(f"No players currently listed on {p_team}'s official ESPN injury report.")

        if impact_breakdown_rows:
            st.markdown("#### 🔄 Teammate On/Off Rotation Impact")
            st.dataframe(pd.DataFrame(impact_breakdown_rows), use_container_width=True, hide_index=True)

    with col_news:
        st.markdown(f"#### 📢 Latest Headlines ({player_name}, {p_team}, {o_clean})")
        relevant_news = [
            n
            for n in live_news
            if (player_name in n["tags"])
            or (p_team in n["tags"])
            or (o_clean in n["tags"])
            or (player_name.lower() in f"{n['headline']} {n['description']}".lower())
        ]
        display_news = relevant_news[:8] if relevant_news else live_news[:6]
        for art in display_news:
            st.markdown(f"**{art['headline']}**")
            if art["description"]:
                st.caption(art["description"])
            st.divider()

    st.markdown("#### 🌐 Communities Across Social Platforms")
    st.caption("Quick external search hubs for discussion, lineup notes, and film breakdowns (opens in a new tab).")

    q_player = quote_plus(f"{player_name} NBA")
    q_team = quote_plus(f"{p_team} NBA injury lineup")
    q_reddit_nba = quote_plus(f"{player_name} {p_team}")

    c_soc1, c_soc2, c_soc3, c_soc4 = st.columns(4)
    with c_soc1:
        st.link_button("r/nba Discussion", f"https://www.reddit.com/r/nba/search/?q={q_reddit_nba}&sort=new", use_container_width=True)
    with c_soc2:
        st.link_button(f"{p_team} Reddit Hub", f"https://www.reddit.com/search/?q={q_team}&sort=new", use_container_width=True)
    with c_soc3:
        st.link_button("X / Twitter Live Feed", f"https://x.com/search?q={q_player}&src=typed_query&f=live", use_container_width=True)
    with c_soc4:
        st.link_button("YouTube Film & Pods", f"https://www.youtube.com/results?search_query={q_player}", use_container_width=True)

# ==========================================
# PAGE 3: WALK-FORWARD BACKTESTING
# ==========================================
else:
    st.markdown(f"### 🧪 Walk-Forward Backtest — {player_name} ({stat_category} vs {benchmark_value})")
    st.caption(
        "Evaluates each historical game using only prior games (no future lookahead) with a rolling minutes × rate projection."
    )

    bt_df = p_hist.sort_values("GAME_DT").reset_index(drop=True)
    bt_records = []

    for idx in range(5, len(bt_df)):
        prior = bt_df.iloc[:idx]
        curr = bt_df.iloc[idx]

        prior_mins = prior["MIN_NUM"]
        prior_rate = prior[target_col] / np.maximum(prior_mins, 1.0)

        exp_m = float(prior_mins.ewm(span=12, adjust=False).mean().iloc[-1])
        exp_r = float(prior_rate.ewm(span=12, adjust=False).mean().iloc[-1])
        exp_val = exp_m * exp_r

        # Smooth probability estimate around benchmark_value
        sd_est = max(float(prior[target_col].tail(15).std()), 1.2)
        p_over = float(1.0 - norm.cdf((benchmark_value + 0.5 - exp_val) / sd_est))
        actual_val = float(curr[target_col])
        actual_over = 1.0 if actual_val > benchmark_value else 0.0
        brier = (p_over - actual_over) ** 2

        bt_records.append(
            {
                "Date": pd.Timestamp(curr["GAME_DT"]).strftime("%Y-%m-%d"),
                "Opp": curr["OPP_NORM"],
                "Proj": round(exp_val, 2),
                "Actual": int(actual_val),
                "P(Over)": round(p_over * 100.0, 1),
                "Result": "OVER" if actual_val > benchmark_value else ("UNDER" if actual_val < benchmark_value else "PUSH"),
                "Brier": round(brier, 4),
            }
        )

    if bt_records:
        bt_res_df = pd.DataFrame(bt_records)
        non_push = bt_res_df[bt_res_df["Result"] != "PUSH"]
        hit_pct = float((non_push["Result"] == "OVER").mean() * 100.0) if not non_push.empty else 0.0
        avg_brier = float(bt_res_df["Brier"].mean())
        mae = float(np.mean(np.abs(bt_res_df["Proj"] - bt_res_df["Actual"])))

        b1, b2, b3, b4 = st.columns(4)
        b1.metric("Backtest Games", f"{len(bt_res_df)}", "Prior-only walk-forward")
        b2.metric("Actual Over Rate", f"{hit_pct:.1f}%", f"Line: {benchmark_value}")
        b3.metric("Mean Abs Error", f"{mae:.2f}", stat_category)
        b4.metric("Avg Brier Score", f"{avg_brier:.4f}", "Lower is better (<0.25)")

        # Calibration buckets
        bt_res_df["Prob Bucket"] = pd.cut(
            bt_res_df["P(Over)"],
            bins=[0, 45, 55, 65, 100],
            labels=["<45%", "45–55%", "55–65%", "65%+"],
            include_lowest=True,
        )
        cal_rows = []
        for bkt, grp in bt_res_df[bt_res_df["Result"] != "PUSH"].groupby("Prob Bucket", observed=False):
            if len(grp) > 0:
                cal_rows.append(
                    {
                        "Predicted Bucket": str(bkt),
                        "Games": len(grp),
                        "Avg Pred P(Over) %": round(float(grp["P(Over)"].mean()), 1),
                        "Actual Over %": round(float((grp["Result"] == "OVER").mean() * 100.0), 1),
                    }
                )
        if cal_rows:
            st.markdown("#### 📐 Calibration Check")
            st.dataframe(pd.DataFrame(cal_rows), use_container_width=True, hide_index=True)

        st.markdown("#### 📋 Game-by-Game Backtest Log")
        st.dataframe(bt_res_df.iloc[::-1], use_container_width=True, hide_index=True)
    else:
        st.info("Not enough prior games for this player to run a walk-forward backtest yet.")

# ==========================================
# FIXED CIRCULAR BOTTOM NAVIGATION DOCK
# ==========================================
with st.container(key="nav_dock"):
    n1, n2, n3 = st.columns(3)

    with n1:
        st.button(
            "📊",
            key="nav_stats",
            help="Stats & Projections",
            on_click=set_page,
            args=("stats",),
        )
        st.markdown('<div class="nav-caption">Stats</div>', unsafe_allow_html=True)

    with n2:
        st.button(
            "🌐",
            key="nav_news",
            help="News, Injuries & Communities",
            on_click=set_page,
            args=("news",),
        )
        st.markdown('<div class="nav-caption">News & Social</div>', unsafe_allow_html=True)

    with n3:
        st.button(
            "🧪",
            key="nav_backtest",
            help="Backtesting",
            on_click=set_page,
            args=("backtest",),
        )
        st.markdown('<div class="nav-caption">Backtest</div>', unsafe_allow_html=True)

# Highlight the active circular icon button via CSS class injection
active_key = f"nav_{st.session_state.active_page}"
st.markdown(
    f"""
    <script>
    const doc = window.parent.document;
    ["nav_stats", "nav_news", "nav_backtest"].forEach(k => {{
        const el = doc.querySelector(".st-key-" + k);
        if (el) {{
            if (k === "{active_key}") el.classList.add("active-nav");
            else el.classList.remove("active-nav");
        }}
    }});
    </script>
    """,
    unsafe_allow_html=True,
)
