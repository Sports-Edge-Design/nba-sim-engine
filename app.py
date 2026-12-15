import os
import datetime
from zoneinfo import ZoneInfo
import requests
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from scipy.stats import norm, nbinom
# ==========================================
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Orbitron:wght@500;700;800&family=Inter:wght@400;500;600;700&display=swap');

    /* Main App Canvas with Subtle Cyber Grid & Radial Glow */
    .stApp {
        background-color: #060913 !important;
        background-image: 
            radial-gradient(circle at 15% 15%, rgba(56, 189, 248, 0.08) 0%, transparent 45%),
            radial-gradient(circle at 85% 25%, rgba(16, 185, 129, 0.07) 0%, transparent 45%),
            linear-gradient(rgba(56, 189, 248, 0.03) 1px, transparent 1px),
            linear-gradient(90deg, rgba(56, 189, 248, 0.03) 1px, transparent 1px) !important;
        background-size: 100% 100%, 100% 100%, 36px 36px, 36px 36px !important;
        color: #e2e8f0 !important;
        font-family: 'Inter', sans-serif !important;
    }

    .block-container {
        max-width: 1220px !important;
        width: 96% !important;
        margin: 0 auto !important;
        padding-top: 1.5rem !important;
        padding-bottom: 3rem !important;
    }

    /* Futuristic Display Headings */
    h1 {
        font-family: 'Orbitron', sans-serif !important;
        letter-spacing: 0.04em !important;
        background: linear-gradient(90deg, #38bdf8, #34d399, #818cf8);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-weight: 800 !important;
        text-shadow: 0 0 24px rgba(56, 189, 248, 0.25);
    }

    h2, h3 {
        font-family: 'Orbitron', sans-serif !important;
        letter-spacing: 0.03em !important;
        color: #f8fafc !important;
        font-weight: 700 !important;
    }

    /* Unified Glassmorphic Neon Cards (Metrics & Charts) */
    div[data-testid="stMetric"] {
        background: linear-gradient(145deg, rgba(15, 23, 42, 0.88), rgba(9, 13, 26, 0.94)) !important;
        border: 1px solid rgba(56, 189, 248, 0.30) !important;
        box-shadow: 0 4px 20px rgba(0, 0, 0, 0.45), inset 0 0 14px rgba(56, 189, 248, 0.06) !important;
        border-radius: 12px !important;
        padding: 12px 14px !important;
        min-height: 98px !important;
        backdrop-filter: blur(8px) !important;
        transition: border-color 0.2s ease, transform 0.2s ease !important;
    }

    div[data-testid="stMetric"]:hover {
        border-color: rgba(56, 189, 248, 0.65) !important;
        transform: translateY(-1px) !important;
    }

    div[data-testid="stMetricLabel"] {
        color: #94a3b8 !important;
        font-size: 0.76rem !important;
        text-transform: uppercase !important;
        letter-spacing: 0.06em !important;
    }

    div[data-testid="stMetricValue"] {
        font-family: 'Orbitron', sans-serif !important;
        font-size: 1.42rem !important;
        color: #f8fafc !important;
        text-shadow: 0 0 12px rgba(56, 189, 248, 0.35) !important;
    }

    /* Matching Rounded Neon Glass Panel for All Plotly Graphs */
    div[data-testid="stPlotlyChart"] {
        background: linear-gradient(145deg, rgba(15, 23, 42, 0.88), rgba(9, 13, 26, 0.94)) !important;
        border: 1px solid rgba(56, 189, 248, 0.30) !important;
        box-shadow: 0 4px 22px rgba(0, 0, 0, 0.5), inset 0 0 16px rgba(56, 189, 248, 0.06) !important;
        border-radius: 12px !important;
        padding: 8px 10px 4px 10px !important;
        overflow: hidden !important;
        backdrop-filter: blur(8px) !important;
        transition: border-color 0.2s ease !important;
    }

    div[data-testid="stPlotlyChart"]:hover {
        border-color: rgba(56, 189, 248, 0.60) !important;
    }

    /* Custom HUD Table Hover Effect */
    .hud-table-wrap:hover {
        border-color: rgba(56, 189, 248, 0.60) !important;
    }
    .hud-table tr:hover td {
      background-color: rgba(56, 189, 248, 0.08) !important;
    }

    /* Futuristic Cyber-HUD Frame for st.data_editor (Calibration Tracker) */
    div[data-testid="stDataFrame"],
    div[data-testid="stDataEditor"] {
        background: linear-gradient(145deg, rgba(15, 23, 42, 0.88), rgba(9, 13, 26, 0.94)) !important;
        border: 1px solid rgba(56, 189, 248, 0.35) !important;
        border-radius: 12px !important;
        box-shadow: 0 4px 22px rgba(0, 0, 0, 0.5), inset 0 0 16px rgba(56, 189, 248, 0.08) !important;
        overflow: hidden !important;
        padding: 4px !important;
        transition: border-color 0.2s ease, box-shadow 0.2s ease !important;
    }

    div[data-testid="stDataFrame"]:hover,
    div[data-testid="stDataEditor"]:hover {
        border-color: rgba(56, 189, 248, 0.70) !important;
        box-shadow: 0 0 20px rgba(56, 189, 248, 0.20) !important;
    }

    /* Glassmorphic Expander & Section Cards */
    div[data-testid="stExpander"] {
        background: linear-gradient(145deg, rgba(15, 23, 42, 0.85), rgba(9, 13, 26, 0.92)) !important;
        border: 1px solid rgba(56, 189, 248, 0.30) !important;
        border-radius: 12px !important;
        box-shadow: 0 4px 18px rgba(0, 0, 0, 0.45) !important;
    }

    /* Glowing Cyan Divider Lines */
    hr {
        border: none !important;
        height: 1px !important;
        background: linear-gradient(90deg, transparent, rgba(56, 189, 248, 0.45), rgba(52, 211, 153, 0.35), transparent) !important;
        margin: 1.4rem 0 !important;
    }

    /* Sidebar Futuristic Panel */
    section[data-testid="stSidebar"] {
        background-color: rgba(56, 189, 248, 0.08) !important;
    }

    /* Sidebar Futuristic Panel */
    section[data-testid="stSidebar"] {
        background-color: #080c18 !important;
        border-right: 1px solid rgba(56, 189, 248, 0.22) !important;
    }

    /* Sleek Glass Alerts / Banners */
    div[data-testid="stAlert"] {
        background: linear-gradient(145deg, rgba(15, 23, 42, 0.85), rgba(9, 13, 26, 0.92)) !important;
        border: 1px solid rgba(56, 189, 248, 0.35) !important;
        border-radius: 12px !important;
        box-shadow: 0 4px 18px rgba(0, 0, 0, 0.4) !important;
        backdrop-filter: blur(6px) !important;
    }

    /* Futuristic Navigation & Link Buttons */
    div.stButton > button,
    div[data-testid="stLinkButton"] > a {
        background: linear-gradient(135deg, rgba(15, 23, 42, 0.92), rgba(22, 33, 56, 0.88)) !important;
        border: 1px solid rgba(56, 189, 248, 0.35) !important;
        color: #e2e8f0 !important;
        border-radius: 12px !important;
        font-weight: 600 !important;
        letter-spacing: 0.03em !important;
        box-shadow: 0 0 14px rgba(56, 189, 248, 0.12) !important;
        transition: all 0.2s ease !important;
    }

    div.stButton > button:hover:not(:disabled),
    div[data-testid="stLinkButton"] > a:hover {
        border-color: #38bdf8 !important;
        color: #ffffff !important;
        box-shadow: 0 0 18px rgba(56, 189, 248, 0.35) !important;
    }

    div.stButton > button:disabled {
        opacity: 0.45 !important;
        border-color: rgba(148, 163, 184, 0.2) !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

if "active_page" not in st.session_state:
    st.session_state.active_page = "stats"
if "projection_log" not in st.session_state:
    st.session_state.projection_log = []

def go_to_stats():
    st.session_state.active_page = "stats"

def go_to_backtest():
    st.session_state.active_page = "backtest"
def go_to_fantasy():
    st.session_state.active_page = "fantasy"
def render_hud_table(df):
    header_html = "".join(
        f"<th style='padding:10px 12px; text-align:left; font-family:Orbitron,sans-serif; font-size:11px; "
        f"letter-spacing:0.06em; text-transform:uppercase; color:#38bdf8; background:#0f172a; "
        f"border-bottom:1px solid rgba(56,189,248,0.3); white-space:nowrap;'>{col}</th>"
        for col in df.columns
    )
    rows_html = ""
    for idx, row in df.reset_index(drop=True).iterrows():
        row_bg = "#090e1c" if idx % 2 == 0 else "#0c1326"
        cells = "".join(
            f"<td style='padding:8.5px 12px; font-size:13px; color:#e2e8f0; "
            f"border-bottom:1px solid rgba(56,189,248,0.10);'>{val}</td>"
            for val in row
        )
        rows_html += f"<tr style='background:{row_bg};'>{cells}</tr>"

    table_html = f"""
    <div class="hud-table-wrap" style="background:linear-gradient(145deg, rgba(15,23,42,0.88), rgba(9,13,26,0.94));
                border:1px solid rgba(56,189,248,0.30); border-radius:12px; overflow-x:auto;
                box-shadow:0 4px 22px rgba(0,0,0,0.5), inset 0 0 16px rgba(56,189,248,0.06);
                margin-bottom:14px; transition:border-color 0.2s ease;">
        <table class="hud-table" style="width:100%; border-collapse:collapse; font-family:Inter,sans-serif;">
            <thead><tr>{header_html}</tr></thead>
            <tbody>{rows_html}</tbody>
        </table>
    </div>
    """
    st.markdown(table_html, unsafe_allow_html=True)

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
    if "athlete_id" in hist.columns and "game_id" in hist.columns:
        hist = hist.drop_duplicates(subset=["game_id", "athlete_id"])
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

    # Guard against corrupted ESPN box-score rows (e.g., cumulative or shifted stats)
    stat_caps = {"PTS": 85, "REB": 35, "AST": 30, "FG3M": 18, "TOV": 15, "BLK": 15, "STL": 15, "FGA": 50, "FG3A": 30, "FTA": 35, "OREB": 20}
    for col, cap_val in stat_caps.items():
        hist[col] = np.clip(hist[col], 0, cap_val)
        
    hist["PRA"] = hist["PTS"] + hist["REB"] + hist["AST"]
    hist["RA"] = hist["REB"] + hist["AST"]
    hist["FPTS"] = (
        hist["PTS"] * 1.0
        + hist["REB"] * 1.2
        + hist["AST"] * 1.5
        + hist["BLK"] * 3.0
        + hist["STL"] * 3.0
        - hist["TOV"] * 1.0
    )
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
        5.0, 50.0
    )
    hist["TS_PCT"] = np.where(
        (hist["FGA"] + 0.44 * hist["FTA"]) > 0,
        100.0 * hist["PTS"] / (2.0 * (hist["FGA"] + 0.44 * hist["FTA"])),
        0.0
    )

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
        FGA=("FGA", "sum"), FTA=("FTA", "sum"),
        OREB=("OREB", "sum"), TOV=("TOV", "sum"),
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


@st.cache_data(ttl=600, show_spinner="Fetching upcoming NBA schedule & matchup metrics...")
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
                    if odds_l else (0.0, 224.0)
                )

                if h_a not in slate:
                    slate[h_a] = {
                        "opp": a_a, "spread": sp_h, "total": ou, "home": True,
                        "date_label": date_label, "game_date": game_date_norm, "matchup": f"{a_a} @ {h_a}"
                    }
                if a_a not in slate:
                    slate[a_a] = {
                        "opp": h_a, "spread": -sp_h, "total": ou, "home": False,
                        "date_label": date_label, "game_date": game_date_norm, "matchup": f"{a_a} @ {h_a}"
                    }
        except Exception:
            continue
    return slate


@st.cache_data(ttl=300, show_spinner="Fetching live NBA injury report & news...")
def get_live_injuries_and_news():
    abbr_fix = {
        "GSW": "GS", "NYK": "NY", "SAS": "SA", "NOP": "NO", "UTA": "UTAH", "WAS": "WSH",
        "PHX": "PHX", "BKN": "BKN", "CHA": "CHA", "CHI": "CHI", "CLE": "CLE", "DAL": "DAL",
        "DEN": "DEN", "DET": "DET", "HOU": "HOU", "IND": "IND", "LAC": "LAC", "LAL": "LAL",
        "MEM": "MEM", "MIA": "MIA", "MIL": "MIL", "MIN": "MIN", "OKC": "OKC", "ORL": "ORL",
        "PHI": "PHI", "POR": "POR", "SAC": "SAC", "TOR": "TOR", "ATL": "ATL", "BOS": "BOS",
    }
    team_name_to_abbr = {
        "Atlanta Hawks": "ATL", "Boston Celtics": "BOS", "Brooklyn Nets": "BKN",
        "Charlotte Hornets": "CHA", "Chicago Bulls": "CHI", "Cleveland Cavaliers": "CLE",
        "Dallas Mavericks": "DAL", "Denver Nuggets": "DEN", "Detroit Pistons": "DET",
        "Golden State Warriors": "GS", "Houston Rockets": "HOU", "Indiana Pacers": "IND",
        "LA Clippers": "LAC", "Los Angeles Clippers": "LAC", "Los Angeles Lakers": "LAL",
        "Memphis Grizzlies": "MEM", "Miami Heat": "MIA", "Milwaukee Bucks": "MIL",
        "Minnesota Timberwolves": "MIN", "New Orleans Pelicans": "NO", "New York Knicks": "NY",
        "Oklahoma City Thunder": "OKC", "Orlando Magic": "ORL", "Philadelphia 76ers": "PHI",
        "Phoenix Suns": "PHX", "Portland Trail Blazers": "POR", "Sacramento Kings": "SAC",
        "San Antonio Spurs": "SA", "Toronto Raptors": "TOR", "Utah Jazz": "UTAH",
        "Washington Wizards": "WSH",
    }

    injuries_by_team = {}
    news_items = []
    headers = {"User-Agent": "Mozilla/5.0"}

    # 1. Fetch Live ESPN News First (catches breaking late scratches & minutes limits)
    try:
        news_url = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/news?limit=50"
        news_data = requests.get(news_url, headers=headers, timeout=8).json()
        for art in news_data.get("articles", []):
            headline = art.get("headline", "")
            desc = art.get("description", "")
            published = art.get("published", "")
            cats = art.get("categories", [])
            tags = set()
            article_teams = set()
            article_athletes = set()

            for c in cats:
                if c.get("type") == "team":
                    t_info = c.get("team", {})
                    t_abbr = t_info.get("abbreviation", "")
                    t_name = t_info.get("description", "") or t_info.get("displayName", "")
                    resolved = abbr_fix.get(t_abbr, team_name_to_abbr.get(t_name, t_abbr))
                    if resolved:
                        tags.add(resolved)
                        article_teams.add(resolved)
                elif c.get("type") == "athlete":
                    a_name = c.get("athlete", {}).get("description", "")
                    if a_name:
                        tags.add(a_name)
                        article_athletes.add(a_name)

            news_items.append({
                "headline": headline,
                "description": desc,
                "published": published,
                "tags": tags,
                "teams": article_teams,
                "athletes": article_athletes,
            })
    except Exception:
        pass

    # 2. Fetch Official ESPN NBA Injuries Endpoint
    try:
        inj_url = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/injuries"
        inj_data = requests.get(inj_url, headers=headers, timeout=8).json()
        for team_entry in inj_data.get("injuries", []):
            t_obj = team_entry.get("team", {})
            raw_abbr = t_obj.get("abbreviation", "")
            raw_name = t_obj.get("displayName", "") or team_entry.get("displayName", "")
            team_abbr = abbr_fix.get(raw_abbr, team_name_to_abbr.get(raw_name, raw_abbr))

            team_list = injuries_by_team.setdefault(team_abbr, [])
            for item in team_entry.get("injuries", []):
                athlete = item.get("athlete", {})
                name = athlete.get("displayName", "") or athlete.get("fullName", "")
                status = item.get("status", "Unknown")
                short_comment = item.get("shortComment", "") or item.get("longComment", "")
                details = item.get("details", {})
                inj_type = details.get("type", "")
                return_date = details.get("returnDate", "")
                if name and not any(existing["name"] == name for existing in team_list):
                    team_list.append({
                        "name": name,
                        "status": status,
                        "type": inj_type,
                        "return_date": return_date,
                        "comment": short_comment,
                    })
    except Exception:
        pass

    # 3. Cross-Sync Breaking "Ruled Out" News Headlines into the Team Injury List
    out_phrases = ("rule out", "ruled out", "will not play", "won't play", "sidelined", "out for")
    for n in news_items:
        h_low = n["headline"].lower()
        if any(p in h_low for p in out_phrases):
            for t_abbr in n["teams"]:
                team_list = injuries_by_team.setdefault(t_abbr, [])
                for a_name in n["athletes"]:
                    if a_name.lower() in h_low and not any(x["name"] == a_name for x in team_list):
                        team_list.append({
                            "name": a_name,
                            "status": "Out",
                            "type": "Breaking News",
                            "return_date": "",
                            "comment": n["headline"],
                        })

    fetched_ts = datetime.datetime.now(ZoneInfo("America/New_York")).strftime("%I:%M %p ET")
    return injuries_by_team, news_items, fetched_ts

@st.cache_data(ttl=1800, show_spinner="Fetching live ESPN Fantasy Basketball projections...")
def get_espn_fantasy_projections(season_year=2027):
    """
    Fetches public ESPN Fantasy Basketball player projections (statSourceId == 1).
    ESPN Stat IDs: 0=PTS, 1=BLK, 2=STL, 3=AST, 6=REB, 11=TOV, 13=FGM, 14=FGA, 17=3PM, 18=3PA, 40=MIN
    """
    url = f"https://lm-api-reads.fantasy.espn.com/apis/v3/games/fba/seasons/{season_year}/segments/0/leaguedefaults/1?view=kona_player_info"
    headers = {
        "User-Agent": "Mozilla/5.0",
        "X-Fantasy-Filter": '{"players":{"limit":600,"sortPercOwned":{"sortPriority":1,"sortAsc":false}}}',
    }
    proj_lookup = {}
    try:
        resp = requests.get(url, headers=headers, timeout=10).json()
        for entry in resp.get("players", []):
            p_info = entry.get("player", {})
            full_name = p_info.get("fullName", "")
            if not full_name:
                continue

            best_stats = {}
            for st_obj in p_info.get("stats", []):
                if st_obj.get("statSourceId") == 1 and st_obj.get("seasonId") == season_year:
                    avg_map = st_obj.get("averageStats") or st_obj.get("stats") or {}
                    if avg_map:
                        best_stats = avg_map
                        if st_obj.get("statSplitTypeId") in (1, 2):
                            break

            if best_stats:
                pts = float(best_stats.get("0", 0.0))
                reb = float(best_stats.get("6", 0.0))
                ast = float(best_stats.get("3", 0.0))
                fg3m = float(best_stats.get("17", 0.0))
                stl = float(best_stats.get("2", 0.0))
                blk = float(best_stats.get("1", 0.0))
                tov = float(best_stats.get("11", 0.0))
                fga = float(best_stats.get("14", 0.0))
                fg3a = float(best_stats.get("18", 0.0))
                mins = float(best_stats.get("40", 0.0))
                fpts = pts + reb + (2.0 * ast) + (4.0 * stl) + (4.0 * blk) - (2.0 * tov) + fg3m

                proj_lookup[full_name.lower()] = {
                    "Player": full_name,
                    "MIN": round(mins, 1),
                    "PTS": round(pts, 1),
                    "REB": round(reb, 1),
                    "AST": round(ast, 1),
                    "PRA": round(pts + reb + ast, 1),
                    "RA": round(reb + ast, 1),
                    "FG3M": round(fg3m, 1),
                    "STL": round(stl, 1),
                    "BLK": round(blk, 1),
                    "TOV": round(tov, 1),
                    "FGA": round(fga, 1),
                    "FG3A": round(fg3a, 1),
                    "ESPN_FPTS": round(fpts, 1),
                }
    except Exception:
        pass
    return proj_lookup
@st.cache_data(ttl=900, show_spinner="Fetching live DFS prop lines...")
def get_live_dfs_prop_lines():
    """Fetches and merges live NBA player prop lines across PrizePicks, Underdog, and Odds API."""
    import re

    def norm_name(raw_name):
        s = raw_name.strip().lower()
        s = re.sub(r"[.\'\-]", "", s)
        s = re.sub(r"\s+(jr|sr|ii|iii|iv)$", "", s)
        return re.sub(r"\s+", " ", s).strip()

    props_map = {}
    diagnostics = []
    unmapped_stats = set()

    # Lowercase normalized keys across PrizePicks, Underdog, and The Odds API
    stat_map = {
        # PrizePicks labels
        "points": "PTS",
        "pts+rebs+asts": "PRA",
        "points + rebounds + assists": "PRA",
        "rebounds": "REB",
        "assists": "AST",
        "rebs+asts": "RA",
        "rebounds + assists": "RA",
        "3-pt made": "3PM",
        "3-pointers made": "3PM",
        "three pointers made": "3PM",
        "turnovers": "TOV",
        "blocked shots": "BLK",
        "blocks": "BLK",
        "steals": "STL",
        "fg attempted": "FGA",
        "field goals attempted": "FGA",
        "3-pt attempted": "3PA",
        "3-pointers attempted": "3PA",
        "three pointers attempted": "3PA",
        # Underdog Fantasy stat keys
        "pts_rebs_asts": "PRA",
        "rebounds_assists": "RA",
        "three_points_made": "3PM",
        "field_goals_attempted": "FGA",
        "three_points_attempted": "3PA",
        # The Odds API market keys
        "player_points": "PTS",
        "player_points_rebounds_assists": "PRA",
        "player_rebounds": "REB",
        "player_assists": "AST",
        "player_rebounds_assists": "RA",
        "player_threes": "3PM",
        "player_turnovers": "TOV",
        "player_blocks": "BLK",
        "player_steals": "STL",
        "player_field_goals_attempted": "FGA",
        "player_three_pointers_attempted": "3PA",
        "fantasy score": "FPTS",
        "fantasy points": "FPTS",
        "fantasy_points": "FPTS",
        "nba_fantasy_pts": "FPTS",
    }

    # 1. PrizePicks full board (prefer standard line, fallback to goblin/demon if standard isn't posted)
    pp_headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
        "Accept": "application/json, text/plain, */*",
        "Accept-Language": "en-US,en;q=0.9",
        "Referer": "https://app.prizepicks.com/",
        "Origin": "https://app.prizepicks.com",
    }
    for pp_host in ["partner-api.prizepicks.com", "api.prizepicks.com"]:
        try:
            r = requests.get(
                f"https://{pp_host}/projections?league_id=7&per_page=1000",
                headers=pp_headers,
                timeout=8,
            )
            diagnostics.append(f"{pp_host}: HTTP {r.status_code}")
            if r.status_code == 200:
                resp = r.json()
                players = {
                    item.get("id"): item.get("attributes", {}).get("name", "")
                    for item in resp.get("included", [])
                    if item.get("type") == "new_player"
                }
                # Sort so "standard" lines are written first, and goblin/demon fill any missing markets
                projs = sorted(
                    resp.get("data", []),
                    key=lambda x: 0 if x.get("attributes", {}).get("odds_type", "standard") == "standard" else 1,
                )
                for proj in projs:
                    attrs = proj.get("attributes", {})
                    if str(attrs.get("odds_type", "standard")).lower() != "standard":
                        continue
                    raw_stat = str(attrs.get("stat_type", "")).strip()
                    stat_type = stat_map.get(raw_stat.lower())
                    if not stat_type:
                        if raw_stat:
                            unmapped_stats.add(raw_stat)
                        continue
                    line_score = attrs.get("line_score")
                    p_id = proj.get("relationships", {}).get("new_player", {}).get("data", {}).get("id")
                    p_name = norm_name(players.get(p_id, ""))
                    if p_name and line_score is not None:
                        props_map.setdefault(p_name, {}).setdefault(stat_type, float(line_score))
                if props_map:
                    break
        except Exception as e:
            diagnostics.append(f"{pp_host}: {type(e).__name__}")

    # 2. Merge Underdog Fantasy lines to fill any remaining gaps
    ud_headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
        "Accept": "application/json",
    }
    try:
        r2 = requests.get(
            "https://api.underdogfantasy.com/beta/v5/over_under_lines",
            headers=ud_headers,
            timeout=10,
        )
        diagnostics.append(f"underdog: HTTP {r2.status_code}")
        if r2.status_code == 200:
            ud = r2.json()
            players = {
                p.get("id"): norm_name(f"{p.get('first_name', '')} {p.get('last_name', '')}")
                for p in ud.get("players", [])
                if p.get("sport_id") == "NBA"
            }
            appearances = {a.get("id"): a.get("player_id") for a in ud.get("appearances", [])}
            for line in ud.get("over_under_lines", []):
                if line.get("status") != "active":
                    continue
                ou = line.get("over_under", {})
                app_stat = ou.get("appearance_stat", {})
                p_id = appearances.get(app_stat.get("appearance_id"))
                p_name = players.get(p_id, "")
                raw_stat = str(app_stat.get("stat", "")).strip()
                stat_type = stat_map.get(raw_stat.lower())
                stat_val = line.get("stat_value")
                if p_name and stat_type and stat_val is not None:
                    props_map.setdefault(p_name, {}).setdefault(stat_type, float(stat_val))
    except Exception as e:
        diagnostics.append(f"underdog: {type(e).__name__}")

    # 3. Merge The Odds API (if ODDS_API_KEY is set in st.secrets)
    odds_key = st.secrets.get("ODDS_API_KEY", "") if hasattr(st, "secrets") else ""
    if odds_key:
        try:
            ev_r = requests.get(
                f"https://api.the-odds-api.com/v4/sports/basketball_nba/events?apiKey={odds_key}",
                timeout=8,
            )
            diagnostics.append(f"odds-api events: HTTP {ev_r.status_code}")
            if ev_r.status_code == 200:
                markets = "player_points,player_points_rebounds_assists,player_rebounds,player_assists,player_rebounds_assists,player_threes,player_turnovers,player_blocks,player_steals"
                for ev in ev_r.json()[:10]:
                    pr = requests.get(
                        f"https://api.the-odds-api.com/v4/sports/basketball_nba/events/{ev['id']}/odds?apiKey={odds_key}&regions=us,us_dfs&markets={markets}&oddsFormat=american",
                        timeout=8,
                    )
                    if pr.status_code != 200:
                        continue
                    for bm in pr.json().get("bookmakers", []):
                        for mkt in bm.get("markets", []):
                            s_key = stat_map.get(mkt.get("key", "").lower())
                            if not s_key:
                                continue
                            for out in mkt.get("outcomes", []):
                                if out.get("name") == "Over" and out.get("description") and out.get("point") is not None:
                                    p_name = norm_name(out["description"])
                                    props_map.setdefault(p_name, {}).setdefault(s_key, float(out["point"]))
        except Exception as e:
            diagnostics.append(f"odds-api: {type(e).__name__}")

    if unmapped_stats:
        diagnostics.append(f"other-labels: {', '.join(sorted(unmapped_stats)[:6])}")

    return props_map, " | ".join(diagnostics) 

import re

def normalize_player_key(raw_name: str) -> str:
    s = str(raw_name).strip().lower()
    s = re.sub(r"[.\'\-]", "", s)
    s = re.sub(r"\s+(jr|sr|ii|iii|iv)$", "", s)
    return re.sub(r"\s+", " ", s).strip()


def go_to_edges():
    st.session_state.active_page = "edges"


def render_nav_bar(team_injuries):
    cur = st.session_state.active_page
    b1, b2, b3, b4 = st.columns(4)
    with b1:
        st.button("📊 Stats & Sims", on_click=go_to_stats, use_container_width=True, disabled=(cur == "stats"), key=f"{cur}_nav1")
    with b2:
        st.button("🎯 Backtesting & Calibration", on_click=go_to_backtest, use_container_width=True, disabled=(cur == "backtest"), key=f"{cur}_nav2")
    with b3:
        st.button("🏆 DFS Prop Lines", on_click=go_to_fantasy, use_container_width=True, disabled=(cur == "fantasy"), key=f"{cur}_nav3")
    with b4:
        st.button("⚡ Top Picks", on_click=go_to_edges, use_container_width=True, disabled=(cur == "edges"), key=f"{cur}_nav4")

@st.cache_data(ttl=600, show_spinner=False)
def run_player_mc_core(
    player_name: str,
    reg_df: pd.DataFrame,
    hist_df: pd.DataFrame,
    ts_df: pd.DataFrame,
    dvp_df: pd.DataFrame,
    slate: dict,
    injuries_map: dict,
    n_sims: int = 10000,
    seed: int = 42,
    _engine_v: int = 2,
):
    """Runs the calibrated Monte Carlo engine for a single player using live schedule & injuries."""
    player_df = reg_df[reg_df["athlete_display_name"] == player_name].sort_values("GAME_DT").copy()
    if len(player_df) < 5:
        return None

    player_full_hist = hist_df[hist_df["athlete_display_name"] == player_name].sort_values("GAME_DT").copy()
    p_team = player_df["team_abbreviation"].iloc[-1]
    if p_team not in slate:
        return None

    game_info = slate[p_team]
    p_arch = player_df["ARCHETYPE"].iloc[-1]
    p_row_matches = ts_df[ts_df["team_abbreviation"] == p_team]
    if p_row_matches.empty:
        return None
    p_row = p_row_matches.iloc[0]

    espn_abbr_map = {"SAS": "SA", "GSW": "GS", "NYK": "NY", "NOP": "NO", "UTA": "UTAH", "WAS": "WSH"}
    o_clean = espn_abbr_map.get(game_info["opp"], game_info["opp"])
    o_row_matches = ts_df[ts_df["team_abbreviation"] == o_clean]
    if o_row_matches.empty:
        return None
    o_row = o_row_matches.iloc[0]

    # Skip if player themselves is listed OUT / Doubtful / Suspended
    team_injuries = injuries_map.get(p_team, [])
    player_own_inj = next((inj for inj in team_injuries if inj["name"] == player_name), None)
    restriction_flag = False
    restriction_min_adj = 0.0
    if player_own_inj:
        st_low = player_own_inj["status"].lower()
        c_low = player_own_inj["comment"].lower()
        if any(k in st_low for k in ["out", "suspend", "doubtful", "inactive"]):
            return None
        if any(k in c_low for k in ["restriction", "limit", "minute", "ramp", "conditioning"]):
            restriction_flag = True
            restriction_min_adj = -5.0

    # Dampened Environment, Pace, B2B & Location Multipliers (prevents triple-counting)
    expected_margin = game_info["spread"]
    expected_total = game_info["total"]
    lg_avg_pace = float(ts_df["PACE"].mean())
    expected_game_pace = 0.5 * (float(p_row["PACE"]) + float(o_row["PACE"]))
    pace_mult = float(np.clip(expected_game_pace / lg_avg_pace, 0.95, 1.05))
    implied_team_pts = (expected_total / 2.0) - (expected_margin / 2.0)
    raw_pts_env = float(np.clip(implied_team_pts / float(p_row["TEAM_PPG"]), 0.93, 1.07))
    pts_env_ratio = 1.0 + 0.55 * (raw_pts_env - 1.0)
    env_mult = 0.45 * pace_mult + 0.55 * pts_env_ratio

    team_games_dates = reg_df[reg_df["team_abbreviation"] == p_team]["GAME_DT"].drop_duplicates().sort_values()
    is_b2b = ((game_info["game_date"] - team_games_dates.iloc[-1].normalize()).days == 1) if not team_games_dates.empty else False
    b2b_mult = 0.985 if is_b2b else 1.0

    loc_str = "HOME" if game_info["home"] else "AWAY"
    loc_mult = 1.0
    if "home_away" in player_full_hist.columns:
        sub_loc = player_full_hist[player_full_hist["home_away"].astype(str).str.lower() == loc_str.lower()]
        if len(sub_loc) >= 15:
            all_pra_m = (player_full_hist["PRA"] / player_full_hist["MIN_NUM"]).mean()
            loc_pra_m = (sub_loc["PRA"] / sub_loc["MIN_NUM"]).mean()
            raw_loc_mult = float(np.clip(loc_pra_m / max(all_pra_m, 0.05), 0.95, 1.05))
            loc_mult = 1.0 + 0.40 * (raw_loc_mult - 1.0)

    # Automatic Teammate OUT On/Off Adjustments
    core_stats = ["PTS", "REB", "AST", "FG3M", "TOV", "BLK", "STL", "FGA", "FG3A"]
    stat_on_off = {s: 1.0 for s in core_stats}
    combined_min_delta = 0.0
    combined_usg_delta = 0.0
    on_off_notes = []
    p_tg = player_df[player_df["team_abbreviation"] == p_team]

    auto_out_teammates = [
        inj["name"] for inj in team_injuries
        if inj["name"] != player_name and any(k in inj["status"].lower() for k in ["out", "suspend", "inactive", "doubtful"])
    ]
    recent_dt_cutoff = p_tg["GAME_DT"].nlargest(25).min() if len(p_tg) >= 25 else p_tg["GAME_DT"].min()
    for tm_full in auto_out_teammates:
        tm_df = reg_df[(reg_df["team_abbreviation"] == p_team) & (reg_df["athlete_display_name"] == tm_full)]
        if not tm_df.empty:
            tm_games = set(tm_df["game_id"].unique())
            usg_weight = float(np.clip(float(tm_df["USG_PCT"].mean()) / 22.0, 0.30, 1.0))
            off_g = p_tg[~p_tg["game_id"].isin(tm_games)]
            on_g = p_tg[p_tg["game_id"].isin(tm_games)]
            if len(off_g) >= 3 and len(on_g) >= 3:
                recent_off_cnt = int((off_g["GAME_DT"] >= recent_dt_cutoff).sum())
                recency_scale = 0.45 + 0.55 * (recent_off_cnt / max(len(off_g), 1))
                w = min(1.0, len(off_g) / 14.0) * usg_weight * recency_scale
                combined_min_delta += (off_g["MIN_NUM"].mean() - on_g["MIN_NUM"].mean()) * w
                combined_usg_delta += (off_g["USG_PCT"].mean() - on_g["USG_PCT"].mean()) * w
                for s in core_stats:
                    on_s = (on_g[s] / on_g["MIN_NUM"]).mean()
                    off_s = (off_g[s] / off_g["MIN_NUM"]).mean()
                    stat_on_off[s] *= float(np.clip(1.0 + ((off_s / max(on_s, 0.01)) - 1.0) * w, 0.94, 1.09))
                on_off_notes.append(f"{tm_full} OUT ({len(off_g)} GP)")

    if combined_min_delta > 2.5:
        for s in core_stats:
            if stat_on_off[s] > 1.0:
                stat_on_off[s] = 1.0 + 0.65 * (stat_on_off[s] - 1.0)

    # Hard cap stacked multi-injury rate multipliers to [-10%, +14%]
    for s in core_stats:
        stat_on_off[s] = float(np.clip(stat_on_off[s], 0.90, 1.14))

    combined_min_delta = float(np.clip(combined_min_delta, -3.0, 6.5))
    ewma_min = float(player_df["MIN_NUM"].ewm(span=12, adjust=False).mean().iloc[-1])
    proj_min = max(8.0, round((ewma_min + combined_min_delta + restriction_min_adj) * 2) / 2)
    l10_usg = float(player_df["USG_PCT"].tail(10).mean())
    proj_usg = float(np.clip(l10_usg + combined_usg_delta, 8.0, 45.0))

    # Regressed Matchup & Positional DvP Multipliers (bounded to +/- 7% total)
    dvp_sub = dvp_df[(dvp_df["OPP_TEAM"] == o_clean) & (dvp_df["ARCHETYPE"] == p_arch)]
    dvp_m = {
        s: (1.0 + 0.55 * (float(dvp_sub[f"{s}_DVP_MULT"].iloc[0]) - 1.0)) if not dvp_sub.empty else 1.0
        for s in core_stats
    }
    rk_mults = {
        "PTS": 1.0 + ((int(o_row["DEF_RANK"]) - 15.5) / 14.5) * 0.020,
        "REB": 1.0 + ((int(o_row["REB_RANK"]) - 15.5) / 14.5) * 0.030,
        "AST": 1.0 + ((int(o_row["AST_RANK"]) - 15.5) / 14.5) * 0.030,
        "FG3M": 1.0 + ((int(o_row["FG3_RANK"]) - 15.5) / 14.5) * 0.035,
        "TOV": 1.0 + ((int(o_row["TOV_RANK"]) - 15.5) / 14.5) * 0.030,
        "BLK": 1.0 + ((int(o_row["BLK_RANK"]) - 15.5) / 14.5) * 0.030,
        "STL": 1.0 + ((int(o_row["STL_RANK"]) - 15.5) / 14.5) * 0.030,
        "FGA": 1.0 + ((int(o_row["FGA_RANK"]) - 15.5) / 14.5) * 0.025,
        "FG3A": 1.0 + ((int(o_row["FG3A_RANK"]) - 15.5) / 14.5) * 0.030,
    }
    base_context = env_mult * loc_mult * b2b_mult
    ctx_power = {"PTS": 0.75, "REB": 0.45, "AST": 0.65, "FG3M": 0.75, "TOV": 0.55, "BLK": 0.35, "STL": 0.50, "FGA": 0.70, "FG3A": 0.70}
    stat_mults = {}
    for s in core_stats:
        matchup_blend = 0.45 * rk_mults[s] + 0.55 * dvp_m[s]
        raw_mult = (base_context ** ctx_power[s]) * matchup_blend
        # Keep non-injury matchup/context swings within +/- 7.5% before teammate ON/OFF boosts
        stat_mults[s] = float(np.clip(raw_mult, 0.925, 1.075)) * stat_on_off[s]

  # Monte Carlo Joint Simulation (Mean-Preserving Minutes, Foul-Trouble Tail & Symmetric Winsorization)
    rng = np.random.default_rng(seed=seed)
    hist_min_sd = float(np.clip(player_df["MIN_NUM"].tail(20).std(), 2.2, 5.2))
    blowout_prob = float(np.clip((abs(expected_margin) - 10.5) * 0.014, 0.01, 0.16))
    ot_prob = 0.0 if restriction_flag else float(np.clip(0.055 - abs(expected_margin) * 0.0025, 0.01, 0.055))

    foul_col = next((c for c in ["PF", "FOULS", "fouls"] if c in player_df.columns), None)
    if foul_col:
        pf_per_36 = float((player_df[foul_col].tail(20).sum() / max(player_df["MIN_NUM"].tail(20).sum(), 1.0)) * 36.0)
    else:
        pf_per_36 = 3.2 if p_arch == "Big" else 2.5
    foul_prob = float(np.clip((pf_per_36 - 2.1) * 0.025, 0.02, 0.08))

    norm_prob = max(0.50, 1.0 - blowout_prob - ot_prob - foul_prob)
    regime = rng.choice([0, 1, 2, 3], size=n_sims, p=[norm_prob, blowout_prob, ot_prob, foul_prob])
    t_mins_raw = np.clip(
        np.where(regime == 0, rng.normal(proj_min, hist_min_sd, n_sims),
        np.where(regime == 1, rng.normal(proj_min - 4.5, 2.2, n_sims),
        np.where(regime == 2, rng.normal(proj_min + 4.5, 1.5, n_sims),
                 rng.normal(proj_min * 0.76, 2.0, n_sims)))),
        6.0, 53.0
    )
    # Re-center simulated minutes to proj_min so blowout & foul-trouble tails add realistic variance without lowering the mean
    t_mins = np.clip(t_mins_raw + (proj_min - float(t_mins_raw.mean())), 6.0, 53.0)

    # Pace-adjusted variance factor (bounded 0.92-1.08; preserves exact mean while sharpening tail probabilities)
    pace_vol_scale = float(np.clip(lg_avg_pace / max(expected_game_pace, 90.0), 0.92, 1.08))

    eb_weight = len(player_df) / (len(player_df) + 10.0)
    rates_df, proj_rates, dispersion_r = pd.DataFrame(), {}, {}
    for stat in core_stats:
        per_min_curr = player_df[stat] / player_df["MIN_NUM"]
        per_min_hist = player_full_hist[stat] / player_full_hist["MIN_NUM"]
        rates_df[stat] = per_min_curr
        if len(per_min_hist) >= 10:
            low_10 = float(np.percentile(per_min_hist, 10))
            high_92 = float(np.percentile(per_min_hist, 92))
            per_min_curr_clean = np.clip(per_min_curr, low_10, max(high_92, float(per_min_hist.mean()) * 1.25))
        else:
            per_min_curr_clean = per_min_curr

        ewma_curr = float(pd.Series(per_min_curr_clean).ewm(span=12, adjust=False).mean().iloc[-1])
        base_prior = float(per_min_hist.mean()) if not per_min_hist.empty else ewma_curr
        blended_rate = (eb_weight * ewma_curr) + ((1.0 - eb_weight) * base_prior)
        proj_rates[stat] = max(0.001, blended_rate * stat_mults[stat])

        r36 = per_min_hist * 36.0 if len(per_min_hist) >= 12 else per_min_curr * 36.0
        m36 = max(0.25, float(r36.mean()))
        v36 = max(m36 * 1.20, float(r36.var()))
        base_r = float(np.clip((m36 ** 2) / (v36 - m36), 1.2, 60.0))
        dispersion_r[stat] = float(np.clip(base_r * pace_vol_scale, 1.2, 60.0))

    clean_rates = rates_df[player_df["MIN_NUM"] >= 15.0] if len(rates_df[player_df["MIN_NUM"] >= 15.0]) >= 10 else rates_df
    corr_mat = clean_rates[core_stats].corr().fillna(0).to_numpy(copy=True)
    np.fill_diagonal(corr_mat, 1.0)
    eigvals, eigvecs = np.linalg.eigh(corr_mat)
    corr_mat = eigvecs @ np.diag(np.maximum(eigvals, 1e-4)) @ eigvecs.T
    u_corr = norm.cdf(rng.multivariate_normal(np.zeros(len(core_stats)), corr_mat, size=n_sims))

    sim_stats = {
        stat: nbinom.ppf(u_corr[:, i], dispersion_r[stat], dispersion_r[stat] / (dispersion_r[stat] + np.maximum(0.02, t_mins * proj_rates[stat])))
        for i, stat in enumerate(core_stats)
    }

    sims_by_code = {
        "PTS": sim_stats["PTS"],
        "REB": sim_stats["REB"],
        "AST": sim_stats["AST"],
        "PRA": sim_stats["PTS"] + sim_stats["REB"] + sim_stats["AST"],
        "RA": sim_stats["REB"] + sim_stats["AST"],
        "3PM": sim_stats["FG3M"],
        "TOV": sim_stats["TOV"],
        "BLK": sim_stats["BLK"],
        "STL": sim_stats["STL"],
        "FGA": sim_stats["FGA"],
        "3PA": sim_stats["FG3A"],
        "FPTS": (
            sim_stats["PTS"] * 1.0 + sim_stats["REB"] * 1.2 + sim_stats["AST"] * 1.5
            + sim_stats["BLK"] * 3.0 + sim_stats["STL"] * 3.0 - sim_stats["TOV"] * 1.0
        ),
    }

    return {
        "player_name": player_name,
        "team": p_team,
        "opp": o_clean,
        "arch": p_arch,
        "loc": loc_str,
        "matchup": game_info["matchup"],
        "date_label": game_info["date_label"],
        "gp": len(player_df),
        "proj_min": proj_min,
        "ewma_min": ewma_min,
        "min_delta": combined_min_delta,
        "proj_usg": proj_usg,
        "usg_delta": combined_usg_delta,
        "expected_pace": expected_game_pace,
        "implied_team_pts": implied_team_pts,
        "is_b2b": is_b2b,
        "expected_margin": expected_margin,
        "o_row": o_row.to_dict(),
        "dvp_m": dvp_m,
        "on_off_notes": on_off_notes,
        "restriction_flag": restriction_flag,
        "player_df": player_df,
        "sims_by_code": sims_by_code,
    }


def build_statistical_evidence(sim_res: dict, stat_code: str, line_val: float, direction: str, win_prob: float, proj_mean: float, proj_med: int, p25: float, p75: float) -> str:
    """Generates a plain-text research explanation detailing the statistical reasoning behind an Over/Under lean."""
    p_name = sim_res["player_name"]
    opp = sim_res["opp"]
    arch = sim_res["arch"]
    p_df = sim_res["player_df"]

    col_lookup = {
        "PTS": "PTS", "REB": "REB", "AST": "AST", "PRA": "PRA", "RA": "RA",
        "3PM": "FG3M", "TOV": "TOV", "BLK": "BLK", "STL": "STL", "FGA": "FGA",
        "3PA": "FG3A", "FPTS": "FPTS",
    }
    label_lookup = {
        "PTS": "Points", "REB": "Rebounds", "AST": "Assists", "PRA": "Points + Rebounds + Assists",
        "RA": "Rebounds + Assists", "3PM": "3-Pointers Made", "TOV": "Turnovers",
        "BLK": "Blocks", "STL": "Steals", "FGA": "FG Attempts", "3PA": "3PT Attempts", "FPTS": "Fantasy Score",
    }
    stat_col = col_lookup[stat_code]
    stat_label = label_lookup[stat_code]

    l10 = p_df[stat_col].tail(10)
    l10_avg = float(l10.mean())
    szn_avg = float(p_df[stat_col].mean())
    l10_hits = int((l10 > line_val).sum()) if direction == "OVER" else int((l10 < line_val).sum())
    l10_len = len(l10)

    diff = proj_mean - line_val
    o_row = sim_res["o_row"]
    dvp_m = sim_res["dvp_m"]

    # Rank & DvP context specific to the stat category
    rank_map = {
        "PTS": ("DEF_RANK", "scoring defense", "PTS"),
        "PRA": ("DEF_RANK", "overall defense", "PTS"),
        "REB": ("REB_RANK", "rebounding defense", "REB"),
        "RA": ("REB_RANK", "rebounding defense", "REB"),
        "AST": ("AST_RANK", "assist defense", "AST"),
        "3PM": ("FG3_RANK", "3-point defense", "FG3M"),
        "TOV": ("TOV_RANK", "forced-turnover rate", "TOV"),
        "BLK": ("BLK_RANK", "shot-blocking defense", "BLK"),
        "STL": ("STL_RANK", "steal/ball-security defense", "STL"),
        "FGA": ("FGA_RANK", "shot-volume defense", "FGA"),
        "3PA": ("FG3A_RANK", "3PT attempt defense", "FG3A"),
        "FPTS": ("DEF_RANK", "overall defense", "PTS"),
    }
    rk_col, rk_desc, dvp_key = rank_map[stat_code]
    opp_rk = int(o_row[rk_col])
    dvp_mult = dvp_m.get(dvp_key, 1.0)

    # Sentence 1: Core simulation edge & distribution
    s1 = (
        f"Across 10,000 Monte Carlo trials, {p_name} clears {direction} {line_val} {stat_label} in {win_prob:.1f}% of outcomes, "
        f"projecting to a mean of {proj_mean:.2f} (median {proj_med}, {diff:+.2f} vs. the posted line) with a 25th–75th percentile core range of {int(p25)}–{int(p75)}."
    )

    # Sentence 2: Recent form & historical hit-rate evidence
    s2 = (
        f"Over his last {l10_len} games, {p_name} is averaging {l10_avg:.1f} {stat_code} (season average: {szn_avg:.1f}) and has gone {direction.lower()} {line_val} "
        f"in {l10_hits} of {l10_len} contests ({(l10_hits / max(l10_len, 1)) * 100:.0f}%), backed by an EWMA baseline of {sim_res['ewma_min']:.1f} minutes."
    )

    # Sentence 3: Matchup, pace, DvP & rotation drivers
    drivers = []
    if abs(sim_res["min_delta"]) >= 0.8 or sim_res["on_off_notes"]:
        note_str = ", ".join(sim_res["on_off_notes"]) if sim_res["on_off_notes"] else "rotation shift"
        drivers.append(f"projected minutes shift to {sim_res['proj_min']:.1f} min ({sim_res['min_delta']:+.1f}) and {sim_res['proj_usg']:.1f}% usage due to {note_str}")
    else:
        drivers.append(f"steady role projection of {sim_res['proj_min']:.1f} minutes and {sim_res['proj_usg']:.1f}% usage")

    dvp_pct = (dvp_mult - 1.0) * 100.0
    drivers.append(
        f"matchup vs. {opp} (#{opp_rk} in {rk_desc}, {dvp_pct:+.1f}% positional DvP adjustment for {arch}s) in a {sim_res['expected_pace']:.1f}-pace environment ({sim_res['implied_team_pts']:.1f} implied team points)"
    )

    if sim_res["is_b2b"]:
        drivers.append("a 2.5% back-to-back fatigue penalty")
    if abs(sim_res["expected_margin"]) >= 9.5:
        drivers.append(f"elevated blowout minutes variance (spread: {sim_res['expected_margin']:+.1f})")
    if sim_res["restriction_flag"]:
        drivers.append("an active minutes-restriction cap")

    s3 = "Key drivers include " + "; ".join(drivers) + "."
    return f"{s1} {s2} {s3}"
    #==========================================
# 2. SIDEBAR CONTROLS
# ==========================================
st.sidebar.markdown("### 🏆 League Engine")
selected_sport = st.sidebar.selectbox(
    "Select Sport",
    ["🏀 NBA", "🏈 NFL"],
    key="active_sport_selector",
)
st.sidebar.markdown("---")
if selected_sport == "🏈 NFL":
    from nfl.nfl_engine import run_nfl_suite
    run_nfl_suite()
    st.stop()

if st.sidebar.button("🔄 Refresh Live Injuries & Schedule", key="nba_refresh_live_btn", use_container_width=True):
    get_live_injuries_and_news.clear()
    get_upcoming_slate.clear()
    st.rerun()

reg_df, hist_df, ts_df, dvp_df = load_nba_data()
slate = get_upcoming_slate()
injuries_map, live_news, inj_updated_at = get_live_injuries_and_news()
st.sidebar.caption(f"🟢 Live Injury Feed Synced: {inj_updated_at}")

st.sidebar.header("⚙️ Simulation Controls")
player_list = sorted(reg_df["athlete_display_name"].unique())
fallback_player = "Amen Thompson" if "Amen Thompson" in player_list else player_list[0]

if "sidebar_player_select" not in st.session_state:
    st.session_state["sidebar_player_select"] = None

def sync_from_sidebar():
    st.session_state["fantasy_player_search_box"] = st.session_state["sidebar_player_select"]

def sync_from_fantasy():
    val = st.session_state.get("fantasy_player_search_box")
    if val in player_list:
        st.session_state["sidebar_player_select"] = val

selected_sidebar_val = st.sidebar.selectbox(
    "Select Player",
    player_list,
    placeholder="Select Player...",
    key="sidebar_player_select",
    on_change=sync_from_sidebar,
)

player_name = selected_sidebar_val if selected_sidebar_val else fallback_player

stat_options = [
    "Points", "Rebounds", "Assists", "PRA", "Reb + Ast",
    "3-Pointers Made", "Turnovers", "Blocks", "Steals",
    "FG Attempted", "3PT Attempted", "Fantasy Score",
]
stat_category = st.sidebar.selectbox("Stat Category", stat_options, index=3)

# Auto-populate Benchmark Line from selected player's season average
_stat_col_map = {
    "Points": "PTS",
    "Rebounds": "REB",
    "Assists": "AST",
    "3-Pointers Made": "FG3M",
    "Turnovers": "TOV",
    "Blocks": "BLK",
    "Steals": "STL",
    "FG Made": "FGM",
    "FG Attempted": "FGA",
    "3PT Attempted": "FG3A",
}

_p_rows = reg_df[reg_df["athlete_display_name"] == player_name]
if not _p_rows.empty:
    if stat_category in _stat_col_map and _stat_col_map[stat_category] in _p_rows.columns:
        _raw_avg = float(_p_rows[_stat_col_map[stat_category]].mean())
    elif stat_category == "PRA":
        _raw_avg = float((_p_rows["PTS"] + _p_rows["REB"] + _p_rows["AST"]).mean())
    elif stat_category == "Reb + Ast":
        _raw_avg = float((_p_rows["REB"] + _p_rows["AST"]).mean())
    elif stat_category == "Pts + Reb":
        _raw_avg = float((_p_rows["PTS"] + _p_rows["REB"]).mean())
    elif stat_category == "Pts + Ast":
        _raw_avg = float((_p_rows["PTS"] + _p_rows["AST"]).mean())
    elif stat_category == "Fantasy Score":
        _raw_avg = float((
            _p_rows["PTS"]
            + 1.2 * _p_rows["REB"]
            + 1.5 * _p_rows["AST"]
            + 3.0 * _p_rows["STL"]
            + 3.0 * _p_rows["BLK"]
            - 1.0 * _p_rows["TOV"]
        ).mean())
    else:
        _raw_avg = 10.0
    _auto_line = max(0.5, min(150.0, round(_raw_avg * 2) / 2))
else:
    _auto_line = 10.0

benchmark_value = st.sidebar.number_input(
    "Benchmark Line (Auto-Synced to Avg)",
    min_value=0.5,
    max_value=150.0,
    value=float(_auto_line),
    step=0.5,
    key=f"bench_{player_name}_{stat_category}"
)
chart_window = st.sidebar.selectbox("Game Log Window (L5-Season)", ["L5", "L10", "L20", "2026-27 Season", "H2H vs Opp"], index=1)
p_team = reg_df[reg_df["athlete_display_name"] == player_name]["team_abbreviation"].iloc[-1]
teammates = sorted(reg_df[(reg_df["team_abbreviation"] == p_team) & (reg_df["athlete_display_name"] != player_name)]["athlete_display_name"].unique())

team_injuries = injuries_map.get(p_team, [])
auto_out_teammates = sorted([
    inj["name"] for inj in team_injuries
    if inj["name"] in teammates and any(k in inj["status"].lower() for k in ["out", "suspend", "inactive", "doubtful"])
])

out_sig = "_".join(auto_out_teammates)
injured_teammates = st.sidebar.multiselect(
    "Injured Teammates (OUT - Auto-Synced)",
    options=teammates,
    default=auto_out_teammates,
    key=f"inj_{p_team}_{player_name}_{out_sig}"
)

with st.sidebar.expander("⚙️ Manual Matchup Overrides", expanded=False):
    override_opponent = st.selectbox(
        "Opponent",
        ["AUTO"] + sorted(ts_df["team_abbreviation"].dropna().unique().tolist())
    )
    override_location = st.selectbox("Location", ["AUTO", "HOME", "AWAY", "NEUTRAL"])
    foul_trouble_risk = st.selectbox("Foul Trouble Risk", ["Low", "Medium", "High"])
    override_minutes = st.number_input("Minutes Override (0 = Auto)", min_value=0.0, max_value=48.0, value=0.0, step=0.5)
    override_spread = st.number_input("Projected Margin Override (999 = Auto)", min_value=-50.0, max_value=999.0, value=999.0, step=0.5)
    override_total = st.number_input("Projected Game Total Override (0 = Auto)", min_value=0.0, max_value=300.0, value=0.0, step=0.5)
# ==========================================
# 3. RUN CALIBRATED MONTE CARLO SIMULATION
# ==========================================
player_df = reg_df[reg_df["athlete_display_name"] == player_name].sort_values("GAME_DT").copy()
player_full_hist = hist_df[hist_df["athlete_display_name"] == player_name].sort_values("GAME_DT").copy()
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

team_games_dates = reg_df[reg_df["team_abbreviation"] == p_team]["GAME_DT"].drop_duplicates().sort_values()
target_dt = game_info["game_date"]
is_b2b = ((target_dt - team_games_dates.iloc[-1].normalize()).days == 1) if not team_games_dates.empty else False
b2b_mult = 0.975 if is_b2b else 1.0

# Dampened Home/Away Splits (requires >=15 games, 50% regression toward 1.0)
if override_location == "NEUTRAL":
    loc_str, loc_mult = "NEUTRAL", 1.0
else:
    is_home = game_info["home"] if override_location == "AUTO" else (override_location == "HOME")
    loc_str = "HOME" if is_home else "AWAY"
    loc_mult = 1.0
    if "home_away" in player_full_hist.columns:
        sub_loc = player_full_hist[player_full_hist["home_away"].astype(str).str.lower() == loc_str.lower()]
        if len(sub_loc) >= 15:
            all_pra_m = (player_full_hist["PRA"] / player_full_hist["MIN_NUM"]).mean()
            loc_pra_m = (sub_loc["PRA"] / sub_loc["MIN_NUM"]).mean()
            raw_loc_mult = float(np.clip(loc_pra_m / max(all_pra_m, 0.05), 0.94, 1.06))
            loc_mult = 1.0 + 0.50 * (raw_loc_mult - 1.0)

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
        tm_usg = float(tm_df["USG_PCT"].mean())
        usg_weight = float(np.clip(tm_usg / 22.0, 0.30, 1.0))

        off_g = p_tg[~p_tg["game_id"].isin(tm_games)]
        on_g = p_tg[p_tg["game_id"].isin(tm_games)]
        if len(off_g) >= 3 and len(on_g) >= 3:
            w = min(1.0, len(off_g) / 14.0) * usg_weight
            m_delta = (off_g["MIN_NUM"].mean() - on_g["MIN_NUM"].mean()) * w
            u_delta = (off_g["USG_PCT"].mean() - on_g["USG_PCT"].mean()) * w
            pts_pm_delta = ((off_g["PTS"] / off_g["MIN_NUM"]).mean() - (on_g["PTS"] / on_g["MIN_NUM"]).mean()) * 36.0 * w
            combined_min_delta += m_delta
            combined_usg_delta += u_delta
            for s in core_stats:
                on_s = (on_g[s] / on_g["MIN_NUM"]).mean()
                off_s = (off_g[s] / off_g["MIN_NUM"]).mean()
                stat_on_off[s] *= float(np.clip(1.0 + ((off_s / max(on_s, 0.01)) - 1.0) * w, 0.93, 1.09))
            on_off_notes.append(f"{tm_full} OUT ({len(off_g)} GP)")
            impact_breakdown_rows.append({
                "Absent Teammate": tm_full,
                "Sample (GP)": f"{len(off_g)} off / {len(on_g)} on",
                "Min Impact": f"{m_delta:+.1f} min",
                "USG% Impact": f"{u_delta:+.1f}%",
                "PTS/36 Impact": f"{pts_pm_delta:+.1f}"
            })
        else:
            impact_breakdown_rows.append({
                "Absent Teammate": tm_full,
                "Sample (GP)": f"{len(off_g)} off (Low sample)",
                "Min Impact": "0.0 min",
                "USG% Impact": "0.0%",
                "PTS/36 Impact": "0.0"
            })

# Dampen per-minute rate boost if minutes already jumped > 2.5 mins
if combined_min_delta > 2.5:
    for s in core_stats:
        if stat_on_off[s] > 1.0:
            stat_on_off[s] = 1.0 + 0.65 * (stat_on_off[s] - 1.0)

# ==========================================
# INJURY & MINUTES RESTRICTION DETECTION (OFFICIAL + BREAKING NEWS + POST-RETURN RAMP-UP)
# ==========================================
player_own_inj = next((inj for inj in team_injuries if inj["name"] == player_name), None)
restriction_flag = False
restriction_reason = ""
restriction_min_adj = 0.0
ramp_up_cap = None

restrict_keywords = ["restriction", "limit", "minute", "ramp", "conditioning", "workload"]

if player_own_inj:
    c_low = player_own_inj["comment"].lower()
    st_low = player_own_inj["status"].lower()
    if "out" in st_low or "suspend" in st_low:
        restriction_reason = f"LISTED OUT: {player_own_inj['comment']}"
    elif any(k in c_low for k in restrict_keywords):
        restriction_flag = True
        restriction_reason = f"Injury report note: {player_own_inj['comment']}"
        restriction_min_adj = -5.5
    elif any(k in st_low for k in ["questionable", "day-to-day", "probable", "doubtful"]):
        restriction_reason = f"Listed {player_own_inj['status']}: {player_own_inj['comment']}"

if not restriction_flag and not restriction_reason:
    for art in live_news:
        text_blob = f"{art['headline']} {art['description']}".lower()
        if player_name.lower() in text_blob and any(k in text_blob for k in restrict_keywords):
            restriction_flag = True
            restriction_reason = f"Live news report: {art['headline']}"
            restriction_min_adj = -5.5
            break

if len(player_df) >= 3:
    recent_dates = player_df["GAME_DT"].tail(4).values
    max_gap = max(
        (pd.Timestamp(recent_dates[i]) - pd.Timestamp(recent_dates[i - 1])).days
        for i in range(1, len(recent_dates))
    )
    last_2_max_min = float(player_df["MIN_NUM"].tail(2).max())
    prior_avg_min = float(player_df["MIN_NUM"].iloc[:-2].mean()) if len(player_df) > 2 else last_2_max_min

    if max_gap >= 10 and last_2_max_min < (prior_avg_min - 4.5):
        ramp_up_cap = round((last_2_max_min + 2.5) * 2) / 2
        if not restriction_flag:
            restriction_flag = True
            restriction_reason = f"Post-absence ramp-up ({max_gap}-day gap; recent max {last_2_max_min:.0f} min)"
        else:
            restriction_reason += f" | Ramp-up cap: {ramp_up_cap:.1f} min"

combined_min_delta = float(np.clip(combined_min_delta, -3.5, 6.5))
ewma_min = float(player_df["MIN_NUM"].ewm(span=12, adjust=False).mean().iloc[-1])
auto_min = max(8.0, round((ewma_min + combined_min_delta + restriction_min_adj) * 2) / 2)

if ramp_up_cap is not None:
    auto_min = min(auto_min, ramp_up_cap)
elif restriction_flag and len(player_df) >= 2:
    recent_cap = round((float(player_df["MIN_NUM"].tail(2).max()) + 3.5) * 2) / 2
    auto_min = min(auto_min, max(14.0, recent_cap))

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
ctx_power = {"PTS": 0.75, "REB": 0.45, "AST": 0.65, "FG3M": 0.75, "TOV": 0.55, "BLK": 0.35, "STL": 0.50, "FGA": 0.70, "FG3A": 0.70}
stat_mults = {}
for s in core_stats:
    dvp_reg = 1.0 + 0.60 * (dvp_m[s] - 1.0)
    raw_mult = (base_context ** ctx_power[s]) * stat_on_off[s] * (0.5 * rk_mults[s] + 0.5 * dvp_reg)
    stat_mults[s] = float(np.clip(raw_mult, 0.90, 1.12))

N_SIMS = 30000
rng = np.random.default_rng(seed=42)
foul_adj = {"Low": 0.0, "Medium": -0.6, "High": -1.5}[foul_trouble_risk]
tight_game_boost = 1.2 if (abs(expected_margin) <= 4.5 and not restriction_flag) else 0.0
base_min = max(5.0, projected_minutes + foul_adj + tight_game_boost)
hist_min_sd = float(np.clip(player_df["MIN_NUM"].tail(20).std(), 2.2, 5.5)) if len(player_df) >= 5 else 2.5
if restriction_flag:
    hist_min_sd = min(hist_min_sd, 2.2)

blowout_prob = float(np.clip((abs(expected_margin) - 10.5) * 0.016, 0.01, 0.20))
ot_prob = 0.0 if restriction_flag else float(np.clip(0.065 - abs(expected_margin) * 0.003, 0.01, 0.065))
regime = rng.choice([0, 1, 2], size=N_SIMS, p=[1.0 - blowout_prob - ot_prob, blowout_prob, ot_prob])
t_mins = np.clip(
    np.where(regime == 0, rng.normal(base_min, hist_min_sd, N_SIMS),
    np.where(regime == 1, rng.normal(base_min - 4.5, 2.5, N_SIMS), rng.normal(base_min + 4.8, 1.5, N_SIMS))),
    4.0, 53.0
)

# Empirical Bayes Shrinkage (k=12) + Symmetric Winsorized Guard (10th to 92nd pct)
n_curr_gp = len(player_df)
eb_weight = n_curr_gp / (n_curr_gp + 12.0)

rates_df, proj_rates, dispersion_r = pd.DataFrame(), {}, {}
for stat in core_stats:
    per_min_curr = player_df[stat] / player_df["MIN_NUM"]
    per_min_hist = player_full_hist[stat] / player_full_hist["MIN_NUM"]
    rates_df[stat] = per_min_curr

    if len(per_min_hist) >= 10:
        floor_10 = float(np.percentile(per_min_hist, 10))
        cap_92 = float(np.percentile(per_min_hist, 92))
        per_min_curr_clean = np.clip(per_min_curr, floor_10, max(cap_92, float(per_min_hist.mean()) * 1.30))
    else:
        per_min_curr_clean = per_min_curr

    ewma_curr = float(pd.Series(per_min_curr_clean).ewm(span=10, adjust=False).mean().iloc[-1])
    base_prior = float(per_min_hist.mean()) if not per_min_hist.empty else ewma_curr
    blended_rate = (eb_weight * ewma_curr) + ((1.0 - eb_weight) * base_prior)

    proj_rates[stat] = max(0.001, blended_rate * stat_mults[stat])
    r36 = per_min_hist * 36.0 if len(per_min_hist) >= 12 else per_min_curr * 36.0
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
    "Fantasy Score": (
        sim_stats["PTS"] * 1.0
        + sim_stats["REB"] * 1.2
        + sim_stats["AST"] * 1.5
        + sim_stats["BLK"] * 3.0
        + sim_stats["STL"] * 3.0
        - sim_stats["TOV"] * 1.0
    ),
}
p_sims = all_sims[stat_category]
proj_mean = float(np.mean(p_sims))
proj_med = int(np.median(p_sims))
p25_stat, p75_stat = np.percentile(p_sims, [25, 75])

non_push_denom = max(float(np.mean(p_sims != benchmark_value)), 1e-4)
above_prob = float((np.mean(p_sims > benchmark_value) / non_push_denom) * 100.0)
below_prob = float((np.mean(p_sims < benchmark_value) / non_push_denom) * 100.0)
push_prob = float(np.mean(p_sims == benchmark_value) * 100.0)

win_prob = max(above_prob, below_prob)
prob_edge_vs_50 = win_prob - 54.2
# Futuristic HUD Header
st.title("🏀 NBA MONTE CARLO ENGINE")
matchup_display = game_info["matchup"] if override_opponent == "AUTO" else f"{p_team} vs {o_clean} (Override)"
date_display = game_info["date_label"] if override_opponent == "AUTO" else f"Manual Matchup ({game_info['date_label']})"

if st.session_state.active_page == "stats":
    st.subheader(f"{player_name} ({p_team} | {p_arch}, {loc_str}) vs {o_clean}")
    st.info(f"📅 **Next Scheduled Game:** {matchup_display}  |  🕒 **{date_display}**  |  Proj Margin: **{expected_margin:+.1f}**  |  Proj Total: **{expected_total:.1f}**")
# ==========================================
# PAGE 1: FULL STATS, MONTE CARLO & BAR CHART
# ==========================================
if st.session_state.active_page == "stats":
    if restriction_flag:
        st.warning(f"⚠️ **Minutes Restriction Alert:** {restriction_reason} → Capped/Adjusted to **{projected_minutes:.1f} min**")
    elif restriction_reason:
        st.warning(f"🩹 **Player Injury Status:** {restriction_reason}")

    # Top 5 KPI Metrics
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric(f"Projected {stat_category}", f"{proj_mean:.2f}", f"Median: {proj_med} ({proj_mean - benchmark_value:+.2f} vs Line)")
    c2.metric(f"Sim Above {benchmark_value}", f"{above_prob:.1f}%", f"{above_prob - 50.0:+.1f}% vs 50/50")
    c3.metric(f"Sim Below {benchmark_value}", f"{below_prob:.1f}%", f"Push: {push_prob:.1f}%" if push_prob > 0 else f"{below_prob - 50.0:+.1f}% vs 50/50")
    c4.metric("Projected Minutes", f"{projected_minutes:.1f}", f"{projected_minutes - ewma_min:+.1f} vs EWMA")
    c5.metric("Projected USG%", f"{projected_usg:.1f}%", f"Szn: {szn_usg:.1f}% ({combined_usg_delta:+.1f}%)")

    # Calibrated Monte Carlo Simulation Outcome Summary
    lean_side = "ABOVE" if above_prob > below_prob else ("BELOW" if below_prob > above_prob else "NEUTRAL")
    if prob_edge_vs_50 >= 10.0 and n_curr_gp >= 15 and not restriction_flag:
        confidence_tag = f"High-Confidence Lean (+{prob_edge_vs_50:.1f}% prob edge)"
    elif prob_edge_vs_50 >= 5.0:
        confidence_tag = f"Moderate Statistical Lean (+{prob_edge_vs_50:.1f}% prob edge)"
    else:
        confidence_tag = f"Low-Variance / Coin Flip (+{prob_edge_vs_50:.1f}% prob edge)"

    driver_parts = [
        f"{projected_minutes:.1f} proj mins",
        f"{projected_usg:.1f}% proj USG",
        f"EB Shrinkage: {eb_weight*100:.0f}% 2027 / {(1-eb_weight)*100:.0f}% Career",
        f"vs #{int(o_row['DEF_RANK'])} Def / {dvp_m['PTS']:.2f}x {p_arch} DvP",
    ]
    if on_off_notes:
        driver_parts.append(", ".join(on_off_notes))
    if is_b2b:
        driver_parts.append("B2B fatigue (-2.5%)")

    st.success(
        f"🎲 **Calibrated Monte Carlo Summary ({stat_category} vs {benchmark_value}):** "
        f"**{lean_side} {benchmark_value}** ({confidence_tag} — **{above_prob:.1f}% Above** / **{below_prob:.1f}% Below**). "
        f"Across 30,000 simulations, {player_name} averages **{proj_mean:.2f} {stat_category}** (Median: **{proj_med}**, "
        f"50% core range: **{int(p25_stat)}–{int(p75_stat)}**) driven by {' • '.join(driver_parts)}."
    )

    st.caption(
        f"Shot Split: {fg2_share:.0f}% 2PA / {fg3_share:.0f}% 3PA (TS%: {szn_ts:.1f}%) | "
        f"Pace: {expected_game_pace:.1f} | Implied Team Pts: {implied_team_pts:.1f} | B2B: {is_b2b} | "
        f"Positional DvP ({p_arch}): PTS {dvp_m['PTS']:.2f}x, REB {dvp_m['REB']:.2f}x, AST {dvp_m['AST']:.2f}x"
    )

    # ==========================================
    # TOP SECTION: FULL STAT PROJECTIONS & MONTE CARLO DISTRIBUTION
    # ==========================================
    col_left, col_right = st.columns([1.2, 1])

    table_specs = [
        ("Points", "PTS"), ("Rebounds", "REB"), ("Assists", "AST"),
        ("PRA", "PRA"), ("Reb + Ast", "RA"), ("3-Pointers Made", "FG3M"),
        ("Turnovers", "TOV"), ("Blocks", "BLK"), ("Steals", "STL"),
        ("FG Attempted", "FGA"), ("3PT Attempted", "FG3A"), ("Fantasy Score", "FPTS"),
    ]

    with col_left:
        st.markdown("### 📊 Stat Projections")
        rows = []
        for p_lbl, stat_key in table_specs:
            sims = all_sims[p_lbl]
            p25, p50, p75 = np.percentile(sims, [25, 50, 75])
            s_map = player_df[stat_key] / player_df["MIN_NUM"]
            sim_mean_val = float(np.mean(sims))
            rows.append({
                "Stat": p_lbl,
                "Szn/Min": round(float(s_map.mean()), 3),
                "Calib/Min": round(sim_mean_val / max(projected_minutes, 1.0), 3),
                "Proj Mean": round(sim_mean_val, 2),
                "Median": int(p50),
                "25%-75%": f"{int(p25)} - {int(p75)}"
            })
        render_hud_table(pd.DataFrame(rows))

    with col_right:
        st.markdown(f"### 📈 {stat_category} Sim Distribution")
        sim_vals, sim_counts = np.unique(p_sims.astype(int), return_counts=True)
        sim_probs = (sim_counts / N_SIMS) * 100.0
        over_cum = [float(np.mean(p_sims > v) * 100.0) for v in sim_vals]
        sim_colors = ["#10b981" if v > benchmark_value else "#38bdf8" for v in sim_vals]

        fig_sim = go.Figure()
        fig_sim.add_trace(go.Bar(
            x=sim_vals,
            y=sim_probs,
            marker_color=sim_colors,
            marker_line=dict(color="#060913", width=1),
            customdata=over_cum,
            hovertemplate=(
                f"<b>{stat_category}: %{{x}}</b><br>"
                "Exact Prob: %{y:.1f}% | Above %{x}: %{customdata:.1f}%<extra></extra>"
            ),
            name=""
        ))
        fig_sim.add_vline(
            x=benchmark_value,
            line_dash="dash",
            line_color="#fb7185",
            line_width=2,
            annotation_text=f"Line: {benchmark_value}",
            annotation_position="top right",
            annotation_font_color="#fb7185"
        )
        fig_sim.add_vline(
            x=proj_mean,
            line_dash="solid",
            line_color="#34d399",
            line_width=2,
            annotation_text=f"Mean: {proj_mean:.1f}",
            annotation_position="top left",
            annotation_font_color="#34d399"
        )
        fig_sim.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            height=410,
            margin=dict(l=16, r=16, t=32, b=28),
            xaxis_title=stat_category,
            yaxis_title="Probability (%)",
            hovermode="closest",
            dragmode=False,
            hoverlabel=dict(bgcolor="#0f172a", bordercolor="#38bdf8", font=dict(color="#f8fafc", size=11)),
            showlegend=False,
            xaxis=dict(gridcolor="rgba(56, 189, 248, 0.08)", tickfont=dict(color="#94a3b8", size=10)),
            yaxis=dict(gridcolor="rgba(56, 189, 248, 0.08)", tickfont=dict(color="#94a3b8", size=10))
        )
        st.plotly_chart(fig_sim, use_container_width=True, config={"displayModeBar": False})

    # ==========================================
    # HISTORICAL GAME LOG (5 TOP METRICS + BAR CHART IN MATCHING HUD PANEL)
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

    st.markdown(f"### 🎯 Historical Benchmark Log — {chart_window} ({stat_category} vs {benchmark_value})")

    if not chart_df.empty:
        vals = chart_df[target_col].values
        mins_vals = chart_df["MIN_NUM"].values
        usg_vals = chart_df["USG_PCT"].values
        above_cnt = int((vals > benchmark_value).sum())
        below_cnt = int((vals < benchmark_value).sum())
        push_cnt = int((vals == benchmark_value).sum())
        total_gp = len(vals)
        hit_pct = (above_cnt / total_gp) * 100.0
        win_avg = float(np.mean(vals))

        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric(f"{chart_window} Above Rate", f"{hit_pct:.1f}%", f"{above_cnt} of {total_gp} Games")
        m2.metric(f"{chart_window} Average", f"{win_avg:.1f}", f"{win_avg - benchmark_value:+.1f} vs Line")
        m3.metric("Above / Below", f"{above_cnt}A - {below_cnt}B", f"Exact: {push_cnt}")
        m4.metric("Avg Minutes", f"{chart_df['MIN_NUM'].mean():.1f} min")
        m5.metric("Avg USG%", f"{chart_df['USG_PCT'].mean():.1f}%", f"{chart_df['USG_PCT'].mean() - szn_usg:+.1f}% vs Szn")

        colors = ["#10b981" if v > benchmark_value else ("#94a3b8" if v == benchmark_value else "#fb7185") for v in vals]
        x_labels = [
            f"{dt.strftime('%m/%d')}<br>vs {opp if pd.notna(opp) else ''}"
            for dt, opp in zip(chart_df["GAME_DT"], chart_df["DERIVED_OPP"])
        ]
        short_dates = [dt.strftime("%m/%d") for dt in chart_df["GAME_DT"]]
        opps_clean = [opp if pd.notna(opp) else "OPP" for opp in chart_df["DERIVED_OPP"]]

        top_val = max(max(vals), benchmark_value, 1.0)
        y_ceiling = top_val * 1.20

        fig_bar = go.Figure()

        fig_bar.add_trace(
            go.Bar(
                x=x_labels,
                y=vals,
                marker_color=colors,
                marker_line_width=0,
                text=[f"{int(v)}" for v in vals],
                textposition="outside",
                cliponaxis=False,
                textfont=dict(color="#f8fafc", size=11 if total_gp <= 15 else 8.5, family="Arial Black"),
                customdata=np.column_stack([short_dates, opps_clean, mins_vals, usg_vals]),
                hovertemplate=(
                    "<b>%{customdata[0]} vs %{customdata[1]} · %{y}</b><br>"
                    "Mins: %{customdata[2]:.0f} | USG: %{customdata[3]:.1f}%<extra></extra>"
                ),
                name=""
            )
        )

        fig_bar.add_hline(
            y=benchmark_value,
            line_dash="dash",
            line_color="#38bdf8",
            line_width=1.8,
            annotation_text=f"<b>Line: {benchmark_value}</b>",
            annotation_position="top right",
            annotation_font=dict(color="#f8fafc", size=10),
            annotation_bgcolor="rgba(15, 23, 42, 0.92)",
            annotation_bordercolor="#38bdf8",
            annotation_borderpad=3
        )

        fig_bar.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            height=450,
            bargap=0.22,
            margin=dict(l=20, r=20, t=26, b=46),
            hovermode="closest",
            dragmode=False,
            hoverlabel=dict(
                bgcolor="#0f172a",
                bordercolor="#38bdf8",
                font=dict(color="#f8fafc", size=11)
            ),
            showlegend=False,
            xaxis=dict(
                showgrid=False,
                showspikes=False,
                tickangle=0 if total_gp <= 12 else -45,
                tickfont=dict(color="#cbd5e1", size=9.5 if total_gp <= 12 else 8)
            ),
            yaxis=dict(
                range=[0, y_ceiling],
                gridcolor="rgba(56, 189, 248, 0.08)",
                zerolinecolor="rgba(56, 189, 248, 0.2)",
                showspikes=False,
                tickfont=dict(color="#94a3b8", size=10)
            )
        )

        _, chart_col, _ = st.columns([0.18, 0.64, 0.18])
        with chart_col:
            st.plotly_chart(fig_bar, use_container_width=True, config={"displayModeBar": False})
    else:
        st.info(f"No games found for {player_name} in window '{chart_window}'.")

    def calc_hit_stats(df_sub, label):
        if df_sub.empty:
            return {"Split": label, "Games": 0, "Above": 0, "Below": 0, "Exact": 0, "Above %": "0.0%"}
        vals_s = df_sub[target_col]
        a_cnt = int((vals_s > benchmark_value).sum())
        b_cnt = int((vals_s < benchmark_value).sum())
        p_cnt = int((vals_s == benchmark_value).sum())
        return {"Split": label, "Games": len(vals_s), "Above": a_cnt, "Below": b_cnt, "Exact": p_cnt, "Above %": f"{(a_cnt / len(vals_s)) * 100.0:.1f}%"}

    hit_df = pd.DataFrame([
        calc_hit_stats(p_szn_27.tail(5), "Last 5 Games (L5)"),
        calc_hit_stats(p_szn_27.tail(10), "Last 10 Games (L10)"),
        calc_hit_stats(p_szn_27.tail(20), "Last 20 Games (L20)"),
        calc_hit_stats(p_szn_27, "2026-27 Season"),
        calc_hit_stats(p_h2h, f"vs {o_clean} (2025-27)")
    ])
    render_hud_table(hit_df)


    render_nav_bar(team_injuries)


# ==========================================
# PAGE 3: WALK-FORWARD BACKTESTING & CALIBRATION
# ==========================================
elif st.session_state.active_page == "backtest":
    st.button("⬅️  📊 Back to Statistics & Projections", on_click=go_to_stats, key="top_bt_back")
    st.markdown(f"## 🎯 Walk-Forward Backtesting & Calibration — {player_name}")

    bt_stat_map = {
        "Points": "PTS", "Rebounds": "REB", "Assists": "AST", "PRA": "PRA",
        "Reb + Ast": "RA", "3-Pointers Made": "FG3M", "Turnovers": "TOV",
        "Blocks": "BLK", "Steals": "STL", "FG Attempted": "FGA", "3PT Attempted": "FG3A", "Fantasy Score": "FPTS",
    }
    target_col = bt_stat_map[stat_category]

    c1, c2, c3 = st.columns(3)
    with c1:
        bt_window = st.slider("Walk-Forward Window (Completed 2026-27 Games)", 5, 30, 15, 1)
    with c2:
        bt_line_mode = st.selectbox(
            "Benchmark Line Mode",
            ["Current Sidebar Line", "Pre-Game Rolling L10 Mean (Rounded .5)"],
        )
    with c3:
        bt_sims = st.selectbox("Simulations per Game", [5000, 10000, 20000], index=1)

    norm_map_bt = {"SAS": "SA", "SA": "SA", "GSW": "GS", "GS": "GS", "NYK": "NY", "NY": "NY", "NOP": "NO", "NO": "NO", "UTA": "UTAH", "UTAH": "UTAH", "WAS": "WSH", "WSH": "WSH"}
    game_teams_bt = hist_df[["game_id", "team_abbreviation"]].drop_duplicates()
    opp_lookup_bt = game_teams_bt.merge(game_teams_bt, on="game_id")
    opp_lookup_bt = opp_lookup_bt[opp_lookup_bt["team_abbreviation_x"] != opp_lookup_bt["team_abbreviation_y"]].rename(
        columns={"team_abbreviation_x": "team_abbreviation", "team_abbreviation_y": "DERIVED_OPP"}
    )

    p_hist_27 = reg_df[reg_df["athlete_display_name"] == player_name].sort_values("GAME_DT").merge(
        opp_lookup_bt, on=["game_id", "team_abbreviation"], how="left"
    )
    p_hist_all = hist_df[hist_df["athlete_display_name"] == player_name].sort_values("GAME_DT").copy()

    if len(p_hist_27) < 6:
        st.warning(f"{player_name} needs at least 6 completed 2026-27 games for walk-forward backtesting.")
    else:
        eval_n = min(bt_window, len(p_hist_27) - 5)
        start_i = len(p_hist_27) - eval_n
        p_row_bt = ts_df[ts_df["team_abbreviation"] == p_team].iloc[0]
        lg_pace_bt = float(ts_df["PACE"].mean())
        records = []

        with st.spinner(f"Running walk-forward backtest on {player_name}'s last {eval_n} games..."):
            for i in range(start_i, len(p_hist_27)):
                train = p_hist_27.iloc[:i].copy()
                test = p_hist_27.iloc[i]
                test_dt = test["GAME_DT"]
                train_all = p_hist_all[p_hist_all["GAME_DT"] < test_dt].copy()
                bt_rng = np.random.default_rng(100 + i)

                opp_raw = test["DERIVED_OPP"] if pd.notna(test["DERIVED_OPP"]) else o_clean
                opp_code = norm_map_bt.get(opp_raw, opp_raw)
                if opp_code not in set(ts_df["team_abbreviation"]):
                    opp_code = o_clean
                o_row_bt = ts_df[ts_df["team_abbreviation"] == opp_code].iloc[0]

                clean_mins_bt = train["MIN_NUM"][train["MIN_NUM"] >= 12.0]
                if len(clean_mins_bt) < 3:
                    clean_mins_bt = train["MIN_NUM"]
                proj_min_bt = float(clean_mins_bt.ewm(span=10, adjust=False).mean().iloc[-1])
                min_sd_bt = float(np.clip(clean_mins_bt.tail(20).std() if len(clean_mins_bt) >= 5 else 3.2, 2.5, 5.5))
                pace_m_bt = float(np.clip((0.5 * (float(p_row_bt["PACE"]) + float(o_row_bt["PACE"]))) / lg_pace_bt, 0.93, 1.07))
                days_gap_bt = int((test_dt.normalize() - train["GAME_DT"].iloc[-1].normalize()).days)
                days_rest_bt = max(0, days_gap_bt - 1)
                rest_m_bt, rest_lbl_bt = (
                    (0.975, "0d (B2B)") if days_rest_bt == 0 else
                    (1.000, "1d (Normal)") if days_rest_bt == 1 else
                    (1.012, "2d (Fresh)") if days_rest_bt == 2 else
                    (0.990, f"{days_rest_bt}d (Rust)")
                )

                dvp_sub_bt = dvp_df[(dvp_df["OPP_TEAM"] == opp_code) & (dvp_df["ARCHETYPE"] == p_arch)]
                eb_w_bt = len(train) / (len(train) + 12.0)

                sim_mins_bt = np.clip(bt_rng.normal(proj_min_bt, min_sd_bt, size=bt_sims), 4.0, 53.0)
                if target_col == "PRA":
                    comps = [("PTS", 1.0), ("REB", 1.0), ("AST", 1.0)]
                elif target_col == "RA":
                    comps = [("REB", 1.0), ("AST", 1.0)]
                elif target_col == "FPTS":
                    comps = [
                        ("PTS", 1.0), ("REB", 1.2), ("AST", 1.5),
                        ("BLK", 3.0), ("STL", 3.0), ("TOV", -1.0),
                    ]
                else:
                    comps = [(target_col, 1.0)]

                sim_tot_bt = np.zeros(bt_sims)
                u_game_bt = bt_rng.uniform(0.0001, 0.9999, size=bt_sims)
                for c_stat, c_weight in comps:
                    pm_curr = train[c_stat] / train["MIN_NUM"]
                    pm_hist = (train_all[c_stat] / train_all["MIN_NUM"]) if not train_all.empty else pm_curr
                    if len(pm_hist) >= 10:
                        cap90 = float(np.percentile(pm_hist, 90))
                        pm_curr = np.minimum(pm_curr, max(cap90, float(pm_hist.mean()) * 1.25))

                    ewma_r = float(pd.Series(pm_curr).ewm(span=10, adjust=False).mean().iloc[-1])
                    prior_r = float(pm_hist.mean())
                    blend_r = eb_w_bt * ewma_r + (1.0 - eb_w_bt) * prior_r

                    c_dvp_bt = (
                        float(dvp_sub_bt[f"{c_stat}_DVP_MULT"].iloc[0])
                        if (not dvp_sub_bt.empty and f"{c_stat}_DVP_MULT" in dvp_sub_bt.columns)
                        else 1.0
                    )
                    final_r = blend_r * c_dvp_bt * pace_m_bt * rest_m_bt

                    r36_bt = pm_hist * 36.0 if len(pm_hist) >= 12 else pm_curr * 36.0
                    m36_bt = max(0.25, float(r36_bt.mean()))
                    v36_bt = max(m36_bt * 1.20, float(r36_bt.var()))
                    disp_bt = float(np.clip((m36_bt ** 2) / (v36_bt - m36_bt), 1.2, 60.0))

                    u_bt = np.clip(0.35 * u_game_bt + 0.65 * bt_rng.uniform(0.0001, 0.9999, size=bt_sims), 0.0001, 0.9999)
                    sim_tot_bt += c_weight * nbinom.ppf(
                        u_bt, disp_bt, disp_bt / (disp_bt + np.maximum(0.02, sim_mins_bt * final_r))
                    )

                line_val = (
                    float(benchmark_value)
                    if bt_line_mode == "Current Sidebar Line"
                    else max(0.5, round(float(train[target_col].tail(10).mean()) * 2.0) / 2.0)
                )
                actual_v = float(test[target_col])
                proj_v = float(np.mean(sim_tot_bt))
                raw_p_over = float(np.mean(sim_tot_bt > line_val) * 100.0)
                raw_p_under = float(np.mean(sim_tot_bt < line_val) * 100.0)
                p_over = 50.0 + 0.42 * (raw_p_over - 50.0)
                p_under = 50.0 + 0.42 * (raw_p_under - 50.0)
                is_push = actual_v == line_val
                pred_over = p_over >= p_under
                conf = max(p_over, p_under)

                if is_push:
                    hit_flag, brier_v, res_txt, act_over, p_norm = None, None, "PUSH", np.nan, np.nan
                else:
                    act_over = 1.0 if actual_v > line_val else 0.0
                    hit = (pred_over and act_over == 1.0) or ((not pred_over) and act_over == 0.0)
                    hit_flag = 1.0 if hit else 0.0
                    res_txt = "✅ HIT" if hit else "❌ MISS"
                    p_norm = np.clip((p_over / 100.0) / max((p_over + p_under) / 100.0, 0.01), 0.0, 1.0)
                    brier_v = (p_norm - act_over) ** 2

                records.append({
                    "Date": test_dt.strftime("%Y-%m-%d"),
                    "Opp": opp_code,
                    "Rest": rest_lbl_bt,
                    "Line": line_val,
                    "Proj Mean": round(proj_v, 1),
                    "Actual": int(actual_v),
                    "Error": round(proj_v - actual_v, 1),
                    "Abs Error": abs(proj_v - actual_v),
                    "P(Over) %": round(p_over, 1),
                    "Lean": f"{'OVER' if pred_over else 'UNDER'} ({conf:.0f}%)",
                    "Conf": conf,
                    "Actual Over": act_over,
                    "P_Norm": p_norm,
                    "Correct": hit_flag,
                    "Brier": brier_v,
                    "Result": res_txt,
                })

        bt_df = pd.DataFrame(records)
        valid_df = bt_df.dropna(subset=["Correct"])
        acc = float(valid_df["Correct"].mean() * 100.0) if not valid_df.empty else 0.0
        brier = float(valid_df["Brier"].mean()) if not valid_df.empty else 0.25
        mae = float(bt_df["Abs Error"].mean())
        hc_df = valid_df[valid_df["Conf"] >= 60.0]
        hc_acc = float(hc_df["Correct"].mean() * 100.0) if not hc_df.empty else 0.0

        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Directional Accuracy", f"{acc:.1f}%", f"{int(valid_df['Correct'].sum())}/{len(valid_df)} Non-Push")
        m2.metric("Brier Score", f"{brier:.3f}", "Strong (<0.21)" if brier < 0.21 else ("Calibrated (<0.25)" if brier < 0.25 else "Needs Tuning (>0.25)"))
        m3.metric(f"{stat_category} MAE", f"{mae:.2f}")
        m4.metric("60%+ Confidence Hit Rate", f"{hc_acc:.1f}%" if len(hc_df) > 0 else "N/A", f"{len(hc_df)} High-Conf Plays")
        m5.metric("Sample Size", f"{len(bt_df)} Games", f"{len(bt_df) - len(valid_df)} Pushes")

        # Walk-Forward Audit Log moved directly up where the charts used to be
        st.markdown("### 🧾 Walk-Forward Audit Log")
        render_hud_table(bt_df[["Date", "Opp", "Rest", "Line", "Proj Mean", "Actual", "Error", "P(Over) %", "Lean", "Result"]].iloc[::-1])

    # ==========================================
    # LIVE MODEL CALIBRATION & ACCURACY TRACKER
    # ==========================================
    st.markdown("---")
    st.markdown("### 📊 Live Model Calibration & Accuracy Tracker")

    LOG_FILE = "calibration_log.csv"
    LOG_COLS = ["date", "matchup", "player", "stat", "pick", "line", "win_prob", "result"]
    stat_col_map_live = {
        "PTS": "PTS", "REB": "REB", "AST": "AST", "PRA": "PRA", "RA": "RA",
        "3PM": "FG3M", "TOV": "TOV", "BLK": "BLK", "STL": "STL",
        "FGA": "FGA", "3PA": "FG3A", "FPTS": "FPTS",
    }

    if os.path.exists(LOG_FILE):
        cal_df = pd.read_csv(LOG_FILE)
        for col in LOG_COLS:
            if col not in cal_df.columns:
                cal_df[col] = ""
    else:
        cal_df = pd.DataFrame(columns=LOG_COLS)

    if cal_df.empty:
        st.info("No live pre-game snapshots logged yet. Open Slate Edges and click **📌 Snapshot Top Edges Before Tip-Off** to start tracking live accuracy.")
    else:
        cal_df["result"] = cal_df["result"].fillna("").astype("object")
        b_col1, b_col2 = st.columns([1.2, 2.8])
        with b_col1:
            if st.button("⚡ Auto-Grade Completed Games", key="auto_grade_cal_btn", use_container_width=True):
                st.cache_data.clear()
                st.session_state["run_auto_grade_now"] = True
                st.rerun()
        if st.session_state.pop("run_auto_grade_now", False):
            graded_count = 0
            if not hist_df.empty and "GAME_DT" in hist_df.columns:
                    hist_lookup = hist_df.copy()
                    hist_lookup["_dt"] = pd.to_datetime(hist_lookup["GAME_DT"]).dt.normalize()
                    hist_lookup["_p_norm"] = (
                        hist_lookup["athlete_display_name"]
                        .astype(str)
                        .str.lower()
                        .str.replace(r"[.\'\-]", "", regex=True)
                        .str.strip()
                    )
                    for r_idx, row in cal_df.iterrows():
                        if str(row.get("result", "")).strip() in ("1", "0", "PUSH"):
                            continue
                        now_ct = datetime.datetime.now(ZoneInfo("America/Chicago"))
                        snap_dt = pd.to_datetime(str(row["date"])).normalize()
                        if snap_dt.date() > now_ct.date():
                            continue
                        if snap_dt.date() == now_ct.date() and now_ct.hour < 21:
                            continue
                        p_norm = (
                            str(row["player"])
                            .lower()
                            .replace(".", "")
                            .replace("'", "")
                            .replace("-", "")
                            .strip()
                        )
                        p_match = hist_lookup[
                            (hist_lookup["_p_norm"] == p_norm) &
                            ((hist_lookup["_dt"] - snap_dt).dt.days.isin([0, 1]))
                        ]
                        s_col = stat_col_map_live.get(str(row["stat"]), str(row["stat"]))
                        if not p_match.empty and s_col in p_match.columns:
                            actual_val = float(p_match.iloc[0][s_col])
                            line_v = float(row["line"])
                            pick_dir = str(row["pick"]).upper()
                            if actual_val == line_v:
                                cal_df.at[r_idx, "result"] = "PUSH"
                            elif (pick_dir == "OVER" and actual_val > line_v) or (pick_dir == "UNDER" and actual_val < line_v):
                                cal_df.at[r_idx, "result"] = "1"
                            else:
                                cal_df.at[r_idx, "result"] = "0"
                            graded_count += 1
                    cal_df.to_csv(LOG_FILE, index=False)
                    if graded_count > 0:
                        st.success(f"Auto-graded {graded_count} completed game(s) from box scores!")
                        st.rerun()
                    else:
                        latest_dt = hist_lookup["_dt"].max().strftime("%Y-%m-%d") if "hist_lookup" in locals() and not hist_lookup.empty else "None"
                        st.info(f"No new completed box scores matched pending snapshots yet (latest box score date in feed: {latest_dt}).")

       # 1. Compute Cumulative Season Metrics across ALL dates in cal_df
        graded = cal_df[cal_df["result"].astype(str).isin(["1", "0"])].copy()
        if not graded.empty:
            graded["hit_num"] = graded["result"].astype(float)
            graded["prob_num"] = graded["win_prob"].astype(float) / 100.0
            graded["brier"] = (graded["prob_num"] - graded["hit_num"]) ** 2

            live_acc = float(graded["hit_num"].mean() * 100.0)
            avg_pred = float(graded["win_prob"].astype(float).mean())
            live_brier = float(graded["brier"].mean())
            cal_gap = live_acc - avg_pred

            cm1, cm2, cm3, cm4 = st.columns(4)
            cm1.metric("Cumulative Graded Record", f"{int(graded['hit_num'].sum())}-{len(graded) - int(graded['hit_num'].sum())}", f"{len(graded)} Total Graded Plays")
            cm2.metric("Cumulative Hit Rate", f"{live_acc:.1f}%", f"{cal_gap:+.1f}% vs Predicted")
            cm3.metric("Avg Predicted Sim Prob", f"{avg_pred:.1f}%")
            cm4.metric("Cumulative Brier Score", f"{live_brier:.3f}", "Well-Calibrated (<0.22)" if live_brier < 0.22 else "Monitor Calibration")

            # Probability Bucket Calibration Table (All-Time Cumulative)
            graded["Confidence Tier"] = pd.cut(
                graded["win_prob"].astype(float),
                bins=[0, 60, 65, 72, 100],
                labels=["55%–60%", "60%–65%", "65%–72%", "72%+"],
            )
            bucket_df = graded.groupby("Confidence Tier", observed=True).agg(
                Plays=("hit_num", "count"),
                Hits=("hit_num", "sum"),
                Predicted_Pct=("win_prob", lambda s: f"{s.astype(float).mean():.1f}%"),
                Actual_Pct=("hit_num", lambda s: f"{s.mean() * 100.0:.1f}%"),
            ).reset_index()
            bucket_df["Hits"] = bucket_df["Hits"].astype(int)
            render_hud_table(bucket_df)

        # 2. Daily Slate Filter so the Hit/Miss Table restarts fresh each day
        avail_dates = sorted(cal_df["date"].astype(str).unique().tolist(), reverse=True)
        date_options = avail_dates + ["ALL DATES (Cumulative)"]
        selected_slate_date = st.selectbox(
            "📅 View Snapshot Slate Date (Top Metrics Stay Cumulative)",
            options=date_options,
            index=0,  # Defaults to the newest daily snapshot
            key="cal_slate_date_filter",
        )
        if selected_slate_date != "ALL DATES (Cumulative)":
            if st.button(f"🔄 Reset {selected_slate_date} to Pending", key="reset_slate_pending_btn"):
                today_mask = cal_df["date"].astype(str) == selected_slate_date
                cal_df.loc[today_mask, "result"] = ""
                cal_df.to_csv(LOG_FILE, index=False)
                st.success(f"Reset {selected_slate_date} rows back to PENDING!")
                st.rerun()
        if selected_slate_date == "ALL DATES (Cumulative)":
            table_cal = cal_df.copy()
        else:
            table_cal = cal_df[cal_df["date"].astype(str) == selected_slate_date].copy()
            day_graded = table_cal[table_cal["result"].astype(str).isin(["1", "0"])]
            if not day_graded.empty:
                d_wins = int(day_graded["result"].astype(float).sum())
                d_losses = len(day_graded) - d_wins
                st.caption(f"Showing **{selected_slate_date}** slate ({d_wins}-{d_losses} graded, {len(table_cal) - len(day_graded)} pending) • Cumulative record preserved above.")
            else:
                st.caption(f"Showing **{selected_slate_date}** slate ({len(table_cal)} pending plays) • Cumulative record preserved above.")

        display_cal = table_cal.copy()
        display_cal["win_prob"] = display_cal["win_prob"].apply(lambda x: f"{float(x):.1f}%")
        display_cal["result"] = (
            display_cal["result"]
            .fillna("")
            .astype(str)
            .str.strip()
            .replace(
                {"1": "✅ HIT", "1.0": "✅ HIT", "0": "❌ MISS", "0.0": "❌ MISS", "PUSH": "➖ PUSH", "": "⏳ PENDING", "nan": "⏳ PENDING", "None": "⏳ PENDING"}
            )
        )
        display_cal.columns = ["DATE", "MATCHUP", "PLAYER", "MARKET", "PICK", "LINE", "WIN PROB", "STATUS"]

        render_hud_table(display_cal)
        with st.expander("✏️ Manual Grade / Edit Rows"):
            edited_cal = st.data_editor(
                cal_df,
                num_rows="dynamic",
                use_container_width=True,
                key="live_cal_editor",
                column_config={
                    "result": st.column_config.SelectboxColumn(
                        "Result (1=Hit, 0=Miss)",
                        options=["", "1", "0", "PUSH"],
                        default="",
                    )
                },
            )
            if st.button("💾 Save Graded Results", key="save_cal_btn"):
                edited_cal.to_csv(LOG_FILE, index=False)
                st.success("Saved graded results to calibration_log.csv!")

        st.download_button(
            "⬇️ Export Calibration Log CSV",
            data=cal_df.to_csv(index=False),
            file_name="nba_sim_calibration_log.csv",
            mime="text/csv",
            key="dl_cal_btn",
            )
        render_nav_bar(team_injuries)
       # ==========================================
# PAGE 4: SLATE EDGES & TOP DFS PICKS SCANNER
# ==========================================
elif st.session_state.active_page == "edges":
    st.button("⬅️  📊 Back to Statistics & Projections", on_click=go_to_stats, key="top_edges_back")
    st.markdown("## ⚡ Slate Edges & Top DFS Picks")

    import re

    def _norm_player_key(raw_name):
        s = str(raw_name).strip().lower()
        s = re.sub(r"[.\'\-]", "", s)
        s = re.sub(r"\s+(jr|sr|ii|iii|iv)$", "", s)
        return re.sub(r"\s+", " ", s).strip()

    slate_edges = get_upcoming_slate(days_ahead=2)
    props_res = get_live_dfs_prop_lines()
    props_map = props_res[0] if isinstance(props_res, tuple) else props_res

    ec1, ec2, ec3 = st.columns(3)
    with ec1:
        min_edge_prob = st.slider("Min Sim Win Probability (%)", 53.0, 75.0, 58.0, 0.5)
    with ec2:
        stat_filter_edges = st.multiselect(
            "Filter Markets",
            ["PTS", "REB", "AST", "PRA", "RA", "3PM", "TOV", "BLK", "STL", "FGA", "3PA", "FPTS"],
            default=["PTS", "REB", "AST", "PRA", "RA", "3PM"],
        )
    with ec3:
        edge_sims = st.selectbox("Simulations per Prop", [5000, 10000, 20000], index=1, key="edges_sims")

    stat_to_col_edges = {
        "PTS": "PTS", "REB": "REB", "AST": "AST", "PRA": "PRA", "RA": "RA",
        "3PM": "FG3M", "TOV": "TOV", "BLK": "BLK", "STL": "STL",
        "FGA": "FGA", "3PA": "FG3A", "FPTS": "FPTS",
    }
    norm_team_edges = {
        "SAS": "SA", "SA": "SA", "GSW": "GS", "GS": "GS", "NYK": "NY", "NY": "NY",
        "NOP": "NO", "NO": "NO", "UTA": "UTAH", "UTAH": "UTAH", "WAS": "WSH", "WSH": "WSH",
    }

    if not slate_edges:
        st.warning("No upcoming NBA games found on the slate right now.")
    elif not props_map:
        st.warning("No live DFS prop lines returned from PrizePicks or Underdog right now.")
    else:
        edge_candidates = []
        lg_pace_edges = float(ts_df["PACE"].mean())
        active_teams = set(slate_edges.keys())

        # Build injured/out player set so ruled-out players are skipped
        out_players_set = set()
        injuries_dict, _, _ = get_live_injuries_and_news()
        out_players_set = set()
        for t_k, inj_list in injuries_dict.items():
            for inj in inj_list:
                if str(inj.get("status", "")).lower() in ("out", "doubtful", "suspension"):
                    out_players_set.add(_norm_player_key(inj.get("name", "")))

        slate_players = reg_df[reg_df["team_abbreviation"].isin(active_teams)]["athlete_display_name"].unique()

        with st.spinner(f"Scanning live DFS lines across {len(slate_players)} active slate players..."):
            for idx_p, p_name in enumerate(slate_players):
                p_norm = _norm_player_key(p_name)
                if p_norm in out_players_set or p_norm not in props_map:
                    continue

                p_props = props_map[p_norm]
                p_27 = reg_df[reg_df["athlete_display_name"] == p_name].sort_values("GAME_DT")
                if len(p_27) < 5:
                    continue

                p_tm = str(p_27["team_abbreviation"].iloc[-1])
                if p_tm not in slate_edges:
                    continue

                game_info = slate_edges[p_tm]
                opp_tm = norm_team_edges.get(game_info["opp"], game_info["opp"])
                if p_tm not in set(ts_df["team_abbreviation"]) or opp_tm not in set(ts_df["team_abbreviation"]):
                    continue

                p_all = hist_df[hist_df["athlete_display_name"] == p_name].sort_values("GAME_DT")
                p_arch_e = str(p_27["ARCHETYPE"].iloc[-1])
                p_row_e = ts_df[ts_df["team_abbreviation"] == p_tm].iloc[0]
                o_row_e = ts_df[ts_df["team_abbreviation"] == opp_tm].iloc[0]

                o_row_e = ts_df[ts_df["team_abbreviation"] == opp_tm].iloc[0]

                clean_mins_e = p_27["MIN_NUM"][p_27["MIN_NUM"] >= 12.0]
                if len(clean_mins_e) < 3:
                    clean_mins_e = p_27["MIN_NUM"]
                proj_min_e = float(clean_mins_e.ewm(span=10, adjust=False).mean().iloc[-1])
                if proj_min_e < 14.0:
                    continue
                min_sd_e = float(np.clip(clean_mins_e.tail(20).std() if len(clean_mins_e) >= 5 else 3.2, 2.5, 5.5))
                pace_m_e = float(np.clip((0.5 * (float(p_row_e["PACE"]) + float(o_row_e["PACE"]))) / lg_pace_edges, 0.93, 1.07))
                days_gap_e = int((game_info["game_date"].normalize() - p_27["GAME_DT"].iloc[-1].normalize()).days)
                days_rest_e = max(0, days_gap_e - 1)
                rest_m_e = 0.975 if days_rest_e == 0 else (1.000 if days_rest_e == 1 else (1.012 if days_rest_e == 2 else 0.990))

                dvp_sub_e = dvp_df[(dvp_df["OPP_TEAM"] == opp_tm) & (dvp_df["ARCHETYPE"] == p_arch_e)]
                eb_w_e = len(p_27) / (len(p_27) + 12.0)

                rng_e = np.random.default_rng(7000 + idx_p)
                sim_mins_e = np.clip(rng_e.normal(proj_min_e, min_sd_e, size=edge_sims), 4.0, 53.0)

                for mkt, line_val in p_props.items():
                    if mkt not in stat_filter_edges or mkt not in stat_to_col_edges:
                        continue
                    t_col = stat_to_col_edges[mkt]

                    if t_col == "PRA":
                        comps = [("PTS", 1.0), ("REB", 1.0), ("AST", 1.0)]
                    elif t_col == "RA":
                        comps = [("REB", 1.0), ("AST", 1.0)]
                    elif t_col == "FPTS":
                        comps = [("PTS", 1.0), ("REB", 1.2), ("AST", 1.5), ("BLK", 3.0), ("STL", 3.0), ("TOV", -1.0)]
                    else:
                        comps = [(t_col, 1.0)]

                    sim_tot_e = np.zeros(edge_sims)
                    u_game_e = rng_e.uniform(0.0001, 0.9999, size=edge_sims)
                    for c_stat, c_w in comps:
                        pm_curr = p_27[c_stat] / p_27["MIN_NUM"]
                        pm_hist = (p_all[c_stat] / p_all["MIN_NUM"]) if not p_all.empty else pm_curr
                        if len(pm_hist) >= 10:
                            cap90 = float(np.percentile(pm_hist, 90))
                            pm_curr = np.minimum(pm_curr, max(cap90, float(pm_hist.mean()) * 1.25))

                        ewma_r = float(pd.Series(pm_curr).ewm(span=10, adjust=False).mean().iloc[-1])
                        prior_r = float(pm_hist.mean())
                        blend_r = eb_w_e * ewma_r + (1.0 - eb_w_e) * prior_r

                        c_dvp = (
                            float(dvp_sub_e[f"{c_stat}_DVP_MULT"].iloc[0])
                            if (not dvp_sub_e.empty and f"{c_stat}_DVP_MULT" in dvp_sub_e.columns)
                            else 1.0
                        )
                        final_r = blend_r * c_dvp * pace_m_e * rest_m_e

                        r36 = pm_hist * 36.0 if len(pm_hist) >= 12 else pm_curr * 36.0
                        m36 = max(0.25, float(r36.mean()))
                        v36 = max(m36 * 1.20, float(r36.var()))
                        disp = float(np.clip((m36 ** 2) / (v36 - m36), 1.2, 60.0))

                        u_e = np.clip(0.35 * u_game_e + 0.65 * rng_e.uniform(0.0001, 0.9999, size=edge_sims), 0.0001, 0.9999)
                        sim_tot_e += c_w * nbinom.ppf(
                            u_e, disp, disp / (disp + np.maximum(0.02, sim_mins_e * final_r))
                        )

                    raw_p_over = float(np.mean(sim_tot_e > float(line_val)) * 100.0)
                    raw_p_under = float(np.mean(sim_tot_e < float(line_val)) * 100.0)
                    p_over = 50.0 + 0.42 * (raw_p_over - 50.0)
                    p_under = 50.0 + 0.42 * (raw_p_under - 50.0)
                    best_prob = max(p_over, p_under)

                    if best_prob >= min_edge_prob:
                        direction = "OVER" if p_over >= p_under else "UNDER"
                        proj_mean = float(np.mean(sim_tot_e))
                        l10_hit = float(
                            ((p_27[t_col].tail(10) > float(line_val)) if direction == "OVER" else (p_27[t_col].tail(10) < float(line_val))).mean() * 100.0
                        )
                        edge_candidates.append({
                            "Player": p_name,
                            "Matchup": game_info["matchup"],
                            "Stat": mkt,
                            "Direction": direction,
                            "Line": float(line_val),
                            "Proj Mean": round(proj_mean, 1),
                            "Edge": round(proj_mean - float(line_val), 1),
                            "Sim Prob %": round(best_prob, 1),
                            "L10 Hit %": f"{l10_hit:.0f}%",
                        })

        edge_candidates.sort(key=lambda x: x["Sim Prob %"], reverse=True)

        if not edge_candidates:
            st.info(f"No props exceeded {min_edge_prob:.1f}% win probability. Lower the slider to see more plays.")
        else:
            top_e = edge_candidates[0]
            em1, em2, em3, em4 = st.columns(4)
            em1.metric("Qualifying Edges", len(edge_candidates))
            em2.metric("Top Edge Play", f"{top_e['Player']} ({top_e['Stat']})", f"{top_e['Direction']} {top_e['Line']} ({top_e['Sim Prob %']}%)")
            em3.metric("62%+ Lock Plays", sum(1 for x in edge_candidates if x["Sim Prob %"] >= 62.0))
            em4.metric("Over / Under Split", f"{sum(1 for x in edge_candidates if x['Direction'] == 'OVER')}O / {sum(1 for x in edge_candidates if x['Direction'] == 'UNDER')}U")

            st.markdown("### 🔥 Highest-Probability Slate Edges")
            render_hud_table(pd.DataFrame(edge_candidates[:30]))

            if st.button("📌 Snapshot Top Edges Before Tip-Off", key="snap_cal_edges"):
                LOG_FILE = "calibration_log.csv"
                LOG_COLS = ["date", "matchup", "player", "stat", "pick", "line", "win_prob", "result"]
                cal_df = pd.read_csv(LOG_FILE) if os.path.exists(LOG_FILE) else pd.DataFrame(columns=LOG_COLS)
                today_str = datetime.datetime.now(ZoneInfo("America/Chicago")).strftime("%Y-%m-%d")
                new_rows = [
                    {
                        "date": today_str,
                        "matchup": edge["Matchup"],
                        "player": edge["Player"],
                        "stat": edge["Stat"],
                        "pick": edge["Direction"],
                        "line": edge["Line"],
                        "win_prob": edge["Sim Prob %"],
                        "result": "",
                    }
                    for edge in edge_candidates[:15]
                ]
                combined_cal = pd.concat([cal_df, pd.DataFrame(new_rows)], ignore_index=True)
                combined_cal = combined_cal.drop_duplicates(subset=["date", "player", "stat", "line"], keep="first")
                combined_cal.to_csv(LOG_FILE, index=False)
                st.success(f"Saved {len(new_rows)} pre-game edges! Open Backtest & Calibration after tonight's games finish to auto-grade.")

    render_nav_bar(team_injuries)
elif st.session_state.active_page == "fantasy":
    st.button("⬅️ 📊 Back to Statistics & Projections", on_click=go_to_stats, key="top_fan_back")
    st.markdown(
        """
        <div class='hud-panel' style='padding: 20px; border-left: 4px solid #f59e0b; margin-bottom: 18px;'>
            <div style='font-family:Orbitron; font-size:20px; font-weight:800; color:#f8fafc;'>
                🎯 UPCOMING GAME PLAYER LINES
            </div>
            <div style='color:#94a3b8; font-size:13px; margin-top:4px;'>
                Search any NBA player on the upcoming slate to view live platform lines (PTS, PRA, REB, AST, RA, 3PM, TOV, BLK, STL, FGA, 3PA, FPTS).
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    dfs_props_map, feed_diag = get_live_dfs_prop_lines()
    name_col = "athlete_display_name" if "athlete_display_name" in reg_df.columns else "PLAYER_NAME"
    local_names = set(reg_df[name_col].dropna().unique()) if not reg_df.empty and name_col in reg_df.columns else set()
    board_names = {name.title() for name in dfs_props_map.keys()}
    all_searchable_players = sorted(list(board_names | {player_name})) if board_names else sorted(list(local_names))

    if not all_searchable_players:
        st.warning("No player data loaded yet. Check your Parquet data source or internet connection.")
    else:
        if "fantasy_player_search_box" not in st.session_state:
            st.session_state["fantasy_player_search_box"] = st.session_state.get("sidebar_player_select")

        stat_categories = ["All Categories", "PTS", "PRA", "REB", "AST", "RA", "3PM", "TOV", "BLK", "STL", "FGA", "3PA", "FPTS"]

        search_col1, search_col2, search_col3 = st.columns([2, 1.2, 1])
        with search_col1:
            selected_fantasy_raw = st.selectbox(
                "🔍 Search Any NBA Player (Type Name to Filter)",
                options=all_searchable_players,
                placeholder="Select Player...",
                key="fantasy_player_search_box",
                on_change=sync_from_fantasy,
            )

        selected_fantasy_player = selected_fantasy_raw if selected_fantasy_raw else player_name

        with search_col2:
            selected_stat_cat = st.selectbox(
                "📊 Stat Category (Board Filter)",
                options=stat_categories,
                index=0,
                key="fantasy_stat_cat_filter",
            )
        with search_col3:
            st.markdown("<div style='height:28px;'></div>", unsafe_allow_html=True)
            if st.button("🔄 Refresh Live Lines", use_container_width=True):
                get_live_dfs_prop_lines.clear()
                st.rerun()

        st.caption(
            f"📡 Live Board Status: {len(dfs_props_map)} players active on board ({feed_diag})"
            if dfs_props_map
            else f"📡 Live Board Status: 0 active lines returned — Diagnostics: {feed_diag}"
        )

        import re
        p_key = re.sub(r"\s+", " ", re.sub(r"\s+(jr|sr|ii|iii|iv)$", "", re.sub(r"[.\'\-]", "", selected_fantasy_player.strip().lower()))).strip()
        player_props = dfs_props_map.get(p_key, {})

        if player_props:
            st.markdown(f"### 🎯 Live Upcoming Game Lines — **{selected_fantasy_player}**")

            m1, m2, m3, m4, m5, m6 = st.columns(6)
            m1.metric("PTS", player_props.get("PTS", "—"))
            m2.metric("PRA", player_props.get("PRA", "—"))
            m3.metric("REB", player_props.get("REB", "—"))
            m4.metric("AST", player_props.get("AST", "—"))
            m5.metric("REB+AST", player_props.get("RA", "—"))
            m6.metric("3PM", player_props.get("3PM", "—"))

            m7, m8, m9, m10, m11, m12 = st.columns(6)
            m7.metric("TOV", player_props.get("TOV", "—"))
            m8.metric("BLK", player_props.get("BLK", "—"))
            m9.metric("STL", player_props.get("STL", "—"))
            m10.metric("FGA", player_props.get("FGA", "—"))
            m11.metric("3PA", player_props.get("3PA", "—"))
            m12.metric("FANTASY SCORE", player_props.get("FPTS", "—"))

            line_row = {
                "PLAYER": selected_fantasy_player,
                "PTS": player_props.get("PTS", "—"),
                "PRA": player_props.get("PRA", "—"),
                "REB": player_props.get("REB", "—"),
                "AST": player_props.get("AST", "—"),
                "RA": player_props.get("RA", "—"),
                "3PM": player_props.get("3PM", "—"),
                "TOV": player_props.get("TOV", "—"),
                "BLK": player_props.get("BLK", "—"),
                "STL": player_props.get("STL", "—"),
                "FGA": player_props.get("FGA", "—"),
                "3PA": player_props.get("3PA", "—"),
                "FANTASY SCORE": player_props.get("FPTS", "—"),
            }
            render_hud_table(pd.DataFrame([line_row]))
        else:
            st.info(f"No upcoming game lines are currently posted on the board for **{selected_fantasy_player}**.")

        # Optional Slate-Wide Stat Category View
        if selected_stat_cat != "All Categories" and dfs_props_map:
            cat_rows = []
            for p_name, p_stats in sorted(dfs_props_map.items()):
                if selected_stat_cat in p_stats:
                    cat_rows.append({
                        "PLAYER": p_name.title(),
                        selected_stat_cat: p_stats[selected_stat_cat],
                        "PTS": p_stats.get("PTS", "—"),
                        "REB": p_stats.get("REB", "—"),
                        "AST": p_stats.get("AST", "—"),
                        "FANTASY SCORE": p_stats.get("FPTS", "—"),
                    })
            st.markdown(f"#### 📋 Active Slate Players with **{selected_stat_cat}** Lines ({len(cat_rows)})")
            if cat_rows:
                render_hud_table(pd.DataFrame(cat_rows))
            else:
                st.info(f"No **{selected_stat_cat}** lines are posted on the board yet.")

    render_nav_bar(team_injuries)
