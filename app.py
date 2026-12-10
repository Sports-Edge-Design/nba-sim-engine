import datetime
from zoneinfo import ZoneInfo
import requests
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from scipy.stats import norm, nbinom

st.set_page_config(page_title="NBA Monte Carlo Engine", page_icon="🏀", layout="wide")

# ==========================================
# FUTURISTIC CYBER-HUD VISUAL THEME (CSS)
# ==========================================
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Orbitron:wght@500;700;800&family=Inter:wght@400;500;600;700&display=swap');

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

    .hud-table-wrap:hover {
        border-color: rgba(56, 189, 248, 0.60) !important;
    }
    .hud-table tr:hover td {
        background-color: rgba(56, 189, 248, 0.08) !important;
    }

    section[data-testid="stSidebar"] {
        background-color: #080c18 !important;
        border-right: 1px solid rgba(56, 189, 248, 0.22) !important;
    }

    div[data-testid="stAlert"] {
        background: linear-gradient(145deg, rgba(15, 23, 42, 0.85), rgba(9, 13, 26, 0.92)) !important;
        border: 1px solid rgba(56, 189, 248, 0.35) !important;
        border-radius: 12px !important;
        box-shadow: 0 4px 18px rgba(0, 0, 0, 0.4) !important;
        backdrop-filter: blur(6px) !important;
    }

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


def set_page(page_key: str):
    st.session_state.active_page = page_key


def render_hud_table(df: pd.DataFrame):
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


def render_page_nav():
    st.markdown("---")
    c1, c2, c3 = st.columns(3)
    with c1:
        st.button(
            "📊 Statistics & Projections",
            use_container_width=True,
            disabled=(st.session_state.active_page == "stats"),
            on_click=set_page,
            args=("stats",),
            key=f"nav_stats_{st.session_state.active_page}",
        )
    with c2:
        st.button(
            "📰 Live News & Injury Impact →",
            use_container_width=True,
            disabled=(st.session_state.active_page == "news"),
            on_click=set_page,
            args=("news",),
            key=f"nav_news_{st.session_state.active_page}",
        )
    with c3:
        st.button(
            "🎯 Backtesting & Calibration →",
            use_container_width=True,
            disabled=(st.session_state.active_page == "backtest"),
            on_click=set_page,
            args=("backtest",),
            key=f"nav_backtest_{st.session_state.active_page}",
        )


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
    hist["FG2M"] = np.maximum(hist["FGM"] - hist["FG3M"], 0)
    hist["MIN_NUM"] = pd.to_numeric(hist["minutes"], errors="coerce")
    hist["GAME_DT"] = pd.to_datetime(hist["game_date"])

    # Upgrade 1: Starter Flag Extraction
    if "starter" in hist.columns:
        hist["IS_STARTER"] = hist["starter"].fillna(False).astype(bool).astype(int)
    else:
        hist["IS_STARTER"] = (hist["MIN_NUM"] >= 26.0).astype(int)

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

    p_profiles = reg.groupby("athlete_display_name", as_index=False).agg(TOT_AST=("AST", "sum"), TOT_REB=("REB", "sum"))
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
        FG2M=("FG2M", "sum"),
        FG2A=("FG2A", "sum"),
    )
    tg["POSS"] = tg["FGA"] + 0.44 * tg["FTA"] - tg["OREB"] + tg["TOV"]

    oa = pd.merge(
        tg[["game_id", "team_abbreviation", "POSS", "PTS"]],
        tg[
            [
                "game_id", "team_abbreviation", "PTS", "REB", "AST", "FG3M",
                "TOV", "BLK", "STL", "FGA", "FG3A", "FG2M", "FG2A", "POSS"
            ]
        ],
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
    oa["OPP_FG2_PCT"] = np.where(oa["FG2A"] > 0, oa["FG2M"] / oa["FG2A"], 0.54)

    ts = oa.groupby("team_abbreviation_x", as_index=False).agg(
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
        OPP_FG2_PCT=("OPP_FG2_PCT", "mean"),
    ).rename(columns={"team_abbreviation_x": "team_abbreviation"})

    # Ranks: 1 = stingiest defense, 30 = softest defense
    rank_cols = [
        ("DEF_RTG", "DEF_RANK", True),
        ("REB_100", "REB_RANK", True),
        ("AST_100", "AST_RANK", True),
        ("FG3_100", "FG3_RANK", True),
        ("TOV_100", "TOV_RANK", False),
        ("BLK_100", "BLK_RANK", False),  # More blocks = better rim protection (Rank 1)
        ("STL_100", "STL_RANK", False),
        ("FGA_100", "FGA_RANK", True),
        ("FG3A_100", "FG3A_RANK", True),
        ("OPP_FG2_PCT", "FG2_PCT_RANK", True),
    ]
    for col, r_col, asc in rank_cols:
        ts[r_col] = ts[col].rank(ascending=asc)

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


@st.cache_data(ttl=600, show_spinner="Fetching upcoming NBA schedule & live starter flags...")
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

                ev_id = ev.get("id", "")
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

                # Check live pre-game ESPN summary for projected/confirmed starters
                starters_map = {h_a: set(), a_a: set()}
                if ev_id and offset <= 1:
                    try:
                        sum_url = f"https://site.api.espn.com/apis/site/v2/sports/basketball/nba/summary?event={ev_id}"
                        sum_data = requests.get(sum_url, timeout=4).json()
                        for r_team in sum_data.get("rosters", []):
                            t_raw = r_team.get("team", {}).get("abbreviation", "")
                            t_norm = abbr_fix.get(t_raw, t_raw)
                            for entry in r_team.get("roster", []):
                                if entry.get("starter") is True:
                                    ath_name = entry.get("athlete", {}).get("displayName", "")
                                    if ath_name and t_norm in starters_map:
                                        starters_map[t_norm].add(ath_name)
                    except Exception:
                        pass

                if h_a not in slate:
                    slate[h_a] = {
                        "opp": a_a,
                        "spread": sp_h,
                        "total": ou,
                        "home": True,
                        "date_label": date_label,
                        "game_date": game_date_norm,
                        "matchup": f"{a_a} @ {h_a}",
                        "confirmed_starters": starters_map.get(h_a, set()),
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
                        "confirmed_starters": starters_map.get(a_a, set()),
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


# ==========================================
# CORE SIMULATION ENGINE (SHARED BY LIVE & BACKTEST)
# ==========================================
STAT_KEY_MAP = {
    "Points": "PTS",
    "Rebounds": "REB",
    "Assists": "AST",
    "PRA": "PRA",
    "Reb + Ast": "RA",
    "3-Pointers Made": "FG3M",
    "Turnovers": "TOV",
    "Blocks": "BLK",
    "Steals": "STL",
    "FG Attempted": "FGA",
    "3PT Attempted": "FG3A",
}


def run_player_simulation(
    player_df: pd.DataFrame,
    player_full_hist: pd.DataFrame,
    reg_df: pd.DataFrame,
    ts_df: pd.DataFrame,
    dvp_df: pd.DataFrame,
    p_team: str,
    o_clean: str,
    expected_margin: float,
    expected_total: float,
    is_home: bool,
    location_mode: str,
    target_dt: pd.Timestamp,
    injured_teammates: list,
    lineup_role_override: str,
    confirmed_starters: set,
    foul_trouble_risk: str,
    override_minutes: float,
    stat_category: str,
    benchmark_value: float,
    n_sims: int = 25000,
    seed: int = 42,
):
    rng = np.random.default_rng(seed)
    p_arch = player_df["ARCHETYPE"].iloc[-1]
    p_row = ts_df[ts_df["team_abbreviation"] == p_team].iloc[0]
    o_row = ts_df[ts_df["team_abbreviation"] == o_clean].iloc[0]

    # 1. Pace & Game Environment Multiplier
    lg_avg_pace = float(ts_df["PACE"].mean())
    expected_game_pace = 0.5 * (float(p_row["PACE"]) + float(o_row["PACE"]))
    pace_mult = float(np.clip(expected_game_pace / lg_avg_pace, 0.93, 1.07))
    implied_team_pts = (expected_total / 2.0) - (expected_margin / 2.0)
    pts_env_ratio = float(np.clip(implied_team_pts / float(p_row["TEAM_PPG"]), 0.90, 1.10))
    env_mult = 0.30 * pace_mult + 0.70 * pts_env_ratio

    # 2. Upgrade 3: Granular 4-Tier Schedule Rest Curve
    team_games_dates = (
        reg_df[(reg_df["team_abbreviation"] == p_team) & (reg_df["GAME_DT"] < target_dt)]["GAME_DT"]
        .drop_duplicates()
        .sort_values()
    )
    if not team_games_dates.empty:
        days_since_last = int((target_dt.normalize() - team_games_dates.iloc[-1].normalize()).days)
        days_rest = max(0, days_since_last - 1)
    else:
        days_rest = 1

    if days_rest == 0:
        rest_mult, rest_label = 0.972, "0 Days (B2B)"
    elif days_rest == 1:
        rest_mult, rest_label = 1.000, "1 Day (Normal)"
    elif days_rest == 2:
        rest_mult, rest_label = 1.012, "2 Days (Fresh)"
    else:
        rest_mult, rest_label = 0.990, f"{days_rest}+ Days (Rust)"

    # 3. Dampened Home/Away Splits
    if location_mode == "NEUTRAL":
        loc_str, loc_mult = "NEUTRAL", 1.0
    else:
        loc_str = "HOME" if is_home else "AWAY"
        loc_mult = 1.0
        if "home_away" in player_full_hist.columns:
            sub_loc = player_full_hist[player_full_hist["home_away"].astype(str).str.lower() == loc_str.lower()]
            if len(sub_loc) >= 15:
                all_pra_m = (player_full_hist["PRA"] / player_full_hist["MIN_NUM"]).mean()
                loc_pra_m = (sub_loc["PRA"] / sub_loc["MIN_NUM"]).mean()
                raw_loc_mult = float(np.clip(loc_pra_m / max(all_pra_m, 0.05), 0.94, 1.06))
                loc_mult = 1.0 + 0.50 * (raw_loc_mult - 1.0)

    # 4. Usage, Efficiency & Shot Profile Shares
    szn_usg = float(player_df["USG_PCT"].mean())
    l10_usg = float(player_df["USG_PCT"].tail(10).mean())
    szn_ts = float(player_df["TS_PCT"].mean())
    total_fga = max(float(player_df["FGA"].sum()), 1.0)
    fg3_share = (float(player_df["FG3A"].sum()) / total_fga) * 100.0
    fg2_share = 100.0 - fg3_share

    # 5. Teammate Injury On/Off + Starter Void Detection
    core_stats = ["PTS", "REB", "AST", "FG3M", "TOV", "BLK", "STL", "FGA", "FG3A"]
    on_off_notes = []
    impact_breakdown_rows = []
    stat_on_off = {s: 1.0 for s in core_stats}
    combined_min_delta = 0.0
    combined_usg_delta = 0.0
    injured_starter_voids = 0
    p_tg = player_df[player_df["team_abbreviation"] == p_team]

    for tm_full in injured_teammates:
        tm_df = reg_df[(reg_df["team_abbreviation"] == p_team) & (reg_df["athlete_display_name"] == tm_full)]
        if not tm_df.empty:
            if tm_df["IS_STARTER"].mean() >= 0.50:
                injured_starter_voids += 1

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
                    "PTS/36 Impact": f"{pts_pm_delta:+.1f}",
                })
            else:
                impact_breakdown_rows.append({
                    "Absent Teammate": tm_full,
                    "Sample (GP)": f"{len(off_g)} off (Low sample)",
                    "Min Impact": "0.0 min",
                    "USG% Impact": "0.0%",
                    "PTS/36 Impact": "0.0",
                })

    if combined_min_delta > 2.5:
        for s in core_stats:
            if stat_on_off[s] > 1.0:
                stat_on_off[s] = 1.0 + 0.65 * (stat_on_off[s] - 1.0)

    # 6. Upgrade 1: Starting vs. Bench Role Detection & Minutes Blending
    p_name = player_df["athlete_display_name"].iloc[-1]
    starter_rate = float(player_df["IS_STARTER"].mean())
    recent_starter_rate = float(player_df["IS_STARTER"].tail(5).mean())
    starter_games = player_df[player_df["IS_STARTER"] == 1]
    bench_games = player_df[player_df["IS_STARTER"] == 0]

    is_regular_starter = (starter_rate >= 0.50) or (recent_starter_rate >= 0.80)
    is_live_starter = p_name in confirmed_starters

    if lineup_role_override == "STARTER":
        detected_role = "STARTER (Manual)"
        is_projected_starter = True
    elif lineup_role_override == "BENCH":
        detected_role = "BENCH (Manual)"
        is_projected_starter = False
    else:
        if is_live_starter and not is_regular_starter:
            detected_role = "AUTO-PROMOTED (Live)"
            is_projected_starter = True
        elif not is_regular_starter and injured_starter_voids > 0 and float(player_df["MIN_NUM"].mean()) >= 18.0:
            detected_role = "AUTO-PROMOTED (Void)"
            is_projected_starter = True
        elif is_regular_starter or is_live_starter:
            detected_role = "STARTER"
            is_projected_starter = True
        else:
            detected_role = "BENCH"
            is_projected_starter = False

    # Base exponentially-weighted minutes + role-specific blending
    n_gp = len(player_df)
    weights = np.exp(np.linspace(-1.0, 0.0, n_gp))
    weights /= weights.sum()
    ewma_min = float(np.sum(player_df["MIN_NUM"].values * weights))

    role_min_bump = 0.0
    if is_projected_starter:
        if len(starter_games) >= 3:
            st_min = float(starter_games["MIN_NUM"].mean())
            base_min = 0.65 * st_min + 0.35 * ewma_min
        else:
            base_min = ewma_min
        # +4.0 to +6.0 min bump when a regular reserve steps into the starting five
        if not is_regular_starter:
            bump_target = 5.0 if len(starter_games) < 3 else max(4.0, min(6.0, float(starter_games["MIN_NUM"].mean()) - ewma_min))
            role_min_bump = float(np.clip(bump_target, 4.0, 6.0))
    else:
        if len(bench_games) >= 3:
            bn_min = float(bench_games["MIN_NUM"].mean())
            base_min = 0.65 * bn_min + 0.35 * ewma_min
        else:
            base_min = ewma_min

    # Blowout & foul trouble minutes sensitivity
    blowout_pen = max(0.0, (abs(expected_margin) - 8.5) * 0.24)
    foul_pen = {"Low": 0.0, "Medium": 1.4, "High": 3.2}[foul_trouble_risk]

    if override_minutes > 0.0:
        proj_minutes = float(override_minutes)
    else:
        proj_minutes = float(np.clip(base_min + role_min_bump + combined_min_delta - blowout_pen - foul_pen, 10.0, 42.0))

    min_std = float(np.clip(player_df["MIN_NUM"].std() if n_gp >= 4 else 3.5, 2.2, 5.8))
    sim_minutes = np.clip(rng.normal(proj_minutes, min_std, size=n_sims), 8.0, 44.0)

    # 7. Upgrade 2: Shot-Profile & Rim-Protection Matchup Multiplier (2PA vs. 3PA)
    dvp_row_df = dvp_df[(dvp_df["OPP_TEAM"] == o_clean) & (dvp_df["ARCHETYPE"] == p_arch)]
    dvp_row = dvp_row_df.iloc[0] if not dvp_row_df.empty else None

    # 3PT Perimeter Defense Multiplier (1 = best 3PT D, 30 = worst 3PT D)
    fg3_def_factor = 1.0 + ((float(o_row["FG3_RANK"]) - 15.5) / 14.5) * 0.045
    fg3a_vol_factor = 1.0 + ((float(o_row["FG3A_RANK"]) - 15.5) / 14.5) * 0.025
    perimeter_mult = float(np.clip(0.65 * fg3_def_factor + 0.35 * fg3a_vol_factor, 0.92, 1.08))

    # Interior Rim Protection Multiplier (BLK_RANK 1 = most blocks/best rim protection; FG2_PCT_RANK 30 = highest 2PT% allowed)
    blk_rim_factor = 1.0 + ((float(o_row["BLK_RANK"]) - 15.5) / 14.5) * 0.045
    fg2_pct_factor = 1.0 + ((float(o_row["FG2_PCT_RANK"]) - 15.5) / 14.5) * 0.040
    rim_mult = float(np.clip(0.55 * blk_rim_factor + 0.45 * fg2_pct_factor, 0.92, 1.08))

    w3 = fg3_share / 100.0
    w2 = fg2_share / 100.0
    shot_profile_pts_mult = float(np.clip(w3 * perimeter_mult + w2 * rim_mult, 0.92, 1.09))

    # 8. Per-Minute Rates & Matchup Multipliers Across All 9 Core Stats
    stat_mults = {}
    for s in core_stats:
        dvp_m = float(dvp_row[f"{s}_DVP_MULT"]) if dvp_row is not None else 1.0
        if s == "PTS":
            # Blend Shot-Profile Rim/Perimeter Interaction (70%) + Positional DvP (30%)
            matchup_m = 0.70 * shot_profile_pts_mult + 0.30 * dvp_m
        elif s in ("FG3M", "FG3A"):
            matchup_m = 0.65 * perimeter_mult + 0.35 * dvp_m
        elif s == "REB":
            reb_rank_m = 1.0 + ((float(o_row["REB_RANK"]) - 15.5) / 14.5) * 0.055
            matchup_m = 0.50 * reb_rank_m + 0.50 * dvp_m
        elif s == "AST":
            ast_rank_m = 1.0 + ((float(o_row["AST_RANK"]) - 15.5) / 14.5) * 0.055
            matchup_m = 0.50 * ast_rank_m + 0.50 * dvp_m
        else:
            matchup_m = dvp_m

        stat_mults[s] = matchup_m * env_mult * rest_mult * loc_mult * stat_on_off[s]

    # Sample correlated latent game efficiency/rhythm factor
    game_rhythm = np.clip(rng.normal(1.0, 0.12, size=n_sims), 0.72, 1.32)

    sim_results = {}
    for s in core_stats:
        per_min_series = player_df[s] / np.maximum(player_df["MIN_NUM"], 1.0)
        ewma_rate = float(np.sum(per_min_series.values * weights))
        proj_rate = max(ewma_rate * stat_mults[s], 0.002)

        lam_vec = proj_rate * sim_minutes * game_rhythm
        if s in ("PTS", "REB", "AST", "FGA"):
            # Gamma-Poisson (Negative Binomial) overdispersion matching empirical variance
            emp_mean = max(float(player_df[s].mean()), 0.5)
            emp_var = max(float(player_df[s].var()), emp_mean * 1.15)
            disp_r = float(np.clip((emp_mean ** 2) / max(emp_var - emp_mean, 0.25), 3.5, 35.0))
            gamma_scale = rng.gamma(shape=disp_r, scale=1.0 / disp_r, size=n_sims)
            sim_results[s] = rng.poisson(np.maximum(lam_vec * gamma_scale, 0.001))
        else:
            sim_results[s] = rng.poisson(np.maximum(lam_vec, 0.001))

    sim_results["PRA"] = sim_results["PTS"] + sim_results["REB"] + sim_results["AST"]
    sim_results["RA"] = sim_results["REB"] + sim_results["AST"]

    target_key = STAT_KEY_MAP[stat_category]
    target_samples = sim_results[target_key].astype(float)

    sim_mean = float(np.mean(target_samples))
    sim_median = float(np.median(target_samples))
    sim_std = float(np.std(target_samples))
    p_over = float(np.mean(target_samples > benchmark_value) * 100.0)
    p_under = float(np.mean(target_samples < benchmark_value) * 100.0)
    p_push = float(np.mean(target_samples == benchmark_value) * 100.0)

    proj_usg = float(np.clip(0.55 * l10_usg + 0.45 * szn_usg + combined_usg_delta, 8.0, 45.0))

    summary_rows = []
    for label, key in [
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
    ]:
        arr = sim_results[key]
        summary_rows.append({
            "Stat": label,
            "Proj Mean": f"{np.mean(arr):.1f}",
            "Median": f"{np.median(arr):.1f}",
            "25th–75th Pct": f"{np.percentile(arr, 25):.0f} – {np.percentile(arr, 75):.0f}",
            "10th–90th Pct": f"{np.percentile(arr, 10):.0f} – {np.percentile(arr, 90):.0f}",
        })

    return {
        "target_samples": target_samples,
        "sim_mean": sim_mean,
        "sim_median": sim_median,
        "sim_std": sim_std,
        "p_over": p_over,
        "p_under": p_under,
        "p_push": p_push,
        "proj_minutes": proj_minutes,
        "detected_role": detected_role,
        "starter_rate": starter_rate * 100.0,
        "role_min_bump": role_min_bump,
        "days_rest": days_rest,
        "rest_label": rest_label,
        "rest_mult": rest_mult,
        "loc_str": loc_str,
        "loc_mult": loc_mult,
        "env_mult": env_mult,
        "expected_game_pace": expected_game_pace,
        "implied_team_pts": implied_team_pts,
        "fg3_share": fg3_share,
        "fg2_share": fg2_share,
        "perimeter_mult": perimeter_mult,
        "rim_mult": rim_mult,
        "shot_profile_pts_mult": shot_profile_pts_mult,
        "szn_usg": szn_usg,
        "l10_usg": l10_usg,
        "proj_usg": proj_usg,
        "szn_ts": szn_ts,
        "p_arch": p_arch,
        "o_row": o_row,
        "on_off_notes": on_off_notes,
        "impact_breakdown_rows": impact_breakdown_rows,
        "summary_df": pd.DataFrame(summary_rows),
    }


# ==========================================
# 2. SIDEBAR CONTROLS
# ==========================================
if st.sidebar.button("🔄 Refresh Live Injuries & Schedule", use_container_width=True):
    get_live_injuries_and_news.clear()
    get_upcoming_slate.clear()
    st.rerun()

reg_df, hist_df, ts_df, dvp_df = load_nba_data()
slate = get_upcoming_slate()
injuries_map, live_news, inj_updated_at = get_live_injuries_and_news()
st.sidebar.caption(f"🟢 Live Injury Feed Synced: {inj_updated_at}")

st.sidebar.header("⚙️ Simulation Controls")
player_list = sorted(reg_df["athlete_display_name"].unique())
default_idx = player_list.index("Amen Thompson") if "Amen Thompson" in player_list else 0
player_name = st.sidebar.selectbox("Select Player", player_list, index=default_idx)

stat_options = [
    "Points", "Rebounds", "Assists", "PRA", "Reb + Ast",
    "3-Pointers Made", "Turnovers", "Blocks", "Steals",
    "FG Attempted", "3PT Attempted",
]
stat_category = st.sidebar.selectbox("Stat Category", stat_options, index=3)
benchmark_value = st.sidebar.number_input("Benchmark Line", min_value=0.5, max_value=80.0, value=27.5, step=0.5)
chart_window = st.sidebar.selectbox("Game Log Window (L5–Season)", ["L5", "L10", "L20", "2026-27 Season", "H2H vs Opp"], index=3)

p_team = reg_df[reg_df["athlete_display_name"] == player_name]["team_abbreviation"].iloc[-1]
teammates = sorted(
    reg_df[(reg_df["team_abbreviation"] == p_team) & (reg_df["athlete_display_name"] != player_name)][
        "athlete_display_name"
    ].unique()
)

team_injuries = injuries_map.get(p_team, [])
auto_out_teammates = sorted([
    inj["name"]
    for inj in team_injuries
    if inj["name"] in teammates and any(k in inj["status"].lower() for k in ["out", "suspend", "inactive", "doubtful"])
])

out_sig = "_".join(auto_out_teammates)
injured_teammates = st.sidebar.multiselect(
    "Injured Teammates (OUT - Auto-Synced)",
    options=teammates,
    default=auto_out_teammates,
    key=f"inj_{p_team}_{player_name}_{out_sig}",
)

st.sidebar.subheader("Matchup Overrides")
lineup_role_override = st.sidebar.selectbox("Lineup Role", ["AUTO", "STARTER", "BENCH"])
opp_options = ["AUTO"] + sorted(ts_df["team_abbreviation"].unique())
override_opponent = st.sidebar.selectbox("Opponent", opp_options)
override_location = st.sidebar.selectbox("Location", ["AUTO", "HOME", "AWAY", "NEUTRAL"])
foul_trouble_risk = st.sidebar.selectbox("Foul Trouble Risk", ["Low", "Medium", "High"])
override_minutes = st.sidebar.number_input("Minutes Override (0 = Auto)", min_value=0.0, max_value=48.0, value=0.0, step=0.5)
override_spread = st.sidebar.number_input("Projected Margin Override (999 = Auto)", value=999.0, step=0.5)
override_total = st.sidebar.number_input("Projected Game Total Override (0 = Auto)", value=0.0, step=0.5)

# ==========================================
# 3. RUN LIVE SIMULATION
# ==========================================
player_df = reg_df[reg_df["athlete_display_name"] == player_name].sort_values("GAME_DT").copy()
player_full_hist = hist_df[hist_df["athlete_display_name"] == player_name].sort_values("GAME_DT").copy()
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
        "confirmed_starters": set(),
    },
)

o_clean = game_info["opp"] if override_opponent == "AUTO" else override_opponent
espn_abbr_map = {"SAS": "SA", "GSW": "GS", "NYK": "NY", "NOP": "NO", "UTA": "UTAH", "WAS": "WSH"}
o_clean = espn_abbr_map.get(o_clean, o_clean)

expected_margin = game_info["spread"] if override_spread == 999.0 else override_spread
expected_total = game_info["total"] if override_total == 0.0 else override_total
is_home_live = game_info["home"] if override_location == "AUTO" else (override_location == "HOME")

sim = run_player_simulation(
    player_df=player_df,
    player_full_hist=player_full_hist,
    reg_df=reg_df,
    ts_df=ts_df,
    dvp_df=dvp_df,
    p_team=p_team,
    o_clean=o_clean,
    expected_margin=expected_margin,
    expected_total=expected_total,
    is_home=is_home_live,
    location_mode=override_location,
    target_dt=game_info["game_date"],
    injured_teammates=injured_teammates,
    lineup_role_override=lineup_role_override,
    confirmed_starters=game_info.get("confirmed_starters", set()),
    foul_trouble_risk=foul_trouble_risk,
    override_minutes=override_minutes,
    stat_category=stat_category,
    benchmark_value=benchmark_value,
    n_sims=25000,
    seed=42,
)

# ==========================================
# PAGE 1: STATISTICS & PROJECTIONS
# ==========================================
if st.session_state.active_page == "stats":
    st.title(f"🏀 {player_name} ({p_team}) — Monte Carlo Engine")
    st.caption(
        f"Next Slate: **{game_info['matchup']}** ({game_info['date_label']}) • "
        f"Archetype: **{sim['p_arch']}** • Role: **{sim['detected_role']}** ({sim['starter_rate']:.0f}% Szn Starter) • "
        f"Rest: **{sim['rest_label']}** ({sim['rest_mult']:.3f}x)"
    )

    if sim["on_off_notes"]:
        st.info(f"🩺 **Active Injury Adjustments:** {', '.join(sim['on_off_notes'])}")

    # Core Projection KPIs
    lean_dir = "OVER" if sim["p_over"] >= sim["p_under"] else "UNDER"
    lean_prob = max(sim["p_over"], sim["p_under"])

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Projected Mean", f"{sim['sim_mean']:.1f}", f"{sim['sim_mean'] - benchmark_value:+.1f} vs Line")
    k2.metric(f"Lean: {lean_dir} {benchmark_value}", f"{lean_prob:.1f}%", f"Over {sim['p_over']:.1f}% / Under {sim['p_under']:.1f}%")
    k3.metric("Projected Minutes", f"{sim['proj_minutes']:.1f} min", f"{sim['role_min_bump']:+.1f} role bump")
    k4.metric("Shot-Profile Matchup", f"{sim['shot_profile_pts_mult']:.3f}x", f"3PA {sim['fg3_share']:.0f}% / 2PA {sim['fg2_share']:.0f}%")
    k5.metric("Projected USG% / TS%", f"{sim['proj_usg']:.1f}%", f"{sim['szn_ts']:.1f}% TS")

    # One-Click Live Projection Logger for Calibration Tracking
    log_col1, log_col2 = st.columns([3, 1])
    with log_col1:
        st.caption(
            f"Opponent **{o_clean}** Defensive Ranks — Overall DEF: **#{int(sim['o_row']['DEF_RANK'])}** | "
            f"3PT Allowed: **#{int(sim['o_row']['FG3_RANK'])}** ({sim['perimeter_mult']:.3f}x) | "
            f"Rim Protection (BLK/2PT%): **#{int(sim['o_row']['BLK_RANK'])} / #{int(sim['o_row']['FG2_PCT_RANK'])}** ({sim['rim_mult']:.3f}x)"
        )
    with log_col2:
        if st.button("📌 Log Projection for Calibration", use_container_width=True):
            st.session_state.projection_log.append({
                "Logged At": datetime.datetime.now(ZoneInfo("America/New_York")).strftime("%b %d %I:%M %p"),
                "Game Date": str(game_info["game_date"].date()),
                "Player": player_name,
                "Matchup": f"{p_team} vs {o_clean}",
                "Stat": stat_category,
                "Line": benchmark_value,
                "Proj Mean": round(sim["sim_mean"], 2),
                "P(Over)": round(sim["p_over"], 1),
                "Lean": f"{lean_dir} ({lean_prob:.1f}%)",
            })
            st.toast(f"Logged {player_name} {stat_category} ({lean_dir} {benchmark_value}) to Backtesting & Calibration!")

    # Monte Carlo Distribution Plot
    st.subheader(f"🎲 25,000-Trial Simulated Distribution — {stat_category} (Line: {benchmark_value})")
    vals, counts = np.unique(sim["target_samples"], return_counts=True)
    probs = (counts / len(sim["target_samples"])) * 100.0
    bar_colors = ["#34d399" if v > benchmark_value else ("#38bdf8" if v == benchmark_value else "#f43f5e") for v in vals]

    fig_mc = go.Figure()
    fig_mc.add_trace(
        go.Bar(
            x=vals,
            y=probs,
            marker_color=bar_colors,
            hovertemplate=f"{stat_category}: %{{x}}<br>Probability: %{{y:.2f}}%<extra></extra>",
        )
    )
    fig_mc.add_vline(
        x=benchmark_value,
        line_dash="dash",
        line_color="#38bdf8",
        line_width=2,
        annotation_text=f"Line: {benchmark_value}",
        annotation_font_color="#e2e8f0",
    )
    fig_mc.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=320,
        margin=dict(l=20, r=20, t=28, b=20),
        xaxis_title=stat_category,
        yaxis_title="Simulated Probability (%)",
        showlegend=False,
    )
    st.plotly_chart(fig_mc, use_container_width=True)

    # Full Multi-Stat Projection Matrix
    st.subheader("📋 Multi-Stat Simulation Matrix")
    render_hud_table(sim["summary_df"])

    # Historical Benchmark Log Section (Matching Screenshot)
    target_col = STAT_KEY_MAP[stat_category]
    if chart_window == "L5":
        log_df = player_df.tail(5).copy()
    elif chart_window == "L10":
        log_df = player_df.tail(10).copy()
    elif chart_window == "L20":
        log_df = player_df.tail(20).copy()
    elif chart_window == "H2H vs Opp":
        if "opponent_team_abbreviation" in player_df.columns:
            log_df = player_df[player_df["opponent_team_abbreviation"] == o_clean].copy()
        else:
            log_df = player_df.tail(10).copy()
        if log_df.empty:
            log_df = player_df.tail(10).copy()
    else:
        log_df = player_df.copy()

    st.subheader(f"🎯 Historical Benchmark Log — {chart_window} ({stat_category} vs {benchmark_value})")

    above_cnt = int((log_df[target_col] > benchmark_value).sum())
    below_cnt = int((log_df[target_col] < benchmark_value).sum())
    exact_cnt = int((log_df[target_col] == benchmark_value).sum())
    tot_gp = max(len(log_df), 1)
    above_rate = (above_cnt / tot_gp) * 100.0
    win_avg = float(log_df[target_col].mean()) if len(log_df) > 0 else 0.0
    win_min = float(log_df["MIN_NUM"].mean()) if len(log_df) > 0 else 0.0
    win_usg = float(log_df["USG_PCT"].mean()) if len(log_df) > 0 else 0.0

    h1, h2, h3, h4, h5 = st.columns(5)
    h1.metric(f"{chart_window} Above Rate", f"{above_rate:.1f}%", f"{above_cnt} of {len(log_df)} Games")
    h2.metric(f"{chart_window} Average", f"{win_avg:.1f}", f"{win_avg - benchmark_value:+.1f} vs Line")
    h3.metric("Above / Below", f"{above_cnt}A - {below_cnt}B", f"Exact: {exact_cnt}")
    h4.metric("Avg Minutes", f"{win_min:.1f} min")
    h5.metric("Avg USG%", f"{win_usg:.1f}%", f"{win_usg - sim['szn_usg']:+.1f}% vs Szn")

    opp_col = "opponent_team_abbreviation" if "opponent_team_abbreviation" in log_df.columns else "team_abbreviation"
    x_labels = [
        f"{dt.strftime('%m/%d')}<br>vs {opp}"
        for dt, opp in zip(log_df["GAME_DT"], log_df[opp_col])
    ]
    hist_colors = ["#10b981" if v > benchmark_value else "#f43f5e" for v in log_df[target_col]]

    fig_hist = go.Figure()
    fig_hist.add_trace(
        go.Bar(
            x=x_labels,
            y=log_df[target_col],
            marker_color=hist_colors,
            text=log_df[target_col].astype(int),
            textposition="outside",
            textfont=dict(color="#e2e8f0", size=11),
        )
    )
    fig_hist.add_hline(
        y=benchmark_value,
        line_dash="dot",
        line_color="#38bdf8",
        line_width=2,
        annotation_text=f"Line: {benchmark_value}",
        annotation_position="right",
        annotation_font_color="#e2e8f0",
    )
    fig_hist.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=360,
        margin=dict(l=20, r=40, t=30, b=30),
        yaxis=dict(range=[0, max(float(log_df[target_col].max()) * 1.22, benchmark_value * 1.25)]),
        showlegend=False,
    )
    st.plotly_chart(fig_hist, use_container_width=True)

    # Splits Summary Table (L5, L10, L20, 2026-27 Season, H2H)
    split_defs = [
        ("Last 5 Games (L5)", player_df.tail(5)),
        ("Last 10 Games (L10)", player_df.tail(10)),
        ("Last 20 Games (L20)", player_df.tail(20)),
        ("2026-27 Season", player_df),
    ]
    if "opponent_team_abbreviation" in player_df.columns:
        h2h_sub = player_df[player_df["opponent_team_abbreviation"] == o_clean]
        if not h2h_sub.empty:
            split_defs.append((f"vs {o_clean} (2026-27)", h2h_sub))

    split_rows = []
    for s_label, sub in split_defs:
        gp = len(sub)
        abv = int((sub[target_col] > benchmark_value).sum())
        blw = int((sub[target_col] < benchmark_value).sum())
        ex = int((sub[target_col] == benchmark_value).sum())
        pct = f"{(abv / max(gp, 1)) * 100.0:.1f}%"
        split_rows.append({
            "SPLIT": s_label,
            "GAMES": gp,
            "ABOVE": abv,
            "BELOW": blw,
            "EXACT": ex,
            "ABOVE %": pct,
        })
    render_hud_table(pd.DataFrame(split_rows))

    render_page_nav()


# ==========================================
# PAGE 2: LIVE NEWS & INJURY IMPACT
# ==========================================
elif st.session_state.active_page == "news":
    st.title(f"📰 Live News & Injury Impact — {p_team} vs {o_clean}")
    st.caption(f"Synced at {inj_updated_at} • Automatic Starter-Void & Usage Redistribution Diagnostics")

    if sim["impact_breakdown_rows"]:
        st.subheader(f"🩺 {player_name} On/Off Teammate Impact Breakdown")
        render_hud_table(pd.DataFrame(sim["impact_breakdown_rows"]))
    else:
        st.info(f"No active injured teammates selected for {p_team}. Select teammates in the sidebar to simulate on/off usage shifts.")

    col_t1, col_t2 = st.columns(2)
    with col_t1:
        st.subheader(f"🏥 {p_team} Injury Report")
        t_injs = injuries_map.get(p_team, [])
        if t_injs:
            render_hud_table(pd.DataFrame([
                {
                    "Player": x["name"],
                    "Status": x["status"],
                    "Injury": x["type"] or "—",
                    "Notes": x["comment"][:90],
                }
                for x in t_injs
            ]))
        else:
            st.success(f"No injuries listed for {p_team}.")

    with col_t2:
        st.subheader(f"🏥 {o_clean} (Opponent) Injury Report")
        o_injs = injuries_map.get(o_clean, [])
        if o_injs:
            render_hud_table(pd.DataFrame([
                {
                    "Player": x["name"],
                    "Status": x["status"],
                    "Injury": x["type"] or "—",
                    "Notes": x["comment"][:90],
                }
                for x in o_injs
            ]))
        else:
            st.success(f"No injuries listed for {o_clean}.")

    st.subheader("📡 Breaking NBA Wire & Rotation Alerts")
    relevant_news = [
        n for n in live_news
        if p_team in n["teams"] or o_clean in n["teams"] or player_name in n["athletes"]
    ]
    display_news = relevant_news if relevant_news else live_news[:12]
    for item in display_news[:12]:
        st.markdown(
            f"**{item['headline']}**  \n"
            f"<span style='color:#94a3b8; font-size:13px;'>{item['description']}</span>",
            unsafe_allow_html=True,
        )
        st.markdown("---")

    render_page_nav()


# ==========================================
# PAGE 3: BACKTESTING & CALIBRATION
# ==========================================
elif st.session_state.active_page == "backtest":
    st.title(f"🎯 Backtesting & Calibration — {player_name}")
    st.caption(
        "Strict Walk-Forward Out-of-Sample Engine: Every historical game N is predicted strictly using prior games (1 through N-1) with zero look-ahead bias."
    )

    bc1, bc2, bc3 = st.columns(3)
    with bc1:
        bt_games = st.slider("Walk-Forward Window (Completed 2026-27 Games)", min_value=5, max_value=30, value=15, step=1)
    with bc2:
        bt_line_mode = st.selectbox(
            "Historical Benchmark Line Mode",
            ["Current Sidebar Line", "Rolling L10 Pre-Game Mean (Rounded .5)"],
        )
    with bc3:
        bt_sims = st.selectbox("Simulations per Historical Game", [5000, 10000, 20000], index=1)

    target_col = STAT_KEY_MAP[stat_category]
    total_player_games = len(player_df)

    if total_player_games < 6:
        st.warning(f"{player_name} only has {total_player_games} completed 2026-27 games. At least 6 games are required for walk-forward backtesting.")
    else:
        eval_count = min(bt_games, total_player_games - 5)
        start_idx = total_player_games - eval_count
        bt_records = []

        with st.spinner(f"Running walk-forward backtest across {player_name}'s last {eval_count} games..."):
            for idx in range(start_idx, total_player_games):
                train_df = player_df.iloc[:idx].copy()
                test_row = player_df.iloc[idx]
                test_dt = test_row["GAME_DT"]
                train_full_hist = player_full_hist[player_full_hist["GAME_DT"] < test_dt].copy()
                train_reg_df = reg_df[reg_df["GAME_DT"] < test_dt].copy()

                opp_abbr = (
                    test_row["opponent_team_abbreviation"]
                    if "opponent_team_abbreviation" in test_row and pd.notna(test_row["opponent_team_abbreviation"])
                    else o_clean
                )
                if opp_abbr not in set(ts_df["team_abbreviation"]):
                    opp_abbr = o_clean

                is_home_hist = (
                    str(test_row.get("home_away", "home")).lower() == "home"
                    if "home_away" in test_row
                    else True
                )

                # Determine absent teammates in that historical game (who played >= 10 games for team)
                game_id_val = test_row["game_id"]
                active_in_game = set(
                    reg_df[(reg_df["game_id"] == game_id_val) & (reg_df["team_abbreviation"] == p_team)][
                        "athlete_display_name"
                    ]
                )
                core_tm = train_reg_df[train_reg_df["team_abbreviation"] == p_team]["athlete_display_name"].value_counts()
                regular_tm = set(core_tm[core_tm >= max(3, int(len(train_df) * 0.4))].index)
                hist_absent_tm = sorted(list(regular_tm - active_in_game - {player_name}))

                if bt_line_mode == "Current Sidebar Line":
                    hist_line = float(benchmark_value)
                else:
                    raw_roll = float(train_df[target_col].tail(10).mean())
                    hist_line = max(0.5, round(raw_roll * 2.0) / 2.0)

                actual_val = float(test_row[target_col])
                actual_min = float(test_row["MIN_NUM"])
                actual_starter = "STARTER" if int(test_row["IS_STARTER"]) == 1 else "BENCH"

                # Pass actual historical role when known so backtest tests calibration cleanly
                bt_sim = run_player_simulation(
                    player_df=train_df,
                    player_full_hist=train_full_hist,
                    reg_df=train_reg_df if not train_reg_df.empty else reg_df,
                    ts_df=ts_df,
                    dvp_df=dvp_df,
                    p_team=p_team,
                    o_clean=opp_abbr,
                    expected_margin=0.0,
                    expected_total=neutral_total,
                    is_home=is_home_hist,
                    location_mode="HOME" if is_home_hist else "AWAY",
                    target_dt=test_dt,
                    injured_teammates=hist_absent_tm,
                    lineup_role_override=actual_starter,
                    confirmed_starters=set(),
                    foul_trouble_risk="Low",
                    override_minutes=0.0,
                    stat_category=stat_category,
                    benchmark_value=hist_line,
                    n_sims=bt_sims,
                    seed=100 + idx,
                )

                # Exclude exact pushes from directional binary accuracy & Brier evaluation
                is_push = actual_val == hist_line
                actual_over = 1.0 if actual_val > hist_line else 0.0
                p_over_prob = bt_sim["p_over"] / 100.0
                pred_over = bt_sim["p_over"] >= bt_sim["p_under"]
                conf_pct = max(bt_sim["p_over"], bt_sim["p_under"])

                if is_push:
                    outcome_str = "PUSH"
                    correct_flag = None
                    brier_term = None
                else:
                    hit = (pred_over and actual_over == 1.0) or ((not pred_over) and actual_over == 0.0)
                    outcome_str = "✅ HIT" if hit else "❌ MISS"
                    correct_flag = 1.0 if hit else 0.0
                    # Normalize P(Over) excluding push mass for strict binary Brier score
                    denom = max((bt_sim["p_over"] + bt_sim["p_under"]) / 100.0, 0.01)
                    p_over_norm = np.clip(p_over_prob / denom, 0.0, 1.0)
                    brier_term = (p_over_norm - actual_over) ** 2

                bt_records.append({
                    "Date": test_dt.strftime("%Y-%m-%d"),
                    "Opp": opp_abbr,
                    "Role": actual_starter,
                    "Rest": bt_sim["rest_label"],
                    "Line": hist_line,
                    "Proj Mean": round(bt_sim["sim_mean"], 1),
                    "Actual": int(actual_val),
                    "Error": round(bt_sim["sim_mean"] - actual_val, 1),
                    "Abs Error": abs(bt_sim["sim_mean"] - actual_val),
                    "P(Over) %": round(bt_sim["p_over"], 1),
                    "Lean": f"{'OVER' if pred_over else 'UNDER'} ({conf_pct:.0f}%)",
                    "Conf": conf_pct,
                    "Actual Over": actual_over if not is_push else np.nan,
                    "P_Over_Norm": (p_over_prob / max((bt_sim["p_over"] + bt_sim["p_under"]) / 100.0, 0.01)) if not is_push else np.nan,
                    "Correct": correct_flag,
                    "Brier": brier_term,
                    "Result": outcome_str,
                    "Proj Min": round(bt_sim["proj_minutes"], 1),
                    "Act Min": round(actual_min, 1),
                })

        bt_df = pd.DataFrame(bt_records)
        non_push_df = bt_df.dropna(subset=["Correct"])

        dir_acc = float(non_push_df["Correct"].mean() * 100.0) if not non_push_df.empty else 0.0
        brier_score = float(non_push_df["Brier"].mean()) if not non_push_df.empty else 0.25
        mae_val = float(bt_df["Abs Error"].mean())
        min_mae_val = float(np.mean(np.abs(bt_df["Proj Min"] - bt_df["Act Min"])))

        high_conf_df = non_push_df[non_push_df["Conf"] >= 60.0]
        hc_acc = float(high_conf_df["Correct"].mean() * 100.0) if not high_conf_df.empty else 0.0
        hc_count = len(high_conf_df)

        brier_delta = "Strong (<0.21)" if brier_score < 0.21 else ("Calibrated (<0.25)" if brier_score < 0.25 else "Needs Tuning (>0.25)")

        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Directional Accuracy", f"{dir_acc:.1f}%", f"{int(non_push_df['Correct'].sum())}/{len(non_push_df)} Non-Push")
        m2.metric("Brier Score", f"{brier_score:.3f}", brier_delta)
        m3.metric(f"{stat_category} MAE", f"{mae_val:.2f}", f"Minutes MAE: {min_mae_val:.1f}m")
        m4.metric("60%+ Confidence Hit Rate", f"{hc_acc:.1f}%" if hc_count > 0 else "N/A", f"{hc_count} High-Conf Plays")
        m5.metric("Sample Size", f"{len(bt_df)} Games", f"{len(bt_df) - len(non_push_df)} Pushes")

        # Calibration Reliability Curve & Actual vs Projected Overlay
        g1, g2 = st.columns(2)
        with g1:
            st.subheader("📐 Calibration Reliability Curve")
            bins = [0.0, 0.25, 0.40, 0.50, 0.60, 0.75, 1.01]
            bin_labels = ["0–25%", "25–40%", "40–50%", "50–60%", "60–75%", "75–100%"]
            cal_df = non_push_df.copy()
            cal_df["Bucket"] = pd.cut(cal_df["P_Over_Norm"], bins=bins, labels=bin_labels, include_lowest=True)
            rel_grp = cal_df.groupby("Bucket", observed=True).agg(
                Pred_Mean=("P_Over_Norm", "mean"),
                Obs_Rate=("Actual Over", "mean"),
                Count=("Actual Over", "count"),
            ).reset_index()

            fig_cal = go.Figure()
            fig_cal.add_trace(
                go.Scatter(
                    x=[0, 100],
                    y=[0, 100],
                    mode="lines",
                    name="Perfect Calibration",
                    line=dict(dash="dash", color="#64748b", width=2),
                )
            )
            if not rel_grp.empty:
                fig_cal.add_trace(
                    go.Scatter(
                        x=rel_grp["Pred_Mean"] * 100.0,
                        y=rel_grp["Obs_Rate"] * 100.0,
                        mode="lines+markers+text",
                        name="Model Calibration",
                        text=[f"n={c}" for c in rel_grp["Count"]],
                        textposition="top center",
                        marker=dict(size=10, color="#38bdf8"),
                        line=dict(color="#34d399", width=3),
                    )
                )
            fig_cal.update_layout(
                template="plotly_dark",
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                height=330,
                margin=dict(l=20, r=20, t=25, b=20),
                xaxis_title="Predicted Over Probability (%)",
                yaxis_title="Observed Over Hit Rate (%)",
                xaxis=dict(range=[0, 100]),
                yaxis=dict(range=[0, 105]),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            )
            st.plotly_chart(fig_cal, use_container_width=True)

        with g2:
            st.subheader("📈 Projected Mean vs. Actual Output")
            fig_err = go.Figure()
            fig_err.add_trace(
                go.Scatter(
                    x=bt_df["Date"],
                    y=bt_df["Actual"],
                    mode="lines+markers",
                    name="Actual",
                    line=dict(color="#34d399", width=2.5),
                    marker=dict(size=7),
                )
            )
            fig_err.add_trace(
                go.Scatter(
                    x=bt_df["Date"],
                    y=bt_df["Proj Mean"],
                    mode="lines+markers",
                    name="Projected Mean",
                    line=dict(color="#38bdf8", width=2.5, dash="dot"),
                    marker=dict(size=7),
                )
            )
            fig_err.update_layout(
                template="plotly_dark",
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                height=330,
                margin=dict(l=20, r=20, t=25, b=20),
                xaxis_title="Game Date",
                yaxis_title=stat_category,
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            )
            st.plotly_chart(fig_err, use_container_width=True)

        st.subheader("🧾 Game-by-Game Walk-Forward Audit Log")
        display_bt = bt_df[
            ["Date", "Opp", "Role", "Rest", "Line", "Proj Mean", "Actual", "Error", "P(Over) %", "Lean", "Result"]
        ].iloc[::-1]
        render_hud_table(display_bt)

    # Session Live Projection Log Section
    st.subheader("📌 Session Live Projection Tracker")
    if st.session_state.projection_log:
        log_hist_df = pd.DataFrame(st.session_state.projection_log)
        render_hud_table(log_hist_df)
        csv_bytes = log_hist_df.to_csv(index=False).encode("utf-8")
        c_dl, c_clr = st.columns([1, 1])
        with c_dl:
            st.download_button(
                "⬇️ Download Logged Projections (CSV)",
                data=csv_bytes,
                file_name="nba_mc_projection_log.csv",
                mime="text/csv",
                use_container_width=True,
            )
        with c_clr:
            if st.button("🗑️ Clear Session Log", use_container_width=True):
                st.session_state.projection_log = []
                st.rerun()
    else:
        st.info("No live projections logged yet in this session. Use the **📌 Log Projection for Calibration** button on Page 1 to save pre-game predictions.")

    render_page_nav()
