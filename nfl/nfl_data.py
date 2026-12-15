import os
import requests
import streamlit as st
import pandas as pd
import numpy as np

NFL_TEAM_BASELINES = {
    "ARI": {"name": "Arizona Cardinals", "off_epa": 0.02, "def_epa": 0.04, "pass_def": 0.05, "rush_def": 0.02, "pace": 62.5},
    "ATL": {"name": "Atlanta Falcons", "off_epa": 0.03, "def_epa": 0.02, "pass_def": 0.04, "rush_def": -0.01, "pace": 63.0},
    "BAL": {"name": "Baltimore Ravens", "off_epa": 0.14, "def_epa": -0.06, "pass_def": 0.01, "rush_def": -0.14, "pace": 64.2},
    "BUF": {"name": "Buffalo Bills", "off_epa": 0.13, "def_epa": -0.05, "pass_def": -0.06, "rush_def": -0.03, "pace": 63.8},
    "CAR": {"name": "Carolina Panthers", "off_epa": -0.09, "def_epa": 0.08, "pass_def": 0.07, "rush_def": 0.09, "pace": 61.5},
    "CHI": {"name": "Chicago Bears", "off_epa": -0.03, "def_epa": -0.02, "pass_def": -0.05, "rush_def": 0.03, "pace": 62.8},
    "CIN": {"name": "Cincinnati Bengals", "off_epa": 0.09, "def_epa": 0.03, "pass_def": 0.05, "rush_def": 0.01, "pace": 64.0},
    "CLE": {"name": "Cleveland Browns", "off_epa": -0.06, "def_epa": -0.05, "pass_def": -0.06, "rush_def": -0.04, "pace": 63.5},
    "DAL": {"name": "Dallas Cowboys", "off_epa": 0.04, "def_epa": 0.02, "pass_def": -0.01, "rush_def": 0.06, "pace": 64.5},
    "DEN": {"name": "Denver Broncos", "off_epa": 0.01, "def_epa": -0.07, "pass_def": -0.09, "rush_def": -0.04, "pace": 62.0},
    "DET": {"name": "Detroit Lions", "off_epa": 0.15, "def_epa": -0.04, "pass_def": -0.03, "rush_def": -0.06, "pace": 65.0},
    "GB":  {"name": "Green Bay Packers", "off_epa": 0.08, "def_epa": -0.03, "pass_def": -0.04, "rush_def": -0.02, "pace": 62.7},
    "HOU": {"name": "Houston Texans", "off_epa": 0.05, "def_epa": -0.05, "pass_def": -0.07, "rush_def": -0.03, "pace": 63.6},
    "IND": {"name": "Indianapolis Colts", "off_epa": 0.00, "def_epa": 0.02, "pass_def": 0.03, "rush_def": 0.01, "pace": 63.2},
    "JAX": {"name": "Jacksonville Jaguars", "off_epa": -0.02, "def_epa": 0.05, "pass_def": 0.08, "rush_def": 0.01, "pace": 62.4},
    "KC":  {"name": "Kansas City Chiefs", "off_epa": 0.11, "def_epa": -0.06, "pass_def": -0.05, "rush_def": -0.08, "pace": 64.1},
    "LV":  {"name": "Las Vegas Raiders", "off_epa": -0.07, "def_epa": 0.03, "pass_def": 0.04, "rush_def": 0.02, "pace": 61.8},
    "LAC": {"name": "Los Angeles Chargers", "off_epa": 0.04, "def_epa": -0.06, "pass_def": -0.07, "rush_def": -0.04, "pace": 61.9},
    "LAR": {"name": "Los Angeles Rams", "off_epa": 0.06, "def_epa": 0.01, "pass_def": 0.02, "rush_def": 0.00, "pace": 63.4},
    "MIA": {"name": "Miami Dolphins", "off_epa": 0.05, "def_epa": 0.00, "pass_def": 0.01, "rush_def": -0.01, "pace": 63.1},
    "MIN": {"name": "Minnesota Vikings", "off_epa": 0.07, "def_epa": -0.07, "pass_def": -0.06, "rush_def": -0.09, "pace": 63.3},
    "NE":  {"name": "New England Patriots", "off_epa": -0.08, "def_epa": 0.03, "pass_def": 0.04, "rush_def": 0.02, "pace": 61.2},
    "NO":  {"name": "New Orleans Saints", "off_epa": 0.01, "def_epa": 0.01, "pass_def": 0.00, "rush_def": 0.03, "pace": 62.9},
    "NYG": {"name": "New York Giants", "off_epa": -0.08, "def_epa": 0.02, "pass_def": 0.01, "rush_def": 0.04, "pace": 62.1},
    "NYJ": {"name": "New York Jets", "off_epa": -0.04, "def_epa": -0.04, "pass_def": -0.07, "rush_def": 0.00, "pace": 62.3},
    "PHI": {"name": "Philadelphia Eagles", "off_epa": 0.12, "def_epa": -0.07, "pass_def": -0.08, "rush_def": -0.05, "pace": 64.4},
    "PIT": {"name": "Pittsburgh Steelers", "off_epa": 0.02, "def_epa": -0.06, "pass_def": -0.05, "rush_def": -0.07, "pace": 62.2},
    "SF":  {"name": "San Francisco 49ers", "off_epa": 0.10, "def_epa": -0.04, "pass_def": -0.05, "rush_def": -0.03, "pace": 62.6},
    "SEA": {"name": "Seattle Seahawks", "off_epa": 0.03, "def_epa": -0.01, "pass_def": -0.02, "rush_def": 0.01, "pace": 63.7},
    "TB":  {"name": "Tampa Bay Buccaneers", "off_epa": 0.07, "def_epa": 0.02, "pass_def": 0.05, "rush_def": -0.02, "pace": 63.9},
    "TEN": {"name": "Tennessee Titans", "off_epa": -0.07, "def_epa": 0.00, "pass_def": -0.01, "rush_def": 0.01, "pace": 61.7},
    "WAS": {"name": "Washington Commanders", "off_epa": 0.11, "def_epa": 0.02, "pass_def": 0.00, "rush_def": 0.05, "pace": 64.3},
}


@st.cache_data(ttl=900)
def load_nfl_team_metrics(season: int = 2026) -> pd.DataFrame:
    rows = [
        {
            "team": abbr,
            "name": info["name"],
            "off_epa": info["off_epa"],
            "def_epa": info["def_epa"],
            "pass_def_epa": info["pass_def"],
            "rush_def_epa": info["rush_def"],
            "pace": info["pace"],
        }
        for abbr, info in NFL_TEAM_BASELINES.items()
    ]
    df = pd.DataFrame(rows)

    try:
        import nflreadpy as nfl
        pbp = nfl.load_pbp([season]).to_pandas()
        pbp = pbp[pbp["play_type"].isin(["pass", "run"]) & pbp["epa"].notna()]
        if not pbp.empty:
            off = pbp.groupby("posteam")["epa"].mean()
            deff = pbp.groupby("defteam")["epa"].mean()
            pass_def = pbp[pbp["play_type"] == "pass"].groupby("defteam")["epa"].mean()
            rush_def = pbp[pbp["play_type"] == "run"].groupby("defteam")["epa"].mean()
            games = pbp.groupby("posteam")["game_id"].nunique()
            plays = pbp.groupby("posteam")["epa"].count()
            pace = plays / games

            df = df.set_index("team")
            df["off_epa"] = off.combine_first(df["off_epa"])
            df["def_epa"] = deff.combine_first(df["def_epa"])
            df["pass_def_epa"] = pass_def.combine_first(df["pass_def_epa"])
            df["rush_def_epa"] = rush_def.combine_first(df["rush_def_epa"])
            df["pace"] = pace.combine_first(df["pace"])
            df = df.reset_index()
    except Exception:
        pass

    return df.sort_values("team").reset_index(drop=True)


@st.cache_data(ttl=900)
def load_nfl_active_rosters(season: int = 2026) -> pd.DataFrame:
    """Fetches current active NFL rosters so traded/cut players match their live team."""
    try:
        import nflreadpy as nfl
        ros = nfl.load_rosters([season]).to_pandas()
        if not ros.empty:
            name_col = "full_name" if "full_name" in ros.columns else "player_name"
            status_col = "status" if "status" in ros.columns else None
            out = pd.DataFrame({
                "player": ros[name_col].astype(str).str.strip(),
                "team": ros["team"].astype(str).str.strip(),
                "pos": ros["position"].astype(str).str.strip(),
                "roster_status": ros[status_col].fillna("ACT") if status_col else "ACT",
            })
            # Keep active roster players only
            out = out[out["roster_status"].isin(["ACT", "Active", "RES"])].drop_duplicates(subset=["player"])
            return out.reset_index(drop=True)
    except Exception:
        pass
    return pd.DataFrame(columns=["player", "team", "pos", "roster_status"])


@st.cache_data(ttl=900)
def load_nfl_slate_context(season: int = 2026) -> pd.DataFrame:
    try:
        import nflreadpy as nfl
        sched = nfl.load_schedules([season]).to_pandas()
        if not sched.empty and "away_team" in sched.columns and "home_team" in sched.columns:
            if "result" in sched.columns:
                upcoming = sched[sched["result"].isna()]
                target_week = int(upcoming["week"].min()) if not upcoming.empty else int(sched["week"].max())
            else:
                target_week = int(sched["week"].max())
            wk = sched[sched["week"] == target_week].copy()
            if not wk.empty:
                return pd.DataFrame({
                    "week": target_week,
                    "away": wk["away_team"],
                    "home": wk["home_team"],
                    "spread_home": wk.get("spread_line", pd.Series(0.0, index=wk.index)).fillna(0.0),
                    "total": wk.get("total_line", pd.Series(45.5, index=wk.index)).fillna(45.5),
                    "roof": wk.get("roof", pd.Series("outdoors", index=wk.index)).fillna("outdoors"),
                    "wind": wk.get("wind", pd.Series(6.0, index=wk.index)).fillna(6.0),
                    "temp": wk.get("temp", pd.Series(55.0, index=wk.index)).fillna(55.0),
                }).reset_index(drop=True)
    except Exception:
        pass
    return pd.DataFrame(columns=["week", "away", "home", "spread_home", "total", "roof", "wind", "temp"])


@st.cache_data(ttl=900)
def load_nfl_injury_report(season: int = 2026) -> pd.DataFrame:
    try:
        import nflreadpy as nfl
        inj = nfl.load_injuries([season]).to_pandas()
        if not inj.empty:
            latest_wk = int(inj["week"].max())
            wk_inj = inj[inj["week"] == latest_wk].copy()
            name_col = "full_name" if "full_name" in wk_inj.columns else "player_name"
            status_col = "report_status" if "report_status" in wk_inj.columns else "game_status"
            return pd.DataFrame({
                "player": wk_inj[name_col],
                "team": wk_inj["team"],
                "pos": wk_inj["position"],
                "status": wk_inj[status_col].fillna("Active"),
            }).drop_duplicates(subset=["player", "team"]).reset_index(drop=True)
    except Exception:
        pass
    return pd.DataFrame(columns=["player", "team", "pos", "status"])


@st.cache_data(ttl=900)
def load_nfl_weekly_logs(season: int = 2026) -> pd.DataFrame:
    try:
        import nflreadpy as nfl
        stats = nfl.load_player_stats([season], summary_level="week").to_pandas()
        stats = stats[stats["position"].isin(["QB", "RB", "WR", "TE"])].copy()
        if not stats.empty:
            team_col = "recent_team" if "recent_team" in stats.columns else "team"
            opp_col = "opponent_team" if "opponent_team" in stats.columns else None
            for col in ["passing_yards", "passing_tds", "rushing_yards", "receptions", "receiving_yards", "rushing_tds", "receiving_tds"]:
                if col not in stats.columns:
                    stats[col] = 0.0
                stats[col] = stats[col].fillna(0.0)

            out = pd.DataFrame({
                "player": stats["player_display_name"],
                "pos": stats["position"],
                "team": stats[team_col],
                "opp": stats[opp_col] if opp_col else "AVG",
                "week": stats["week"].astype(int),
                "pass_yds": stats["passing_yards"],
                "pass_tds": stats["passing_tds"],
                "rush_yds": stats["rushing_yards"],
                "rec": stats["receptions"],
                "rec_yds": stats["receiving_yards"],
                "tds": stats["rushing_tds"] + stats["receiving_tds"],
            })
            return out.sort_values(["player", "week"]).reset_index(drop=True)
    except Exception:
        pass
    return pd.DataFrame()


@st.cache_data(ttl=900)
def load_nfl_player_metrics(season: int = 2026) -> pd.DataFrame:
    logs = load_nfl_weekly_logs(season=season)
    if logs.empty:
        return pd.DataFrame()

    # Use recent active weeks (max_week - 3) so benched QBs from Week 1 don't appear as current starters
    max_wk = int(logs["week"].max())
    recent_active_players = set(logs[logs["week"] >= max(1, max_wk - 3)]["player"].unique())

    grouped = (
        logs.groupby(["player", "pos"], as_index=False)
        .agg(
            team=("team", "last"),
            games=("week", "count"),
            last_week=("week", "max"),
            pass_yds=("pass_yds", "mean"),
            pass_tds=("pass_tds", "mean"),
            rush_yds=("rush_yds", "mean"),
            rec=("rec", "mean"),
            rec_yds=("rec_yds", "mean"),
            tds=("tds", "mean"),
        )
    )

    # Sync team with live active roster if available
    rosters = load_nfl_active_rosters(season=season)
    if not rosters.empty:
        roster_map = rosters.set_index("player")["team"].to_dict()
        grouped["team"] = grouped["player"].map(roster_map).fillna(grouped["team"])
        grouped = grouped[grouped["player"].isin(roster_map.keys())]

    grouped = grouped[(grouped["games"] >= 2) & (grouped["player"].isin(recent_active_players))]
    return grouped.sort_values(
        ["team", "pos", "pass_yds", "rec_yds", "rush_yds"],
        ascending=[True, True, False, False, False],
    ).reset_index(drop=True)


@st.cache_data(ttl=900)
def load_espn_nfl_live_injuries() -> pd.DataFrame:
    """Fetches real-time NFL injury designations from ESPN's keyless public endpoint."""
    rows = []
    try:
        resp = requests.get(
            "https://site.api.espn.com/apis/site/v2/sports/football/nfl/injuries",
            timeout=8,
        )
        if resp.status_code == 200:
            data = resp.json()
            for team_entry in data.get("injuries", []):
                team_abbr = str(team_entry.get("team", {}).get("abbreviation", "")).upper()
                for item in team_entry.get("injuries", []):
                    athlete = item.get("athlete", {})
                    pname = str(athlete.get("displayName", "")).strip()
                    pos = str(athlete.get("position", {}).get("abbreviation", "")).strip()
                    status = str(item.get("status", "Active")).strip()
                    if pname and team_abbr:
                        rows.append({
                            "player": pname,
                            "team": team_abbr,
                            "pos": pos,
                            "status": status,
                        })
    except Exception:
        pass
    if rows:
        return pd.DataFrame(rows).drop_duplicates(subset=["player", "team"]).reset_index(drop=True)
    return pd.DataFrame(columns=["player", "team", "pos", "status"])


@st.cache_data(ttl=900)
def load_auto_baseline_lines(season: int = 2026) -> dict[tuple[str, str], float]:
    """
    Generates keyless baseline benchmark lines (rounded to 0.5) directly from
    each player's rolling/season averages—identical to the NBA auto-line logic.
    Returns {(player_name_lower, short_stat): baseline_line}.
    """
    metrics = load_nfl_player_metrics(season=season)
    if metrics.empty:
        return {}

    stat_map = {
        "pass_yds": "PASS YDS",
        "pass_tds": "PASS TDS",
        "rush_yds": "RUSH YDS",
        "rec_yds": "REC YDS",
        "rec": "REC",
    }
    baselines: dict[tuple[str, str], float] = {}

    for _, row in metrics.iterrows():
        pname = str(row["player"]).strip().lower()
        for col, short_stat in stat_map.items():
            val = float(row.get(col, 0.0))
            if val >= 0.5:
                baselines[(pname, short_stat)] = max(0.5, round(val * 2.0) / 2.0)

        rush_rec = float(row.get("rush_yds", 0.0)) + float(row.get("rec_yds", 0.0))
        if rush_rec >= 5.0:
            baselines[(pname, "RUSH+REC")] = max(0.5, round(rush_rec * 2.0) / 2.0)

    return baselines
