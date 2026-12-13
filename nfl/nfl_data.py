import streamlit as st
import pandas as pd
import numpy as np

NFL_TEAM_BASELINES = {
    "ARI": {"name": "Arizona Cardinals", "off_epa": 0.02, "def_epa": 0.04, "pace": 62.5},
    "ATL": {"name": "Atlanta Falcons", "off_epa": 0.03, "def_epa": 0.02, "pace": 63.0},
    "BAL": {"name": "Baltimore Ravens", "off_epa": 0.14, "def_epa": -0.06, "pace": 64.2},
    "BUF": {"name": "Buffalo Bills", "off_epa": 0.13, "def_epa": -0.05, "pace": 63.8},
    "CAR": {"name": "Carolina Panthers", "off_epa": -0.09, "def_epa": 0.08, "pace": 61.5},
    "CHI": {"name": "Chicago Bears", "off_epa": -0.03, "def_epa": -0.02, "pace": 62.8},
    "CIN": {"name": "Cincinnati Bengals", "off_epa": 0.09, "def_epa": 0.03, "pace": 64.0},
    "CLE": {"name": "Cleveland Browns", "off_epa": -0.06, "def_epa": -0.05, "pace": 63.5},
    "DAL": {"name": "Dallas Cowboys", "off_epa": 0.04, "def_epa": 0.02, "pace": 64.5},
    "DEN": {"name": "Denver Broncos", "off_epa": 0.01, "def_epa": -0.07, "pace": 62.0},
    "DET": {"name": "Detroit Lions", "off_epa": 0.15, "def_epa": -0.04, "pace": 65.0},
    "GB":  {"name": "Green Bay Packers", "off_epa": 0.08, "def_epa": -0.03, "pace": 62.7},
    "HOU": {"name": "Houston Texans", "off_epa": 0.05, "def_epa": -0.05, "pace": 63.6},
    "IND": {"name": "Indianapolis Colts", "off_epa": 0.00, "def_epa": 0.02, "pace": 63.2},
    "JAX": {"name": "Jacksonville Jaguars", "off_epa": -0.02, "def_epa": 0.05, "pace": 62.4},
    "KC":  {"name": "Kansas City Chiefs", "off_epa": 0.11, "def_epa": -0.06, "pace": 64.1},
    "LV":  {"name": "Las Vegas Raiders", "off_epa": -0.07, "def_epa": 0.03, "pace": 61.8},
    "LAC": {"name": "Los Angeles Chargers", "off_epa": 0.04, "def_epa": -0.06, "pace": 61.9},
    "LAR": {"name": "Los Angeles Rams", "off_epa": 0.06, "def_epa": 0.01, "pace": 63.4},
    "MIA": {"name": "Miami Dolphins", "off_epa": 0.05, "def_epa": 0.00, "pace": 63.1},
    "MIN": {"name": "Minnesota Vikings", "off_epa": 0.07, "def_epa": -0.07, "pace": 63.3},
    "NE":  {"name": "New England Patriots", "off_epa": -0.08, "def_epa": 0.03, "pace": 61.2},
    "NO":  {"name": "New Orleans Saints", "off_epa": 0.01, "def_epa": 0.01, "pace": 62.9},
    "NYG": {"name": "New York Giants", "off_epa": -0.08, "def_epa": 0.02, "pace": 62.1},
    "NYJ": {"name": "New York Jets", "off_epa": -0.04, "def_epa": -0.04, "pace": 62.3},
    "PHI": {"name": "Philadelphia Eagles", "off_epa": 0.12, "def_epa": -0.07, "pace": 64.4},
    "PIT": {"name": "Pittsburgh Steelers", "off_epa": 0.02, "def_epa": -0.06, "pace": 62.2},
    "SF":  {"name": "San Francisco 49ers", "off_epa": 0.10, "def_epa": -0.04, "pace": 62.6},
    "SEA": {"name": "Seattle Seahawks", "off_epa": 0.03, "def_epa": -0.01, "pace": 63.7},
    "TB":  {"name": "Tampa Bay Buccaneers", "off_epa": 0.07, "def_epa": 0.02, "pace": 63.9},
    "TEN": {"name": "Tennessee Titans", "off_epa": -0.07, "def_epa": 0.00, "pace": 61.7},
    "WAS": {"name": "Washington Commanders", "off_epa": 0.11, "def_epa": 0.02, "pace": 64.3},
}

FALLBACK_PLAYERS = [
    {"player": "Josh Allen", "team": "BUF", "pos": "QB", "games": 13, "pass_yds": 258.0, "pass_tds": 1.9, "rush_yds": 36.0, "rec": 0.0, "rec_yds": 0.0, "tds": 0.55},
    {"player": "James Cook", "team": "BUF", "pos": "RB", "games": 13, "pass_yds": 0.0, "pass_tds": 0.0, "rush_yds": 74.5, "rec": 2.4, "rec_yds": 19.5, "tds": 0.85},
    {"player": "Khalil Shakir", "team": "BUF", "pos": "WR", "games": 13, "pass_yds": 0.0, "pass_tds": 0.0, "rush_yds": 1.0, "rec": 5.6, "rec_yds": 66.0, "tds": 0.35},
    {"player": "Patrick Mahomes", "team": "KC", "pos": "QB", "games": 13, "pass_yds": 252.0, "pass_tds": 1.8, "rush_yds": 22.0, "rec": 0.0, "rec_yds": 0.0, "tds": 0.15},
    {"player": "Travis Kelce", "team": "KC", "pos": "TE", "games": 13, "pass_yds": 0.0, "pass_tds": 0.0, "rush_yds": 0.0, "rec": 6.2, "rec_yds": 64.0, "tds": 0.40},
    {"player": "Xavier Worthy", "team": "KC", "pos": "WR", "games": 13, "pass_yds": 0.0, "pass_tds": 0.0, "rush_yds": 6.5, "rec": 4.2, "rec_yds": 54.0, "tds": 0.45},
    {"player": "Lamar Jackson", "team": "BAL", "pos": "QB", "games": 13, "pass_yds": 248.0, "pass_tds": 2.2, "rush_yds": 54.0, "rec": 0.0, "rec_yds": 0.0, "tds": 0.30},
    {"player": "Derrick Henry", "team": "BAL", "pos": "RB", "games": 13, "pass_yds": 0.0, "pass_tds": 0.0, "rush_yds": 102.0, "rec": 1.2, "rec_yds": 11.0, "tds": 1.05},
    {"player": "Zay Flowers", "team": "BAL", "pos": "WR", "games": 13, "pass_yds": 0.0, "pass_tds": 0.0, "rush_yds": 3.0, "rec": 5.4, "rec_yds": 72.0, "tds": 0.40},
    {"player": "Jared Goff", "team": "DET", "pos": "QB", "games": 13, "pass_yds": 265.0, "pass_tds": 2.0, "rush_yds": 4.0, "rec": 0.0, "rec_yds": 0.0, "tds": 0.05},
    {"player": "Jahmyr Gibbs", "team": "DET", "pos": "RB", "games": 13, "pass_yds": 0.0, "pass_tds": 0.0, "rush_yds": 78.0, "rec": 3.4, "rec_yds": 28.0, "tds": 0.95},
    {"player": "Amon-Ra St. Brown", "team": "DET", "pos": "WR", "games": 13, "pass_yds": 0.0, "pass_tds": 0.0, "rush_yds": 2.0, "rec": 7.6, "rec_yds": 84.0, "tds": 0.70},
    {"player": "Jalen Hurts", "team": "PHI", "pos": "QB", "games": 13, "pass_yds": 225.0, "pass_tds": 1.5, "rush_yds": 44.0, "rec": 0.0, "rec_yds": 0.0, "tds": 0.85},
    {"player": "Saquon Barkley", "team": "PHI", "pos": "RB", "games": 13, "pass_yds": 0.0, "pass_tds": 0.0, "rush_yds": 112.0, "rec": 2.3, "rec_yds": 21.0, "tds": 0.90},
    {"player": "A.J. Brown", "team": "PHI", "pos": "WR", "games": 13, "pass_yds": 0.0, "pass_tds": 0.0, "rush_yds": 0.0, "rec": 5.5, "rec_yds": 86.0, "tds": 0.55},
    {"player": "Joe Burrow", "team": "CIN", "pos": "QB", "games": 13, "pass_yds": 278.0, "pass_tds": 2.3, "rush_yds": 12.0, "rec": 0.0, "rec_yds": 0.0, "tds": 0.10},
    {"player": "Ja'Marr Chase", "team": "CIN", "pos": "WR", "games": 13, "pass_yds": 0.0, "pass_tds": 0.0, "rush_yds": 2.0, "rec": 7.5, "rec_yds": 98.0, "tds": 0.85},
    {"player": "Justin Jefferson", "team": "MIN", "pos": "WR", "games": 13, "pass_yds": 0.0, "pass_tds": 0.0, "rush_yds": 1.0, "rec": 6.8, "rec_yds": 94.0, "tds": 0.60},
    {"player": "CeeDee Lamb", "team": "DAL", "pos": "WR", "games": 13, "pass_yds": 0.0, "pass_tds": 0.0, "rush_yds": 4.0, "rec": 7.1, "rec_yds": 85.0, "tds": 0.50},
    {"player": "C.J. Stroud", "team": "HOU", "pos": "QB", "games": 13, "pass_yds": 254.0, "pass_tds": 1.7, "rush_yds": 16.0, "rec": 0.0, "rec_yds": 0.0, "tds": 0.10},
    {"player": "Nico Collins", "team": "HOU", "pos": "WR", "games": 13, "pass_yds": 0.0, "pass_tds": 0.0, "rush_yds": 0.0, "rec": 6.1, "rec_yds": 91.0, "tds": 0.60},
]


@st.cache_data(ttl=3600)
def load_nfl_team_metrics(season: int = 2026) -> pd.DataFrame:
    rows = [
        {"team": abbr, "name": info["name"], "off_epa": info["off_epa"], "def_epa": info["def_epa"], "pace": info["pace"]}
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
            games = pbp.groupby("posteam")["game_id"].nunique()
            plays = pbp.groupby("posteam")["epa"].count()
            pace = plays / games

            df = df.set_index("team")
            df["off_epa"] = off.combine_first(df["off_epa"])
            df["def_epa"] = deff.combine_first(df["def_epa"])
            df["pace"] = pace.combine_first(df["pace"])
            df = df.reset_index()
    except Exception:
        pass

    return df.sort_values("team").reset_index(drop=True)


@st.cache_data(ttl=3600)
def load_nfl_weekly_logs(season: int = 2026) -> pd.DataFrame:
    """Loads week-by-week player game logs for backtesting and per-game aggregation."""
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

    # Deterministic multi-week fallback game logs so backtest works even if offline
    rng = np.random.default_rng(101)
    teams = list(NFL_TEAM_BASELINES.keys())
    rows = []
    for p in FALLBACK_PLAYERS:
        for wk in range(1, 14):
            opp = teams[(wk * 3 + len(p["player"])) % len(teams)]
            rows.append({
                "player": p["player"],
                "pos": p["pos"],
                "team": p["team"],
                "opp": opp,
                "week": wk,
                "pass_yds": max(0.0, round(rng.normal(p["pass_yds"], max(15.0, p["pass_yds"] * 0.25)), 0)),
                "pass_tds": float(rng.poisson(max(0.0, p["pass_tds"]))),
                "rush_yds": max(0.0, round(rng.normal(p["rush_yds"], max(6.0, p["rush_yds"] * 0.38)), 0)),
                "rec": max(0.0, round(rng.normal(p["rec"], max(1.0, p["rec"] * 0.35)), 0)),
                "rec_yds": max(0.0, round(rng.normal(p["rec_yds"], max(10.0, p["rec_yds"] * 0.40)), 0)),
                "tds": float(rng.poisson(max(0.0, p["tds"]))),
            })
    return pd.DataFrame(rows)


@st.cache_data(ttl=3600)
def load_nfl_player_metrics(season: int = 2026) -> pd.DataFrame:
    logs = load_nfl_weekly_logs(season=season)
    grouped = (
        logs.groupby(["player", "pos"], as_index=False)
        .agg(
            team=("team", "last"),
            games=("week", "count"),
            pass_yds=("pass_yds", "mean"),
            pass_tds=("pass_tds", "mean"),
            rush_yds=("rush_yds", "mean"),
            rec=("rec", "mean"),
            rec_yds=("rec_yds", "mean"),
            tds=("tds", "mean"),
        )
    )
    grouped = grouped[grouped["games"] >= 2].sort_values(
        ["team", "pos", "pass_yds", "rec_yds", "rush_yds"],
        ascending=[True, True, False, False, False],
    )
    return grouped.reset_index(drop=True)
