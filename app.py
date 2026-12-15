# =============================================================================
# NBA MONTE CARLO ENGINE — Combined single-file app
# Unified sim for Stats + Top Picks + time-safe backtest + EV helpers
# Paste this entire file as your Streamlit entrypoint (e.g. streamlit_app.py)
# =============================================================================

from __future__ import annotations

import os
import re
import datetime
from zoneinfo import ZoneInfo
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st
from scipy.stats import norm, nbinom

# =============================================================================
# UNIFIED ENGINE (same math on every page)
# =============================================================================

CORE_STATS = ["PTS", "REB", "AST", "FG3M", "TOV", "BLK", "STL", "FGA", "FG3A"]

STAT_CODE_MAP = {
    "Points": "PTS", "Rebounds": "REB", "Assists": "AST", "PRA": "PRA",
    "Reb + Ast": "RA", "3-Pointers Made": "3PM", "Turnovers": "TOV",
    "Blocks": "BLK", "Steals": "STL", "FG Attempted": "FGA",
    "3PT Attempted": "3PA", "Fantasy Score": "FPTS",
}

FPTS_WEIGHTS = {"PTS": 1.0, "REB": 1.2, "AST": 1.5, "BLK": 3.0, "STL": 3.0, "TOV": -1.0}

CTX_POWER = {
    "PTS": 0.75, "REB": 0.45, "AST": 0.65, "FG3M": 0.75, "TOV": 0.55,
    "BLK": 0.35, "STL": 0.50, "FGA": 0.70, "FG3A": 0.70,
}

ESPN_ABBR_MAP = {"SAS": "SA", "GSW": "GS", "NYK": "NY", "NOP": "NO", "UTA": "UTAH", "WAS": "WSH"}
EB_K = 12
EWMA_SPAN = 12
DEFAULT_N_SIMS = 15000
FALLBACK_PROB_SHRINK = 0.55


def normalize_player_key(raw_name: str) -> str:
    s = str(raw_name).strip().lower()
    s = re.sub(r"[.'\-]", "", s)
    s = re.sub(r"\s+(jr|sr|ii|iii|iv)$", "", s)
    return re.sub(r"\s+", " ", s).strip()


def normalize_team(abbr: str) -> str:
    return ESPN_ABBR_MAP.get(str(abbr).strip().upper(), str(abbr).strip().upper())


def american_to_implied_prob(american: float) -> float:
    if american is None or (isinstance(american, float) and np.isnan(american)):
        return np.nan
    a = float(american)
    if a < 0:
        return (-a) / (-a + 100.0)
    return 100.0 / (a + 100.0)


def expected_value_per_unit(win_prob: float, american: float) -> float:
    if american is None or np.isnan(american) or win_prob is None:
        return np.nan
    a = float(american)
    p = float(win_prob)
    profit_if_win = (100.0 / (-a)) if a < 0 else (a / 100.0)
    return p * profit_if_win - (1.0 - p) * 1.0


@dataclass
class ProbabilityCalibrator:
    bins: list = field(default_factory=lambda: [0.0, 0.45, 0.50, 0.55, 0.60, 0.65, 0.72, 1.0])
    bin_means_pred: list = field(default_factory=list)
    bin_means_actual: list = field(default_factory=list)
    fitted: bool = False
    shrink: float = FALLBACK_PROB_SHRINK

    def fit(self, raw_probs, actuals, min_bin: int = 8):
        raw = np.asarray(raw_probs, dtype=float)
        y = np.asarray(actuals, dtype=float)
        mask = np.isfinite(raw) & np.isfinite(y)
        raw, y = raw[mask], y[mask]
        pred_means, act_means = [], []
        for lo, hi in zip(self.bins[:-1], self.bins[1:]):
            m = (raw >= lo) & (raw < hi) if hi < 1.0 else (raw >= lo) & (raw <= hi)
            if m.sum() >= min_bin:
                pred_means.append(float(raw[m].mean()))
                act_means.append(float(y[m].mean()))
        if len(pred_means) >= 2:
            self.bin_means_pred = pred_means
            self.bin_means_actual = act_means
            self.fitted = True
        return self

    def transform(self, raw_prob: float) -> float:
        p = float(np.clip(raw_prob, 0.0, 1.0))
        if not self.fitted:
            return 0.5 + self.shrink * (p - 0.5)
        return float(np.clip(np.interp(p, self.bin_means_pred, self.bin_means_actual), 0.02, 0.98))


def build_team_stats(reg: pd.DataFrame, as_of: Optional[pd.Timestamp] = None) -> pd.DataFrame:
    df = reg if as_of is None else reg[reg["GAME_DT"] < as_of]
    if df.empty:
        return pd.DataFrame()
    tg = df.groupby(["game_id", "team_abbreviation"], as_index=False).agg(
        PTS=("PTS", "sum"), REB=("REB", "sum"), AST=("AST", "sum"), FG3M=("FG3M", "sum"),
        FGA=("FGA", "sum"), FTA=("FTA", "sum"), OREB=("OREB", "sum"), TOV=("TOV", "sum"),
        BLK=("BLK", "sum"), STL=("STL", "sum"), FG3A=("FG3A", "sum"),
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
    for col, src in [("REB_100", "REB"), ("AST_100", "AST"), ("FG3_100", "FG3M"),
                     ("TOV_100", "TOV"), ("BLK_100", "BLK"), ("STL_100", "STL"),
                     ("FGA_100", "FGA"), ("FG3A_100", "FG3A")]:
        oa[col] = oa[src] * pf
    ts = oa.groupby("team_abbreviation_x", as_index=False).agg(
        PACE=("GAME_PACE", "mean"), TEAM_PPG=("PTS_x", "mean"), DEF_RTG=("DEF_RTG", "mean"),
        REB_100=("REB_100", "mean"), AST_100=("AST_100", "mean"), FG3_100=("FG3_100", "mean"),
        TOV_100=("TOV_100", "mean"), BLK_100=("BLK_100", "mean"), STL_100=("STL_100", "mean"),
        FGA_100=("FGA_100", "mean"), FG3A_100=("FG3A_100", "mean"),
    ).rename(columns={"team_abbreviation_x": "team_abbreviation"})
    for col, r_col in [("DEF_RTG", "DEF_RANK"), ("REB_100", "REB_RANK"), ("AST_100", "AST_RANK"),
                       ("FG3_100", "FG3_RANK"), ("TOV_100", "TOV_RANK"), ("BLK_100", "BLK_RANK"),
                       ("STL_100", "STL_RANK"), ("FGA_100", "FGA_RANK"), ("FG3A_100", "FG3A_RANK")]:
        ts[r_col] = ts[col].rank(ascending=True)
    return ts


def build_dvp(reg: pd.DataFrame, as_of: Optional[pd.Timestamp] = None) -> pd.DataFrame:
    df = reg if as_of is None else reg[reg["GAME_DT"] < as_of]
    if df.empty or "ARCHETYPE" not in df.columns:
        return pd.DataFrame()
    game_teams = df[["game_id", "team_abbreviation"]].drop_duplicates()
    opp = game_teams.merge(game_teams, on="game_id")
    opp = opp[opp["team_abbreviation_x"] != opp["team_abbreviation_y"]].rename(
        columns={"team_abbreviation_x": "OPP_TEAM", "team_abbreviation_y": "team_abbreviation"}
    )
    base = df.merge(opp, on=["game_id", "team_abbreviation"], how="inner")
    for s in CORE_STATS:
        base[f"{s}_PM"] = base[s] / np.maximum(base["MIN_NUM"], 1.0)
    dvp_team = base.groupby(["OPP_TEAM", "ARCHETYPE"], as_index=False).agg(
        **{f"{s}_PM": (f"{s}_PM", "mean") for s in CORE_STATS}
    )
    dvp_lg = base.groupby("ARCHETYPE", as_index=False).agg(
        **{f"LG_{s}": (f"{s}_PM", "mean") for s in CORE_STATS}
    )
    dvp = dvp_team.merge(dvp_lg, on="ARCHETYPE")
    for s in CORE_STATS:
        dvp[f"{s}_DVP_MULT"] = np.clip(dvp[f"{s}_PM"] / np.maximum(dvp[f"LG_{s}"], 0.005), 0.90, 1.12)
    return dvp


@dataclass
class SimResult:
    player_name: str
    team: str
    opp: str
    arch: str
    loc: str
    matchup: str
    date_label: str
    gp: int
    proj_min: float
    ewma_min: float
    min_delta: float
    proj_usg: float
    usg_delta: float
    expected_pace: float
    implied_team_pts: float
    is_b2b: bool
    expected_margin: float
    o_row: dict
    dvp_m: dict
    on_off_notes: list
    restriction_flag: bool
    player_df: pd.DataFrame
    sims_by_code: dict
    proj_rates: dict
    blend_weight_espn: float = 0.0

    def mean(self, code: str) -> float:
        return float(np.mean(self.sims_by_code[code]))

    def raw_over_prob(self, code: str, line: float) -> float:
        sims = self.sims_by_code[code]
        non_push = sims != line
        if non_push.mean() < 1e-9:
            return 0.5
        return float(np.mean(sims[non_push] > line))

    def calibrated_side(self, code: str, line: float, calibrator: Optional[ProbabilityCalibrator] = None) -> dict:
        raw_over = self.raw_over_prob(code, line)
        cal = calibrator or ProbabilityCalibrator()
        p_over = cal.transform(raw_over)
        p_under = 1.0 - p_over
        direction = "OVER" if p_over >= p_under else "UNDER"
        return {
            "direction": direction,
            "raw_over": raw_over,
            "p_over": p_over,
            "p_under": p_under,
            "win_prob": max(p_over, p_under),
            "proj_mean": self.mean(code),
            "edge_pts": self.mean(code) - line,
        }


def run_player_mc(
    player_name: str,
    reg_df: pd.DataFrame,
    hist_df: pd.DataFrame,
    slate: dict,
    injuries_map: dict,
    ts_df: Optional[pd.DataFrame] = None,
    dvp_df: Optional[pd.DataFrame] = None,
    as_of: Optional[pd.Timestamp] = None,
    n_sims: int = DEFAULT_N_SIMS,
    seed: int = 42,
    override_opponent: Optional[str] = None,
    override_location: Optional[str] = None,
    override_minutes: float = 0.0,
    override_spread: Optional[float] = None,
    override_total: Optional[float] = None,
    foul_trouble_risk: str = "Low",
    injured_teammates: Optional[list] = None,
    espn_proj: Optional[dict] = None,
    espn_blend: float = 0.25,
) -> Optional[SimResult]:
    hist_all = hist_df[hist_df["athlete_display_name"] == player_name].sort_values("GAME_DT")
    if as_of is not None:
        hist_all = hist_all[hist_all["GAME_DT"] < as_of]
        reg_p = reg_df[(reg_df["athlete_display_name"] == player_name) & (reg_df["GAME_DT"] < as_of)].sort_values("GAME_DT")
    else:
        reg_p = reg_df[reg_df["athlete_display_name"] == player_name].sort_values("GAME_DT")
    if len(reg_p) < 5:
        return None

    p_team = reg_p["team_abbreviation"].iloc[-1]
    p_arch = reg_p["ARCHETYPE"].iloc[-1] if "ARCHETYPE" in reg_p.columns else "WING"

    if p_team not in slate and override_opponent is None:
        return None
    game_info = slate.get(p_team, {
        "opp": override_opponent or "ORL", "spread": 0.0, "total": 224.0, "home": True,
        "date_label": "TBD", "game_date": pd.Timestamp.now().normalize(),
        "matchup": f"{p_team} vs TBD",
    })
    o_clean = normalize_team(override_opponent or game_info["opp"])
    expected_margin = float(override_spread if override_spread is not None else game_info.get("spread", 0.0))
    expected_total = float(override_total if override_total is not None else game_info.get("total", 224.0))

    if as_of is not None or ts_df is None:
        ts_use = build_team_stats(reg_df if as_of is None else reg_df[reg_df["GAME_DT"] < as_of])
    else:
        ts_use = ts_df
    if as_of is not None or dvp_df is None:
        dvp_use = build_dvp(reg_df if as_of is None else reg_df[reg_df["GAME_DT"] < as_of])
    else:
        dvp_use = dvp_df

    p_row_m = ts_use[ts_use["team_abbreviation"] == p_team]
    o_row_m = ts_use[ts_use["team_abbreviation"] == o_clean]
    if p_row_m.empty or o_row_m.empty:
        return None
    p_row, o_row = p_row_m.iloc[0], o_row_m.iloc[0]

    team_injuries = injuries_map.get(p_team, [])
    player_key = normalize_player_key(player_name)
    player_own_inj = next((inj for inj in team_injuries if normalize_player_key(inj.get("name", "")) == player_key), None)
    restriction_flag, restriction_min_adj = False, 0.0
    if player_own_inj:
        st_low = str(player_own_inj.get("status", "")).lower()
        c_low = str(player_own_inj.get("comment", "")).lower()
        if any(k in st_low for k in ["out", "suspend", "doubtful", "inactive"]):
            return None
        if any(k in c_low for k in ["restriction", "limit", "minute", "ramp", "conditioning"]):
            restriction_flag, restriction_min_adj = True, -5.0

    lg_avg_pace = float(ts_use["PACE"].mean())
    expected_game_pace = 0.5 * (float(p_row["PACE"]) + float(o_row["PACE"]))
    pace_mult = float(np.clip(expected_game_pace / max(lg_avg_pace, 1.0), 0.95, 1.05))
    implied_team_pts = (expected_total / 2.0) - (expected_margin / 2.0)
    raw_pts_env = float(np.clip(implied_team_pts / max(float(p_row["TEAM_PPG"]), 1.0), 0.93, 1.07))
    pts_env_ratio = 1.0 + 0.55 * (raw_pts_env - 1.0)
    env_mult = 0.40 * pace_mult + 0.60 * pts_env_ratio

    team_dates = reg_df[reg_df["team_abbreviation"] == p_team]["GAME_DT"].drop_duplicates().sort_values()
    if as_of is not None:
        team_dates = team_dates[team_dates < as_of]
    target_dt = pd.Timestamp(game_info.get("game_date", pd.Timestamp.now())).normalize()
    is_b2b = (not team_dates.empty) and ((target_dt - team_dates.iloc[-1].normalize()).days == 1)
    b2b_mult = 0.98 if is_b2b else 1.0

    if override_location == "NEUTRAL":
        loc_str, loc_mult = "NEUTRAL", 1.0
    else:
        is_home = game_info.get("home", True) if not override_location else (override_location == "HOME")
        loc_str = "HOME" if is_home else "AWAY"
        loc_mult = 1.0
        if "home_away" in hist_all.columns:
            sub_loc = hist_all[hist_all["home_away"].astype(str).str.lower() == loc_str.lower()]
            if len(sub_loc) >= 15:
                all_pra_m = (hist_all["PRA"] / hist_all["MIN_NUM"]).mean()
                loc_pra_m = (sub_loc["PRA"] / sub_loc["MIN_NUM"]).mean()
                raw_loc = float(np.clip(loc_pra_m / max(all_pra_m, 0.05), 0.95, 1.05))
                loc_mult = 1.0 + 0.45 * (raw_loc - 1.0)

    if injured_teammates is None:
        injured_teammates = [
            inj["name"] for inj in team_injuries
            if normalize_player_key(inj.get("name", "")) != player_key
            and any(k in str(inj.get("status", "")).lower() for k in ["out", "suspend", "inactive", "doubtful"])
        ]

    stat_on_off = {s: 1.0 for s in CORE_STATS}
    combined_min_delta = combined_usg_delta = 0.0
    on_off_notes = []
    p_tg = reg_p[reg_p["team_abbreviation"] == p_team]
    recent_cut = p_tg["GAME_DT"].nlargest(25).min() if len(p_tg) >= 25 else p_tg["GAME_DT"].min()

    for tm_full in injured_teammates:
        tm_df = reg_df[(reg_df["team_abbreviation"] == p_team) & (reg_df["athlete_display_name"] == tm_full)]
        if as_of is not None:
            tm_df = tm_df[tm_df["GAME_DT"] < as_of]
        if tm_df.empty:
            continue
        tm_games = set(tm_df["game_id"].unique())
        usg_weight = float(np.clip(float(tm_df["USG_PCT"].mean()) / 22.0, 0.30, 1.0))
        off_g = p_tg[~p_tg["game_id"].isin(tm_games)]
        on_g = p_tg[p_tg["game_id"].isin(tm_games)]
        if len(off_g) >= 3 and len(on_g) >= 3:
            recent_off = int((off_g["GAME_DT"] >= recent_cut).sum())
            recency_scale = 0.45 + 0.55 * (recent_off / max(len(off_g), 1))
            w = min(1.0, len(off_g) / 14.0) * usg_weight * recency_scale
            combined_min_delta += (off_g["MIN_NUM"].mean() - on_g["MIN_NUM"].mean()) * w
            combined_usg_delta += (off_g["USG_PCT"].mean() - on_g["USG_PCT"].mean()) * w
            for s in CORE_STATS:
                on_s = (on_g[s] / on_g["MIN_NUM"]).mean()
                off_s = (off_g[s] / off_g["MIN_NUM"]).mean()
                stat_on_off[s] *= float(np.clip(1.0 + ((off_s / max(on_s, 0.01)) - 1.0) * w, 0.94, 1.09))
            on_off_notes.append(f"{tm_full} OUT ({len(off_g)} GP)")

    if combined_min_delta > 2.5:
        for s in CORE_STATS:
            if stat_on_off[s] > 1.0:
                stat_on_off[s] = 1.0 + 0.65 * (stat_on_off[s] - 1.0)
    for s in CORE_STATS:
        stat_on_off[s] = float(np.clip(stat_on_off[s], 0.92, 1.08))
    combined_min_delta = float(np.clip(combined_min_delta, -3.0, 3.5))

    clean_min = reg_p["MIN_NUM"][reg_p["MIN_NUM"] >= 6.0].clip(upper=40.0)
    if len(clean_min) < 3:
        clean_min = reg_p["MIN_NUM"].clip(upper=40.0)
    ewma_min = float(clean_min.ewm(span=EWMA_SPAN, adjust=False).mean().iloc[-1])
    auto_min = float(np.clip(round((ewma_min + combined_min_delta + restriction_min_adj) * 2) / 2, 8.0, 37.5))
    proj_min = auto_min if override_minutes <= 0 else float(override_minutes)
    foul_adj = {"Low": 0.0, "Medium": -0.6, "High": -1.5}.get(foul_trouble_risk, 0.0)
    tight_boost = 1.0 if (abs(expected_margin) <= 4.5 and not restriction_flag) else 0.0
    base_min = max(6.0, proj_min + foul_adj + tight_boost)
    l10_usg = float(reg_p["USG_PCT"].tail(10).mean())
    proj_usg = float(np.clip(l10_usg + combined_usg_delta, 8.0, 45.0))

    dvp_sub = dvp_use[(dvp_use["OPP_TEAM"] == o_clean) & (dvp_use["ARCHETYPE"] == p_arch)]
    dvp_m = {
        s: (1.0 + 0.55 * (float(dvp_sub[f"{s}_DVP_MULT"].iloc[0]) - 1.0)) if not dvp_sub.empty else 1.0
        for s in CORE_STATS
    }
    rk_mults = {
        "PTS": 1.0 + ((int(o_row["DEF_RANK"]) - 15.5) / 14.5) * 0.022,
        "REB": 1.0 + ((int(o_row["REB_RANK"]) - 15.5) / 14.5) * 0.032,
        "AST": 1.0 + ((int(o_row["AST_RANK"]) - 15.5) / 14.5) * 0.032,
        "FG3M": 1.0 + ((int(o_row["FG3_RANK"]) - 15.5) / 14.5) * 0.035,
        "TOV": 1.0 + ((int(o_row["TOV_RANK"]) - 15.5) / 14.5) * 0.030,
        "BLK": 1.0 + ((int(o_row["BLK_RANK"]) - 15.5) / 14.5) * 0.030,
        "STL": 1.0 + ((int(o_row["STL_RANK"]) - 15.5) / 14.5) * 0.030,
        "FGA": 1.0 + ((int(o_row["FGA_RANK"]) - 15.5) / 14.5) * 0.025,
        "FG3A": 1.0 + ((int(o_row["FG3A_RANK"]) - 15.5) / 14.5) * 0.030,
    }
    base_context = env_mult * loc_mult * b2b_mult
    stat_mults = {}
    for s in CORE_STATS:
        matchup_blend = 0.45 * rk_mults[s] + 0.55 * dvp_m[s]
        raw_mult = (base_context ** CTX_POWER[s]) * matchup_blend
        stat_mults[s] = float(np.clip(raw_mult, 0.925, 1.075)) * stat_on_off[s]

    eb_weight = len(reg_p) / (len(reg_p) + EB_K)
    rates_df = pd.DataFrame()
    proj_rates, dispersion_r = {}, {}
    for stat in CORE_STATS:
        per_min_curr = reg_p[stat] / reg_p["MIN_NUM"]
        per_min_hist = hist_all[stat] / hist_all["MIN_NUM"]
        rates_df[stat] = per_min_curr.values
        if len(per_min_hist) >= 10:
            lo, hi = float(np.percentile(per_min_hist, 10)), float(np.percentile(per_min_hist, 92))
            per_min_curr_clean = np.clip(per_min_curr, lo, max(hi, float(per_min_hist.mean()) * 1.25))
        else:
            per_min_curr_clean = per_min_curr
        ewma_curr = float(pd.Series(per_min_curr_clean).ewm(span=EWMA_SPAN, adjust=False).mean().iloc[-1])
        base_prior = float(per_min_hist.mean()) if len(per_min_hist) else ewma_curr
        blended = eb_weight * ewma_curr + (1.0 - eb_weight) * base_prior
        proj_rates[stat] = max(0.001, blended * stat_mults[stat])
        r36 = per_min_hist * 36.0 if len(per_min_hist) >= 12 else per_min_curr * 36.0
        m36 = max(0.25, float(r36.mean()))
        v36 = max(m36 * 1.20, float(r36.var()))
        pace_vol = float(np.clip(lg_avg_pace / max(expected_game_pace, 90.0), 0.92, 1.08))
        dispersion_r[stat] = float(np.clip((m36 ** 2) / (v36 - m36) * pace_vol, 1.2, 60.0))

    blend_w = float(np.clip(espn_blend, 0.0, 0.5))
    if espn_proj and blend_w > 0 and base_min > 0:
        for stat in CORE_STATS:
            if stat in espn_proj and espn_proj[stat] is not None:
                ext_rate = float(espn_proj[stat]) / base_min
                if ext_rate > 0:
                    proj_rates[stat] = (1.0 - blend_w) * proj_rates[stat] + blend_w * ext_rate

    rng = np.random.default_rng(seed=seed)
    hist_min_sd = float(np.clip(reg_p["MIN_NUM"].tail(20).std(), 2.2, 5.2))
    if restriction_flag:
        hist_min_sd = min(hist_min_sd, 2.2)
    blowout_prob = float(np.clip((abs(expected_margin) - 10.5) * 0.014, 0.01, 0.16))
    ot_prob = 0.0 if restriction_flag else float(np.clip(0.055 - abs(expected_margin) * 0.0025, 0.01, 0.055))
    foul_col = next((c for c in ["PF", "FOULS", "fouls"] if c in reg_p.columns), None)
    if foul_col:
        pf_per_36 = float((reg_p[foul_col].tail(20).sum() / max(reg_p["MIN_NUM"].tail(20).sum(), 1.0)) * 36.0)
    else:
        # FIXED: archetype is BIG / GUARD / WING (not "Big")
        pf_per_36 = 3.2 if p_arch == "BIG" else (2.8 if p_arch == "WING" else 2.5)
    foul_prob = float(np.clip((pf_per_36 - 2.1) * 0.025, 0.02, 0.08))
    star_factor = float(np.clip((ewma_min - 22.0) / 14.0, 0.35, 1.15))
    blowout_cut = 3.5 + 2.0 * star_factor
    norm_prob = max(0.50, 1.0 - blowout_prob - ot_prob - foul_prob)
    regime = rng.choice([0, 1, 2, 3], size=n_sims, p=[norm_prob, blowout_prob, ot_prob, foul_prob])
    t_mins_raw = np.clip(
        np.where(regime == 0, rng.normal(base_min, hist_min_sd, n_sims),
        np.where(regime == 1, rng.normal(base_min - blowout_cut, 2.2, n_sims),
        np.where(regime == 2, rng.normal(base_min + 4.5, 1.5, n_sims),
                 rng.normal(base_min * 0.76, 2.0, n_sims)))),
        6.0, 53.0,
    )
    # MEAN-PRESERVING recenter
    t_mins = t_mins_raw - float(np.mean(t_mins_raw)) + base_min
    t_mins = np.clip(t_mins, 6.0, 53.0)
    t_mins = t_mins - float(np.mean(t_mins)) + base_min
    t_mins = np.clip(t_mins, 6.0, 53.0)

    clean_rates = rates_df
    if len(reg_p) >= 10:
        mask15 = (reg_p["MIN_NUM"] >= 15.0).values
        if mask15.sum() >= 10:
            clean_rates = rates_df.loc[mask15]
    corr_mat = clean_rates[CORE_STATS].corr().fillna(0).to_numpy(copy=True)
    np.fill_diagonal(corr_mat, 1.0)
    eigvals, eigvecs = np.linalg.eigh(corr_mat)
    corr_mat = eigvecs @ np.diag(np.maximum(eigvals, 1e-4)) @ eigvecs.T
    u_corr = norm.cdf(rng.multivariate_normal(np.zeros(len(CORE_STATS)), corr_mat, size=n_sims))
    sim_stats = {
        stat: nbinom.ppf(
            u_corr[:, i], dispersion_r[stat],
            dispersion_r[stat] / (dispersion_r[stat] + np.maximum(0.02, t_mins * proj_rates[stat])),
        )
        for i, stat in enumerate(CORE_STATS)
    }
    sims_by_code = {
        "PTS": sim_stats["PTS"], "REB": sim_stats["REB"], "AST": sim_stats["AST"],
        "PRA": sim_stats["PTS"] + sim_stats["REB"] + sim_stats["AST"],
        "RA": sim_stats["REB"] + sim_stats["AST"], "3PM": sim_stats["FG3M"],
        "TOV": sim_stats["TOV"], "BLK": sim_stats["BLK"], "STL": sim_stats["STL"],
        "FGA": sim_stats["FGA"], "3PA": sim_stats["FG3A"],
        "FPTS": (
            sim_stats["PTS"] * FPTS_WEIGHTS["PTS"] + sim_stats["REB"] * FPTS_WEIGHTS["REB"]
            + sim_stats["AST"] * FPTS_WEIGHTS["AST"] + sim_stats["BLK"] * FPTS_WEIGHTS["BLK"]
            + sim_stats["STL"] * FPTS_WEIGHTS["STL"] + sim_stats["TOV"] * FPTS_WEIGHTS["TOV"]
        ),
    }
    return SimResult(
        player_name=player_name, team=p_team, opp=o_clean, arch=p_arch, loc=loc_str,
        matchup=game_info.get("matchup", f"{p_team} vs {o_clean}"),
        date_label=str(game_info.get("date_label", "")), gp=len(reg_p),
        proj_min=float(base_min), ewma_min=ewma_min, min_delta=combined_min_delta,
        proj_usg=proj_usg, usg_delta=combined_usg_delta, expected_pace=expected_game_pace,
        implied_team_pts=implied_team_pts, is_b2b=is_b2b, expected_margin=expected_margin,
        o_row=o_row.to_dict(), dvp_m=dvp_m, on_off_notes=on_off_notes,
        restriction_flag=restriction_flag, player_df=reg_p, sims_by_code=sims_by_code,
        proj_rates=proj_rates, blend_weight_espn=blend_w,
    )


def walk_forward_backtest(player_name, reg_df, hist_df, stat_code, n_games=15, n_sims=8000,
                          line_mode="rolling_l10", fixed_line=None, calibrator=None):
    p = reg_df[reg_df["athlete_display_name"] == player_name].sort_values("GAME_DT").copy()
    if len(p) < 8:
        return pd.DataFrame()
    game_teams = hist_df[["game_id", "team_abbreviation"]].drop_duplicates()
    opp_lu = game_teams.merge(game_teams, on="game_id")
    opp_lu = opp_lu[opp_lu["team_abbreviation_x"] != opp_lu["team_abbreviation_y"]].rename(
        columns={"team_abbreviation_x": "team_abbreviation", "team_abbreviation_y": "DERIVED_OPP"}
    )
    p = p.merge(opp_lu, on=["game_id", "team_abbreviation"], how="left")
    col = {"PTS": "PTS", "REB": "REB", "AST": "AST", "PRA": "PRA", "RA": "RA", "3PM": "FG3M",
           "TOV": "TOV", "BLK": "BLK", "STL": "STL", "FGA": "FGA", "3PA": "FG3A", "FPTS": "FPTS"}.get(stat_code, stat_code)
    eval_n = min(n_games, len(p) - 5)
    start_i = len(p) - eval_n
    records = []
    for i in range(start_i, len(p)):
        test = p.iloc[i]
        test_dt = pd.Timestamp(test["GAME_DT"])
        opp = normalize_team(test["DERIVED_OPP"]) if pd.notna(test.get("DERIVED_OPP")) else "ORL"
        team = test["team_abbreviation"]
        past = reg_df[reg_df["GAME_DT"] < test_dt]
        total_guess = float(build_team_stats(past)["TEAM_PPG"].mean() * 2) if len(past) else 224.0
        slate = {team: {"opp": opp, "spread": 0.0, "total": total_guess, "home": True,
                        "date_label": test_dt.strftime("%Y-%m-%d"), "game_date": test_dt.normalize(),
                        "matchup": f"{team} vs {opp}"}}
        sim = run_player_mc(player_name=player_name, reg_df=reg_df, hist_df=hist_df, slate=slate,
                            injuries_map={}, as_of=test_dt, n_sims=n_sims, seed=1000 + i, override_opponent=opp)
        if sim is None:
            continue
        code = stat_code if stat_code in sim.sims_by_code else "PTS"
        train = p.iloc[:i]
        if line_mode == "fixed" and fixed_line is not None:
            line_val = float(fixed_line)
        else:
            if col not in train.columns and col == "PRA":
                line_val = max(0.5, round(float((train["PTS"] + train["REB"] + train["AST"]).tail(10).mean()) * 2) / 2)
            elif col in train.columns:
                line_val = max(0.5, round(float(train[col].tail(10).mean()) * 2) / 2)
            else:
                line_val = 10.0
        side = sim.calibrated_side(code, line_val, calibrator)
        if col in test.index:
            actual = float(test[col])
        elif stat_code == "PRA":
            actual = float(test["PTS"] + test["REB"] + test["AST"])
        elif stat_code == "RA":
            actual = float(test["REB"] + test["AST"])
        elif stat_code == "FPTS":
            actual = float(test["PTS"] + 1.2 * test["REB"] + 1.5 * test["AST"] + 3 * test["BLK"] + 3 * test["STL"] - test["TOV"])
        else:
            continue
        is_push = actual == line_val
        act_over = np.nan if is_push else (1.0 if actual > line_val else 0.0)
        pred_over = side["p_over"] >= side["p_under"]
        hit = None if is_push else float((pred_over and act_over == 1.0) or ((not pred_over) and act_over == 0.0))
        brier = None if is_push else float((side["p_over"] - act_over) ** 2)
        records.append({
            "Date": test_dt.strftime("%Y-%m-%d"), "Opp": opp, "Line": line_val,
            "Proj Mean": round(side["proj_mean"], 2), "Actual": actual,
            "Error": round(side["proj_mean"] - actual, 2), "Abs Error": abs(side["proj_mean"] - actual),
            "P(Over)": round(side["p_over"] * 100, 1), "Raw P(Over)": round(side["raw_over"] * 100, 1),
            "Lean": f"{side['direction']} ({side['win_prob']*100:.0f}%)",
            "Correct": hit, "Brier": brier,
            "Result": "PUSH" if is_push else ("HIT" if hit == 1.0 else "MISS"),
        })
    return pd.DataFrame(records)


def fit_calibrator_from_backtest(bt_df: pd.DataFrame) -> ProbabilityCalibrator:
    cal = ProbabilityCalibrator()
    if bt_df.empty or "Raw P(Over)" not in bt_df.columns:
        return cal
    valid = bt_df.dropna(subset=["Correct"]).copy()
    if valid.empty:
        return cal
    raw = valid["Raw P(Over)"].astype(float).values / 100.0
    actuals = []
    for _, row in valid.iterrows():
        pred_over = str(row["Lean"]).startswith("OVER")
        correct = float(row["Correct"])
        actuals.append(1.0 if ((correct == 1.0 and pred_over) or (correct == 0.0 and not pred_over)) else 0.0)
        if correct == 0.0:
            actuals[-1] = 0.0 if pred_over else 1.0
        else:
            actuals[-1] = 1.0 if pred_over else 0.0
    return cal.fit(raw, np.array(actuals))


# =============================================================================
# UI STYLING
# =============================================================================

st.markdown("""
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
    color: #e2e8f0 !important; font-family: 'Inter', sans-serif !important;
}
.block-container { max-width: 1220px !important; width: 96% !important; margin: 0 auto !important; padding-top: 1.5rem !important; }
h1 { font-family: 'Orbitron', sans-serif !important; letter-spacing: 0.04em !important;
     background: linear-gradient(90deg, #38bdf8, #34d399, #818cf8); -webkit-background-clip: text;
     -webkit-text-fill-color: transparent; font-weight: 800 !important; }
h2, h3 { font-family: 'Orbitron', sans-serif !important; color: #f8fafc !important; }
div[data-testid="stMetric"] {
    background: linear-gradient(145deg, rgba(15, 23, 42, 0.88), rgba(9, 13, 26, 0.94)) !important;
    border: 1px solid rgba(56, 189, 248, 0.30) !important; border-radius: 12px !important; padding: 12px 14px !important;
}
div[data-testid="stMetricValue"] { font-family: 'Orbitron', sans-serif !important; color: #f8fafc !important; }
section[data-testid="stSidebar"] { background-color: #080c18 !important; border-right: 1px solid rgba(56, 189, 248, 0.22) !important; }
hr { border: none !important; height: 1px !important;
     background: linear-gradient(90deg, transparent, rgba(56, 189, 248, 0.45), transparent) !important; }
div.stButton > button {
    background: linear-gradient(135deg, rgba(15, 23, 42, 0.92), rgba(22, 33, 56, 0.88)) !important;
    border: 1px solid rgba(56, 189, 248, 0.35) !important; color: #e2e8f0 !important; border-radius: 12px !important;
}
</style>
""", unsafe_allow_html=True)

if "active_page" not in st.session_state:
    st.session_state.active_page = "stats"
if "calibrator" not in st.session_state:
    st.session_state.calibrator = ProbabilityCalibrator()


def go_to_stats():
    st.session_state.active_page = "stats"


def go_to_backtest():
    st.session_state.active_page = "backtest"


def go_to_fantasy():
    st.session_state.active_page = "fantasy"


def go_to_edges():
    st.session_state.active_page = "edges"


def render_hud_table(df):
    header_html = "".join(
        f"<th style='padding:10px 12px; text-align:left; font-family:Orbitron,sans-serif; font-size:11px; "
        f"letter-spacing:0.06em; text-transform:uppercase; color:#38bdf8; background:#0f172a; "
        f"border-bottom:1px solid rgba(56,189,248,0.3);'>{col}</th>"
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
    st.markdown(
        f"""<div style="background:linear-gradient(145deg, rgba(15,23,42,0.88), rgba(9,13,26,0.94));
        border:1px solid rgba(56,189,248,0.30); border-radius:12px; overflow-x:auto; margin-bottom:14px;">
        <table style="width:100%; border-collapse:collapse; font-family:Inter,sans-serif;">
        <thead><tr>{header_html}</tr></thead><tbody>{rows_html}</tbody></table></div>""",
        unsafe_allow_html=True,
    )


def render_nav_bar():
    cur = st.session_state.active_page
    b1, b2, b3, b4 = st.columns(4)
    with b1:
        st.button("Stats & Sims", on_click=go_to_stats, use_container_width=True, disabled=(cur == "stats"), key=f"{cur}_nav1")
    with b2:
        st.button("Backtest", on_click=go_to_backtest, use_container_width=True, disabled=(cur == "backtest"), key=f"{cur}_nav2")
    with b3:
        st.button("DFS Prop Lines", on_click=go_to_fantasy, use_container_width=True, disabled=(cur == "fantasy"), key=f"{cur}_nav3")
    with b4:
        st.button("Top Picks", on_click=go_to_edges, use_container_width=True, disabled=(cur == "edges"), key=f"{cur}_nav4")


# =============================================================================
# DATA LOADERS
# =============================================================================

@st.cache_data(ttl=3600, show_spinner="Loading NBA box scores...")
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
        ("PTS", "points"), ("REB", "rebounds"), ("AST", "assists"),
        ("FG3M", "three_point_field_goals_made"), ("TOV", "turnovers"),
        ("BLK", "blocks"), ("STL", "steals"), ("FGM", "field_goals_made"),
        ("FGA", "field_goals_attempted"), ("FG3A", "three_point_field_goals_attempted"),
        ("FTA", "free_throws_attempted"), ("OREB", "offensive_rebounds"),
    ]
    for col, src in raw_map:
        hist[col] = pd.to_numeric(hist[src], errors="coerce").fillna(0)
    stat_caps = {"PTS": 85, "REB": 35, "AST": 30, "FG3M": 18, "TOV": 15, "BLK": 15, "STL": 15, "FGA": 50, "FG3A": 30, "FTA": 35, "OREB": 20}
    for col, cap_val in stat_caps.items():
        hist[col] = np.clip(hist[col], 0, cap_val)
    hist["PRA"] = hist["PTS"] + hist["REB"] + hist["AST"]
    hist["RA"] = hist["REB"] + hist["AST"]
    hist["FPTS"] = (
        hist["PTS"] * 1.0 + hist["REB"] * 1.2 + hist["AST"] * 1.5
        + hist["BLK"] * 3.0 + hist["STL"] * 3.0 - hist["TOV"] * 1.0
    )
    hist["FG2A"] = np.maximum(hist["FGA"] - hist["FG3A"], 0)
    hist["MIN_NUM"] = pd.to_numeric(hist["minutes"], errors="coerce")
    hist["GAME_DT"] = pd.to_datetime(hist["game_date"])
    hist = hist.sort_values(["athlete_display_name", "GAME_DT"]).reset_index(drop=True)
    team_game_totals = hist.groupby(["game_id", "team_abbreviation"], as_index=False).agg(
        TM_MIN=("MIN_NUM", "sum"), TM_FGA=("FGA", "sum"), TM_FTA=("FTA", "sum"), TM_TOV=("TOV", "sum"),
    )
    hist = hist.merge(team_game_totals, on=["game_id", "team_abbreviation"], how="left")
    player_poss_used = hist["FGA"] + 0.44 * hist["FTA"] + hist["TOV"]
    team_poss_used = np.maximum(hist["TM_FGA"] + 0.44 * hist["TM_FTA"] + hist["TM_TOV"], 1.0)
    hist["USG_PCT"] = np.clip(
        100.0 * (player_poss_used * (hist["TM_MIN"] / 5.0)) / (np.maximum(hist["MIN_NUM"], 1.0) * team_poss_used),
        5.0, 50.0,
    )
    hist["TS_PCT"] = np.where(
        (hist["FGA"] + 0.44 * hist["FTA"]) > 0,
        100.0 * hist["PTS"] / (2.0 * (hist["FGA"] + 0.44 * hist["FTA"])), 0.0,
    )
    reg = hist[hist["season"] == 2027].copy()
    p_profiles = reg.groupby("athlete_display_name", as_index=False).agg(TOT_AST=("AST", "sum"), TOT_REB=("REB", "sum"))
    p_profiles["AST_REB_RATIO"] = p_profiles["TOT_AST"] / np.maximum(p_profiles["TOT_REB"], 1.0)
    p_profiles["ARCHETYPE"] = np.where(
        p_profiles["AST_REB_RATIO"] >= 0.85, "GUARD",
        np.where(p_profiles["AST_REB_RATIO"] <= 0.35, "BIG", "WING"),
    )
    reg = reg.merge(p_profiles[["athlete_display_name", "ARCHETYPE"]], on="athlete_display_name", how="left")
    ts = build_team_stats(reg)
    dvp = build_dvp(reg)
    return reg, hist, ts, dvp


@st.cache_data(ttl=600, show_spinner="Fetching schedule...")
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
                if comp.get("status", {}).get("type", {}).get("state", "pre") == "post":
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
                    slate[h_a] = {"opp": a_a, "spread": sp_h, "total": ou, "home": True,
                                  "date_label": date_label, "game_date": game_date_norm, "matchup": f"{a_a} @ {h_a}"}
                if a_a not in slate:
                    slate[a_a] = {"opp": h_a, "spread": -sp_h, "total": ou, "home": False,
                                  "date_label": date_label, "game_date": game_date_norm, "matchup": f"{a_a} @ {h_a}"}
        except Exception:
            continue
    return slate


@st.cache_data(ttl=300, show_spinner="Fetching injuries...")
def get_live_injuries_and_news():
    abbr_fix = {"GSW": "GS", "NYK": "NY", "SAS": "SA", "NOP": "NO", "UTA": "UTAH", "WAS": "WSH"}
    injuries_by_team, news_items = {}, []
    headers = {"User-Agent": "Mozilla/5.0"}
    try:
        news_data = requests.get(
            "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/news?limit=50",
            headers=headers, timeout=8,
        ).json()
        for art in news_data.get("articles", []):
            tags, article_teams, article_athletes = set(), set(), set()
            for c in art.get("categories", []):
                if c.get("type") == "team":
                    t_abbr = c.get("team", {}).get("abbreviation", "")
                    resolved = abbr_fix.get(t_abbr, t_abbr)
                    if resolved:
                        tags.add(resolved)
                        article_teams.add(resolved)
                elif c.get("type") == "athlete":
                    a_name = c.get("athlete", {}).get("description", "")
                    if a_name:
                        tags.add(a_name)
                        article_athletes.add(a_name)
            news_items.append({
                "headline": art.get("headline", ""), "description": art.get("description", ""),
                "published": art.get("published", ""), "tags": tags,
                "teams": article_teams, "athletes": article_athletes,
            })
    except Exception:
        pass
    try:
        inj_data = requests.get(
            "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/injuries",
            headers=headers, timeout=8,
        ).json()
        for team_entry in inj_data.get("injuries", []):
            t_obj = team_entry.get("team", {})
            raw_abbr = t_obj.get("abbreviation", "")
            team_abbr = abbr_fix.get(raw_abbr, raw_abbr)
            team_list = injuries_by_team.setdefault(team_abbr, [])
            for item in team_entry.get("injuries", []):
                athlete = item.get("athlete", {})
                name = athlete.get("displayName", "") or athlete.get("fullName", "")
                if name and not any(existing["name"] == name for existing in team_list):
                    team_list.append({
                        "name": name, "status": item.get("status", "Unknown"),
                        "type": item.get("details", {}).get("type", ""),
                        "return_date": item.get("details", {}).get("returnDate", ""),
                        "comment": item.get("shortComment", "") or item.get("longComment", ""),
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
                            "name": a_name, "status": "Out", "type": "Breaking News",
                            "return_date": "", "comment": n["headline"],
                        })
    fetched_ts = datetime.datetime.now(ZoneInfo("America/New_York")).strftime("%I:%M %p ET")
    return injuries_by_team, news_items, fetched_ts


@st.cache_data(ttl=1800, show_spinner="Fetching ESPN projections...")
def get_espn_fantasy_projections(season_year=2027):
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
                proj_lookup[normalize_player_key(full_name)] = {
                    "Player": full_name, "MIN": mins, "PTS": pts, "REB": reb, "AST": ast,
                    "FG3M": fg3m, "STL": stl, "BLK": blk, "TOV": tov, "FGA": fga, "FG3A": fg3a,
                }
    except Exception:
        pass
    return proj_lookup


@st.cache_data(ttl=900, show_spinner="Fetching DFS prop lines...")
def get_live_dfs_prop_lines():
    def norm_name(raw_name):
        return normalize_player_key(raw_name)

    props_map, diagnostics, unmapped_stats = {}, [], set()
    stat_map = {
        "points": "PTS", "pts+rebs+asts": "PRA", "points + rebounds + assists": "PRA",
        "rebounds": "REB", "assists": "AST", "rebs+asts": "RA", "rebounds + assists": "RA",
        "3-pt made": "3PM", "3-pointers made": "3PM", "three pointers made": "3PM",
        "turnovers": "TOV", "blocked shots": "BLK", "blocks": "BLK", "steals": "STL",
        "fg attempted": "FGA", "field goals attempted": "FGA",
        "3-pt attempted": "3PA", "3-pointers attempted": "3PA",
        "pts_rebs_asts": "PRA", "rebounds_assists": "RA", "three_points_made": "3PM",
        "field_goals_attempted": "FGA", "three_points_attempted": "3PA",
        "player_points": "PTS", "player_points_rebounds_assists": "PRA",
        "player_rebounds": "REB", "player_assists": "AST", "player_rebounds_assists": "RA",
        "player_threes": "3PM", "player_turnovers": "TOV", "player_blocks": "BLK",
        "player_steals": "STL", "fantasy score": "FPTS", "fantasy points": "FPTS",
        "fantasy_points": "FPTS", "nba_fantasy_pts": "FPTS",
    }
    pp_headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
        "Accept": "application/json", "Referer": "https://app.prizepicks.com/",
        "Origin": "https://app.prizepicks.com",
    }
    for pp_host in ["partner-api.prizepicks.com", "api.prizepicks.com"]:
        try:
            r = requests.get(f"https://{pp_host}/projections?league_id=7&per_page=1000", headers=pp_headers, timeout=8)
            diagnostics.append(f"{pp_host}: HTTP {r.status_code}")
            if r.status_code == 200:
                resp = r.json()
                players = {
                    item.get("id"): item.get("attributes", {}).get("name", "")
                    for item in resp.get("included", []) if item.get("type") == "new_player"
                }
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

    try:
        r2 = requests.get("https://api.underdogfantasy.com/beta/v5/over_under_lines",
                          headers={"User-Agent": "Mozilla/5.0", "Accept": "application/json"}, timeout=10)
        diagnostics.append(f"underdog: HTTP {r2.status_code}")
        if r2.status_code == 200:
            ud = r2.json()
            players = {
                p.get("id"): norm_name(f"{p.get('first_name', '')} {p.get('last_name', '')}")
                for p in ud.get("players", []) if p.get("sport_id") == "NBA"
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

    if unmapped_stats:
        diagnostics.append(f"other-labels: {', '.join(sorted(unmapped_stats)[:6])}")
    return props_map, " | ".join(diagnostics)


# =============================================================================
# SIDEBAR + DATA LOAD
# =============================================================================

st.sidebar.markdown("### League Engine")
selected_sport = st.sidebar.selectbox("Select Sport", ["NBA"], key="active_sport_selector")
st.sidebar.markdown("---")

if st.sidebar.button("Refresh Live Injuries & Schedule", key="nba_refresh_live_btn", use_container_width=True):
    get_live_injuries_and_news.clear()
    get_upcoming_slate.clear()
    st.rerun()

reg_df, hist_df, ts_df, dvp_df = load_nba_data()
slate = get_upcoming_slate()
injuries_map, live_news, inj_updated_at = get_live_injuries_and_news()
espn_proj_map = get_espn_fantasy_projections()
st.sidebar.caption(f"Live Injury Feed: {inj_updated_at}")

st.sidebar.header("Simulation Controls")
player_list = sorted(reg_df["athlete_display_name"].unique())
fallback_player = "Amen Thompson" if "Amen Thompson" in player_list else player_list[0]
if "sidebar_player_select" not in st.session_state:
    st.session_state["sidebar_player_select"] = None

selected_sidebar_val = st.sidebar.selectbox(
    "Select Player", player_list, placeholder="Select Player...", key="sidebar_player_select",
)
player_name = selected_sidebar_val if selected_sidebar_val else fallback_player

stat_options = [
    "Points", "Rebounds", "Assists", "PRA", "Reb + Ast",
    "3-Pointers Made", "Turnovers", "Blocks", "Steals",
    "FG Attempted", "3PT Attempted", "Fantasy Score",
]
stat_category = st.sidebar.selectbox("Stat Category", stat_options, index=3)

_p_rows = reg_df[reg_df["athlete_display_name"] == player_name]
_stat_col_map = {
    "Points": "PTS", "Rebounds": "REB", "Assists": "AST", "3-Pointers Made": "FG3M",
    "Turnovers": "TOV", "Blocks": "BLK", "Steals": "STL", "FG Attempted": "FGA", "3PT Attempted": "FG3A",
}
if not _p_rows.empty:
    if stat_category in _stat_col_map:
        _raw_avg = float(_p_rows[_stat_col_map[stat_category]].mean())
    elif stat_category == "PRA":
        _raw_avg = float((_p_rows["PTS"] + _p_rows["REB"] + _p_rows["AST"]).mean())
    elif stat_category == "Reb + Ast":
        _raw_avg = float((_p_rows["REB"] + _p_rows["AST"]).mean())
    elif stat_category == "Fantasy Score":
        _raw_avg = float(_p_rows["FPTS"].mean()) if "FPTS" in _p_rows.columns else 20.0
    else:
        _raw_avg = 10.0
    _auto_line = max(0.5, min(150.0, round(_raw_avg * 2) / 2))
else:
    _auto_line = 10.0

benchmark_value = st.sidebar.number_input(
    "Benchmark Line", min_value=0.5, max_value=150.0, value=float(_auto_line), step=0.5,
    key=f"bench_{player_name}_{stat_category}",
)
chart_window = st.sidebar.selectbox("Game Log Window", ["L5", "L10", "L20", "2026-27 Season"], index=1)
espn_blend = st.sidebar.slider("ESPN Consensus Blend", 0.0, 0.50, 0.25, 0.05)

p_team = reg_df[reg_df["athlete_display_name"] == player_name]["team_abbreviation"].iloc[-1]
teammates = sorted(reg_df[(reg_df["team_abbreviation"] == p_team) & (reg_df["athlete_display_name"] != player_name)]["athlete_display_name"].unique())
team_injuries = injuries_map.get(p_team, [])
auto_out_teammates = sorted([
    inj["name"] for inj in team_injuries
    if normalize_player_key(inj["name"]) in {normalize_player_key(t) for t in teammates}
    and any(k in inj["status"].lower() for k in ["out", "suspend", "inactive", "doubtful"])
])
out_sig = "_".join(auto_out_teammates)
injured_teammates = st.sidebar.multiselect(
    "Injured Teammates (OUT)", options=teammates, default=[t for t in auto_out_teammates if t in teammates],
    key=f"inj_{p_team}_{player_name}_{out_sig}",
)

with st.sidebar.expander("Manual Matchup Overrides", expanded=False):
    override_opponent = st.selectbox("Opponent", ["AUTO"] + sorted(ts_df["team_abbreviation"].dropna().unique().tolist()))
    override_location = st.selectbox("Location", ["AUTO", "HOME", "AWAY", "NEUTRAL"])
    foul_trouble_risk = st.selectbox("Foul Trouble Risk", ["Low", "Medium", "High"])
    override_minutes = st.number_input("Minutes Override (0 = Auto)", min_value=0.0, max_value=48.0, value=0.0, step=0.5)
    override_spread = st.number_input("Margin Override (999 = Auto)", min_value=-50.0, max_value=999.0, value=999.0, step=0.5)
    override_total = st.number_input("Total Override (0 = Auto)", min_value=0.0, max_value=300.0, value=0.0, step=0.5)

# =============================================================================
# RUN UNIFIED SIM (Stats + shared state)
# =============================================================================

espn_key = normalize_player_key(player_name)
espn_row = espn_proj_map.get(espn_key)
espn_for_sim = None
if espn_row:
    espn_for_sim = {k: espn_row[k] for k in CORE_STATS if k in espn_row}

sim = run_player_mc(
    player_name=player_name,
    reg_df=reg_df,
    hist_df=hist_df,
    slate=slate,
    injuries_map=injuries_map,
    ts_df=ts_df,
    dvp_df=dvp_df,
    n_sims=30000,
    seed=42,
    override_opponent=None if override_opponent == "AUTO" else override_opponent,
    override_location=None if override_location == "AUTO" else override_location,
    override_minutes=override_minutes,
    override_spread=None if override_spread == 999.0 else override_spread,
    override_total=None if override_total == 0.0 else override_total,
    foul_trouble_risk=foul_trouble_risk,
    injured_teammates=injured_teammates,
    espn_proj=espn_for_sim,
    espn_blend=espn_blend,
)

st.title("NBA MONTE CARLO ENGINE")
st.caption("Unified engine — Stats, Top Picks, and Backtest share the same model.")

# =============================================================================
# PAGE: STATS
# =============================================================================
if st.session_state.active_page == "stats":
    if sim is None:
        st.warning(f"{player_name}: not enough history, not on slate, or listed OUT/Doubtful.")
    else:
        code = STAT_CODE_MAP[stat_category]
        side = sim.calibrated_side(code, float(benchmark_value), st.session_state.calibrator)
        proj_mean = side["proj_mean"]
        above_prob = side["p_over"] * 100
        below_prob = side["p_under"] * 100
        p_sims = sim.sims_by_code[code]
        proj_med = int(np.median(p_sims))
        p25_stat, p75_stat = np.percentile(p_sims, [25, 75])
        lean_side = side["direction"]
        prob_edge = side["win_prob"] * 100 - 54.2

        st.subheader(f"{sim.player_name} ({sim.team} | {sim.arch}, {sim.loc}) vs {sim.opp}")
        st.info(
            f"**Next Game:** {sim.matchup}  |  **{sim.date_label}**  |  "
            f"Margin: **{sim.expected_margin:+.1f}**  |  Total: **{sim.implied_team_pts * 2:.1f}**"
        )
        if sim.restriction_flag:
            st.warning("Minutes restriction / ramp-up signals detected — minutes capped.")

        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric(f"Projected {stat_category}", f"{proj_mean:.2f}", f"Median {proj_med} ({proj_mean - benchmark_value:+.2f} vs line)")
        c2.metric(f"Calibrated Above {benchmark_value}", f"{above_prob:.1f}%")
        c3.metric(f"Calibrated Below {benchmark_value}", f"{below_prob:.1f}%")
        c4.metric("Projected Minutes", f"{sim.proj_min:.1f}", f"{sim.proj_min - sim.ewma_min:+.1f} vs EWMA")
        c5.metric("Projected USG%", f"{sim.proj_usg:.1f}%")

        conf = (
            f"High-Confidence (+{prob_edge:.1f}%)" if prob_edge >= 10 and sim.gp >= 15
            else (f"Moderate (+{prob_edge:.1f}%)" if prob_edge >= 5 else f"Low edge (+{prob_edge:.1f}%)")
        )
        st.success(
            f"**{lean_side} {benchmark_value}** — {conf}. "
            f"Mean **{proj_mean:.2f}** (median {proj_med}, core {int(p25_stat)}–{int(p75_stat)}). "
            f"Engine: mean-preserving minutes, ESPN blend {sim.blend_weight_espn:.0%}, "
            f"calibrator {'fitted' if st.session_state.calibrator.fitted else 'fallback shrink'}."
        )
        if sim.on_off_notes:
            st.caption("On/Off: " + " · ".join(sim.on_off_notes))

        col_left, col_right = st.columns([1.2, 1])
        table_specs = [
            ("Points", "PTS"), ("Rebounds", "REB"), ("Assists", "AST"), ("PRA", "PRA"),
            ("Reb + Ast", "RA"), ("3-Pointers Made", "3PM"), ("Turnovers", "TOV"),
            ("Blocks", "BLK"), ("Steals", "STL"), ("FG Attempted", "FGA"),
            ("3PT Attempted", "3PA"), ("Fantasy Score", "FPTS"),
        ]
        with col_left:
            st.markdown("### Stat Projections")
            rows = []
            for p_lbl, sk in table_specs:
                sims = sim.sims_by_code[sk]
                p25, p50, p75 = np.percentile(sims, [25, 50, 75])
                rows.append({
                    "Stat": p_lbl, "Proj Mean": round(float(np.mean(sims)), 2),
                    "Median": int(p50), "25%-75%": f"{int(p25)} - {int(p75)}",
                })
            render_hud_table(pd.DataFrame(rows))
        with col_right:
            st.markdown(f"### {stat_category} Distribution")
            sim_vals, sim_counts = np.unique(p_sims.astype(int), return_counts=True)
            sim_probs = (sim_counts / len(p_sims)) * 100.0
            colors = ["#10b981" if v > benchmark_value else "#38bdf8" for v in sim_vals]
            fig = go.Figure(go.Bar(x=sim_vals, y=sim_probs, marker_color=colors))
            fig.add_vline(x=benchmark_value, line_dash="dash", line_color="#fb7185")
            fig.add_vline(x=proj_mean, line_dash="solid", line_color="#34d399")
            fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)",
                              plot_bgcolor="rgba(0,0,0,0)", height=410, showlegend=False)
            st.plotly_chart(fig, use_container_width=True)

        # Historical log
        target_col = {"Points": "PTS", "Rebounds": "REB", "Assists": "AST", "PRA": "PRA",
                      "Reb + Ast": "RA", "3-Pointers Made": "FG3M", "Turnovers": "TOV",
                      "Blocks": "BLK", "Steals": "STL", "FG Attempted": "FGA",
                      "3PT Attempted": "FG3A", "Fantasy Score": "FPTS"}[stat_category]
        p_szn = reg_df[reg_df["athlete_display_name"] == player_name].sort_values("GAME_DT")
        window_map = {"L5": p_szn.tail(5), "L10": p_szn.tail(10), "L20": p_szn.tail(20), "2026-27 Season": p_szn}
        chart_df = window_map[chart_window]
        st.markdown(f"### Historical Log — {chart_window}")
        if not chart_df.empty and target_col in chart_df.columns:
            vals = chart_df[target_col].values
            above_cnt = int((vals > benchmark_value).sum())
            m1, m2, m3 = st.columns(3)
            m1.metric("Above Rate", f"{(above_cnt / len(vals)) * 100:.1f}%", f"{above_cnt}/{len(vals)}")
            m2.metric("Average", f"{float(np.mean(vals)):.1f}")
            m3.metric("Avg Minutes", f"{chart_df['MIN_NUM'].mean():.1f}")

    render_nav_bar()

# =============================================================================
# PAGE: BACKTEST
# =============================================================================
elif st.session_state.active_page == "backtest":
    st.button("Back to Stats", on_click=go_to_stats, key="top_bt_back")
    st.markdown(f"## Walk-Forward Backtest — {player_name}")
    c1, c2, c3 = st.columns(3)
    with c1:
        bt_window = st.slider("Games", 5, 30, 15, 1)
    with c2:
        bt_line_mode = st.selectbox("Line Mode", ["rolling_l10", "fixed"])
    with c3:
        bt_sims = st.selectbox("Sims / game", [5000, 8000, 15000], index=1)

    code = STAT_CODE_MAP[stat_category]
    with st.spinner("Running time-safe walk-forward..."):
        bt_df = walk_forward_backtest(
            player_name=player_name, reg_df=reg_df, hist_df=hist_df, stat_code=code,
            n_games=bt_window, n_sims=bt_sims,
            line_mode=bt_line_mode, fixed_line=float(benchmark_value) if bt_line_mode == "fixed" else None,
            calibrator=None,  # fit after
        )
    if bt_df.empty:
        st.warning("Not enough games for backtest.")
    else:
        cal = fit_calibrator_from_backtest(bt_df)
        st.session_state.calibrator = cal
        valid = bt_df.dropna(subset=["Correct"])
        acc = float(valid["Correct"].mean() * 100) if len(valid) else 0.0
        brier = float(valid["Brier"].mean()) if len(valid) else 0.25
        mae = float(bt_df["Abs Error"].mean())
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Directional Accuracy", f"{acc:.1f}%")
        m2.metric("Brier", f"{brier:.3f}")
        m3.metric("MAE", f"{mae:.2f}")
        m4.metric("Calibrator", "Fitted" if cal.fitted else "Fallback")
        st.caption("Features rebuilt with GAME_DT < test date only (no future leakage).")
        render_hud_table(bt_df[["Date", "Opp", "Line", "Proj Mean", "Actual", "Error", "P(Over)", "Lean", "Result"]].iloc[::-1])
    render_nav_bar()

# =============================================================================
# PAGE: TOP PICKS / EDGES
# =============================================================================
elif st.session_state.active_page == "edges":
    st.button("Back to Stats", on_click=go_to_stats, key="top_edges_back")
    st.markdown("## Slate Edges & Top DFS Picks")
    st.caption("Same `run_player_mc` engine as the Stats page.")

    slate_edges = get_upcoming_slate(days_ahead=2)
    props_map, feed_diag = get_live_dfs_prop_lines()
    ec1, ec2, ec3, ec4 = st.columns(4)
    with ec1:
        min_edge_prob = st.slider("Min Calibrated Win %", 53.0, 75.0, 57.0, 0.5)
    with ec2:
        min_edge_mins = st.slider("Min Proj Minutes", 14.0, 32.0, 22.0, 1.0)
    with ec3:
        stat_filter = st.multiselect(
            "Markets", ["PTS", "REB", "AST", "PRA", "RA", "3PM", "TOV", "BLK", "STL", "FGA", "3PA", "FPTS"],
            default=["PTS", "REB", "AST", "PRA", "RA", "3PM"],
        )
    with ec4:
        edge_sims = st.selectbox("Sims / player", [5000, 10000, 15000], index=1, key="edges_sims")

    if not slate_edges:
        st.warning("No upcoming games on slate.")
    elif not props_map:
        st.warning(f"No live prop lines. Diagnostics: {feed_diag}")
    else:
        edge_candidates = []
        active_teams = set(slate_edges.keys())
        out_players = set()
        for t_k, inj_list in injuries_map.items():
            for inj in inj_list:
                if any(k in str(inj.get("status", "")).lower() for k in ["out", "doubtful", "suspend"]):
                    out_players.add(normalize_player_key(inj.get("name", "")))
        slate_players = reg_df[reg_df["team_abbreviation"].isin(active_teams)]["athlete_display_name"].unique()
        with st.spinner(f"Scanning {len(slate_players)} slate players..."):
            for idx_p, p_name in enumerate(slate_players):
                p_norm = normalize_player_key(p_name)
                if p_norm in out_players or p_norm not in props_map:
                    continue
                e_row = espn_proj_map.get(p_norm)
                e_proj = {k: e_row[k] for k in CORE_STATS if e_row and k in e_row} if e_row else None
                sim_e = run_player_mc(
                    player_name=p_name, reg_df=reg_df, hist_df=hist_df, slate=slate_edges,
                    injuries_map=injuries_map, ts_df=ts_df, dvp_df=dvp_df,
                    n_sims=edge_sims, seed=7000 + idx_p, espn_proj=e_proj, espn_blend=espn_blend,
                )
                if not sim_e or sim_e.proj_min < min_edge_mins:
                    continue
                for mkt, line_val in props_map[p_norm].items():
                    if mkt not in stat_filter or mkt not in sim_e.sims_by_code:
                        continue
                    side = sim_e.calibrated_side(mkt, float(line_val), st.session_state.calibrator)
                    if side["win_prob"] * 100 >= min_edge_prob:
                        edge_candidates.append({
                            "Player": p_name, "Matchup": sim_e.matchup, "Proj Min": sim_e.proj_min,
                            "Stat": mkt, "Direction": side["direction"], "Line": float(line_val),
                            "Proj Mean": round(side["proj_mean"], 1),
                            "Edge": round(side["edge_pts"], 1),
                            "Sim Prob %": round(side["win_prob"] * 100, 1),
                        })
        edge_candidates.sort(key=lambda x: x["Sim Prob %"], reverse=True)
        if not edge_candidates:
            st.info("No props exceeded the threshold.")
        else:
            em1, em2, em3 = st.columns(3)
            em1.metric("Qualifying Edges", len(edge_candidates))
            em2.metric("Top Play", f"{edge_candidates[0]['Player']} {edge_candidates[0]['Stat']}")
            em3.metric("Top Prob", f"{edge_candidates[0]['Sim Prob %']}%")
            render_hud_table(pd.DataFrame(edge_candidates[:30]))

            if st.button("Snapshot Top Edges Before Tip-Off", key="snap_cal_edges"):
                LOG_FILE = "calibration_log.csv"
                LOG_COLS = ["date", "matchup", "player", "stat", "pick", "line", "win_prob", "result"]
                cal_df = pd.read_csv(LOG_FILE) if os.path.exists(LOG_FILE) else pd.DataFrame(columns=LOG_COLS)
                today_str = datetime.datetime.now(ZoneInfo("America/Chicago")).strftime("%Y-%m-%d")
                new_rows = [{
                    "date": today_str, "matchup": e["Matchup"], "player": e["Player"],
                    "stat": e["Stat"], "pick": e["Direction"], "line": e["Line"],
                    "win_prob": e["Sim Prob %"], "result": "",
                } for e in edge_candidates[:15]]
                combined = pd.concat([cal_df, pd.DataFrame(new_rows)], ignore_index=True)
                combined = combined.drop_duplicates(subset=["date", "player", "stat", "line"], keep="first")
                combined.to_csv(LOG_FILE, index=False)
                st.success(f"Saved {len(new_rows)} pre-game edges.")
    st.caption(f"Board diagnostics: {feed_diag}")
    render_nav_bar()

# =============================================================================
# PAGE: FANTASY / PROP LINES
# =============================================================================
elif st.session_state.active_page == "fantasy":
    st.button("Back to Stats", on_click=go_to_stats, key="top_fan_back")
    st.markdown("## Live DFS Prop Lines")
    dfs_props_map, feed_diag = get_live_dfs_prop_lines()
    all_searchable = sorted({k.title() for k in dfs_props_map.keys()} | {player_name})
    selected_fantasy = st.selectbox("Search Player", options=all_searchable, index=0)
    st.caption(f"Board: {len(dfs_props_map)} players — {feed_diag}")
    p_key = normalize_player_key(selected_fantasy)
    player_props = dfs_props_map.get(p_key, {})
    if player_props:
        cols = st.columns(6)
        for i, k in enumerate(["PTS", "PRA", "REB", "AST", "RA", "3PM"]):
            cols[i].metric(k, player_props.get(k, "—"))
        render_hud_table(pd.DataFrame([{**{"PLAYER": selected_fantasy}, **{k: player_props.get(k, "—") for k in player_props}}]))
        # Model vs line using SAME engine
        sim_f = run_player_mc(
            player_name=selected_fantasy if selected_fantasy in player_list else player_name,
            reg_df=reg_df, hist_df=hist_df, slate=slate, injuries_map=injuries_map,
            ts_df=ts_df, dvp_df=dvp_df, n_sims=10000, seed=99, espn_blend=espn_blend,
        )
        if sim_f:
            st.markdown("### Model vs Live Line (unified engine)")
            cmp_rows = []
            for mkt, line in player_props.items():
                if mkt in sim_f.sims_by_code:
                    side = sim_f.calibrated_side(mkt, float(line), st.session_state.calibrator)
                    cmp_rows.append({
                        "Market": mkt, "Line": line, "Model": round(side["proj_mean"], 1),
                        "Edge": round(side["edge_pts"], 1), "Lean": side["direction"],
                        "Win %": round(side["win_prob"] * 100, 1),
                    })
            if cmp_rows:
                render_hud_table(pd.DataFrame(cmp_rows))
    else:
        st.info(f"No lines posted for {selected_fantasy}.")
    render_nav_bar()
