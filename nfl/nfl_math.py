import numpy as np
import pandas as pd


def classify_hit_signal(over_prob: float, under_prob: float, min_conf: float = 0.62) -> tuple[str, str, float]:
    if over_prob >= under_prob:
        side = "OVER"
        prob = over_prob
    else:
        side = "UNDER"
        prob = under_prob

    edge = (prob - 0.5238) * 100.0
    if prob >= min_conf:
        tier = "🔥 STRONG HIT"
    elif prob >= 0.56:
        tier = "✅ SOLID LEAN"
    else:
        tier = "⚪ PASS / COIN-FLIP"
    return side, tier, edge


def run_nfl_monte_carlo(
    home_epa_off: float,
    home_epa_def: float,
    away_epa_off: float,
    away_epa_def: float,
    home_pace: float = 63.0,
    away_pace: float = 63.0,
    home_field_adv: float = 1.8,
    spread_line: float = -3.0,
    total_line: float = 45.5,
    n_sims: int = 10000,
    seed: int = 42,
) -> dict:
    rng = np.random.default_rng(seed)

    home_plays = np.clip(rng.normal(loc=(home_pace + away_pace) / 2.0, scale=4.5, size=n_sims), 45, 85)
    away_plays = np.clip(rng.normal(loc=(home_pace + away_pace) / 2.0, scale=4.5, size=n_sims), 45, 85)

    home_net_epa = (home_epa_off + away_epa_def) / 2.0
    away_net_epa = (away_epa_off + home_epa_def) / 2.0

    base_ppp = 0.36
    home_sim_epa = rng.normal(loc=home_net_epa, scale=0.14, size=n_sims)
    away_sim_epa = rng.normal(loc=away_net_epa, scale=0.14, size=n_sims)

    home_scores = np.maximum(0, np.round(home_plays * (base_ppp + home_sim_epa) + (home_field_adv / 2.0)))
    away_scores = np.maximum(0, np.round(away_plays * (base_ppp + away_sim_epa) - (home_field_adv / 2.0)))

    margins = home_scores - away_scores
    totals = home_scores + away_scores

    return {
        "home_mean": float(np.mean(home_scores)),
        "away_mean": float(np.mean(away_scores)),
        "projected_margin": float(np.mean(margins)),
        "projected_total": float(np.mean(totals)),
        "home_win_prob": float(np.mean(margins > 0)),
        "away_win_prob": float(np.mean(margins < 0)),
        "home_cover_prob": float(np.mean((margins + spread_line) > 0)),
        "away_cover_prob": float(np.mean((margins + spread_line) < 0)),
        "over_prob": float(np.mean(totals > total_line)),
        "under_prob": float(np.mean(totals < total_line)),
        "margins": margins,
        "totals": totals,
    }


def run_nfl_player_monte_carlo(
    position: str,
    pass_yds_pg: float = 0.0,
    pass_tds_pg: float = 0.0,
    rush_yds_pg: float = 0.0,
    rec_pg: float = 0.0,
    rec_yds_pg: float = 0.0,
    tds_pg: float = 0.0,
    opp_def_epa: float = 0.0,
    opp_pass_def_epa: float | None = None,
    opp_rush_def_epa: float | None = None,
    usage_boost: float = 1.0,
    prop_line: float = 65.5,
    prop_stat: str = "Receiving Yards",
    n_sims: int = 10000,
    seed: int = 42,
    min_conf: float = 0.62,
    games_played: int = 10,
    team_spread: float = 0.0,
    wind_mph: float = 5.0,
    is_dome: bool = False,
) -> dict:
    rng = np.random.default_rng(seed)

    # 1. Small-sample shrinkage & uncertainty inflation
    sample_weight = np.clip(games_played / 8.0, 0.45, 1.0)
    var_inflation = float(np.sqrt(1.0 + (3.0 / max(1, games_played))))

    pos_priors = {
        "QB": (225.0, 1.4, 18.0, 0.0, 0.0, 0.15),
        "RB": (0.0, 0.0, 58.0, 2.2, 18.0, 0.50),
        "WR": (0.0, 0.0, 1.5, 4.5, 56.0, 0.35),
        "TE": (0.0, 0.0, 0.5, 4.0, 44.0, 0.30),
    }
    p_pass, p_ptd, p_rush, p_rec, p_recy, p_td = pos_priors.get(position, pos_priors["WR"])

    shrunk_pass = sample_weight * pass_yds_pg + (1.0 - sample_weight) * p_pass
    shrunk_ptd = sample_weight * pass_tds_pg + (1.0 - sample_weight) * p_ptd
    shrunk_rush = sample_weight * rush_yds_pg + (1.0 - sample_weight) * p_rush
    shrunk_rec = sample_weight * rec_pg + (1.0 - sample_weight) * p_rec
    shrunk_recy = sample_weight * rec_yds_pg + (1.0 - sample_weight) * p_recy
    shrunk_td = sample_weight * tds_pg + (1.0 - sample_weight) * p_td

    # 2. Weather adjustment
    eff_wind = 0.0 if is_dome else max(0.0, wind_mph)
    wind_pass_mult = 1.0 - np.clip((eff_wind - 13.0) * 0.012, 0.0, 0.18)
    wind_rush_mult = 1.0 + np.clip((eff_wind - 13.0) * 0.008, 0.0, 0.10)

    # 3. Blowout / Game-Script adjustment
    script_rush_mult = np.clip(1.0 + (-team_spread * 0.008), 0.90, 1.12)
    script_pass_mult = np.clip(1.0 + (team_spread * 0.006), 0.92, 1.10)

    # 4. Pass vs. Run Defensive EPA Split
    eff_pass_def = opp_pass_def_epa if opp_pass_def_epa is not None else opp_def_epa
    eff_rush_def = opp_rush_def_epa if opp_rush_def_epa is not None else opp_def_epa

    pass_def_mult = np.clip(1.0 + (eff_pass_def * 0.90), 0.78, 1.26)
    rush_def_mult = np.clip(1.0 + (eff_rush_def * 0.90), 0.78, 1.26)
    overall_def_mult = np.clip(1.0 + (opp_def_epa * 0.85), 0.80, 1.24)

    pass_mult = pass_def_mult * usage_boost * wind_pass_mult * script_pass_mult
    rush_mult = rush_def_mult * usage_boost * wind_rush_mult * script_rush_mult
    rec_mult = pass_def_mult * usage_boost * wind_pass_mult * script_pass_mult

    mu_pass = max(0.0, shrunk_pass * pass_mult)
    sim_pass_yds = np.maximum(0.0, rng.normal(loc=mu_pass, scale=max(18.0, mu_pass * 0.28) * var_inflation, size=n_sims))

    mu_pass_td = max(0.0, shrunk_ptd * pass_mult)
    sim_pass_tds = rng.poisson(lam=mu_pass_td, size=n_sims).astype(float)

    mu_rush = max(0.0, shrunk_rush * rush_mult)
    sim_rush_yds = np.maximum(0.0, rng.normal(loc=mu_rush, scale=max(8.0, mu_rush * 0.42) * var_inflation, size=n_sims))

    mu_rec = max(0.0, shrunk_rec * rec_mult)
    sim_rec = np.maximum(0.0, np.round(rng.normal(loc=mu_rec, scale=max(1.1, mu_rec * 0.36) * var_inflation, size=n_sims)))

    mu_rec_yds = max(0.0, shrunk_recy * rec_mult)
    sim_rec_yds = np.maximum(0.0, rng.normal(loc=mu_rec_yds, scale=max(12.0, mu_rec_yds * 0.44) * var_inflation, size=n_sims))

    mu_td = max(0.0, shrunk_td * overall_def_mult * usage_boost)
    sim_tds = rng.poisson(lam=mu_td, size=n_sims).astype(float)

    sim_ppr = (
        sim_pass_yds * 0.04
        + sim_pass_tds * 4.0
        + sim_rush_yds * 0.10
        + sim_rec * 1.0
        + sim_rec_yds * 0.10
        + sim_tds * 6.0
    )

    stat_map = {
        "Passing Yards": sim_pass_yds,
        "Passing TDs": sim_pass_tds,
        "Rushing Yards": sim_rush_yds,
        "Receptions": sim_rec,
        "Receiving Yards": sim_rec_yds,
        "Rush + Rec Yards": sim_rush_yds + sim_rec_yds,
        "Anytime TD (0.5)": sim_tds,
        "Fantasy Points (PPR)": sim_ppr,
    }
    target_dist = stat_map.get(prop_stat, sim_rec_yds)

    over_prob = float(np.mean(target_dist > prop_line))
    under_prob = float(np.mean(target_dist < prop_line))
    rec_side, hit_tier, edge_pct = classify_hit_signal(over_prob, under_prob, min_conf=min_conf)

    return {
        "pass_yds_mean": float(np.mean(sim_pass_yds)),
        "pass_tds_mean": float(np.mean(sim_pass_tds)),
        "rush_yds_mean": float(np.mean(sim_rush_yds)),
        "rec_mean": float(np.mean(sim_rec)),
        "rec_yds_mean": float(np.mean(sim_rec_yds)),
        "tds_mean": float(np.mean(sim_tds)),
        "ppr_mean": float(np.mean(sim_ppr)),
        "target_mean": float(np.mean(target_dist)),
        "target_median": float(np.median(target_dist)),
        "p10": float(np.percentile(target_dist, 10)),
        "p90": float(np.percentile(target_dist, 90)),
        "over_prob": over_prob,
        "under_prob": under_prob,
        "rec_side": rec_side,
        "hit_tier": hit_tier,
        "edge_pct": edge_pct,
        "target_dist": target_dist,
    }


def run_player_backtest(
    df_logs: pd.DataFrame,
    df_teams: pd.DataFrame,
    prop_stat: str = "Receiving Yards",
    min_conf: float = 0.62,
    n_sims: int = 4000,
    seed: int = 42,
    player_filter: str = "ALL",
) -> pd.DataFrame:
    def_map = df_teams.set_index("team")["def_epa"].to_dict()
    pass_def_map = df_teams.set_index("team")["pass_def_epa"].to_dict() if "pass_def_epa" in df_teams.columns else def_map
    rush_def_map = df_teams.set_index("team")["rush_def_epa"].to_dict() if "rush_def_epa" in df_teams.columns else def_map

    logs = df_logs.copy()
    if player_filter != "ALL":
        logs = logs[logs["player"] == player_filter]

    col_lookup = {
        "Passing Yards": "pass_yds",
        "Rushing Yards": "rush_yds",
        "Receptions": "rec",
        "Receiving Yards": "rec_yds",
    }
    stat_col = col_lookup.get(prop_stat, "rec_yds")

    if prop_stat == "Passing Yards":
        logs = logs[logs["pos"] == "QB"]
    elif prop_stat == "Rushing Yards":
        logs = logs[logs["pos"].isin(["RB", "QB"])]
    elif prop_stat in ("Receptions", "Receiving Yards"):
        logs = logs[logs["pos"].isin(["WR", "TE", "RB"])]

    results = []
    for player, p_df in logs.groupby("player"):
        p_df = p_df.sort_values("week").reset_index(drop=True)
        if len(p_df) < 4:
            continue

        for i in range(3, len(p_df)):
            prior = p_df.iloc[:i]
            row = p_df.iloc[i]

            prior_avg = float(prior[stat_col].mean())
            if prior_avg < 12.0:
                continue
            bench_line = max(0.5, round(prior_avg) - 0.5)
            opp_epa = float(def_map.get(row["opp"], 0.0))
            opp_pass_epa = float(pass_def_map.get(row["opp"], opp_epa))
            opp_rush_epa = float(rush_def_map.get(row["opp"], opp_epa))

            sim = run_nfl_player_monte_carlo(
                position=row["pos"],
                pass_yds_pg=float(prior["pass_yds"].mean()),
                pass_tds_pg=float(prior["pass_tds"].mean()),
                rush_yds_pg=float(prior["rush_yds"].mean()),
                rec_pg=float(prior["rec"].mean()),
                rec_yds_pg=float(prior["rec_yds"].mean()),
                tds_pg=float(prior["tds"].mean()),
                opp_def_epa=opp_epa,
                opp_pass_def_epa=opp_pass_epa,
                opp_rush_def_epa=opp_rush_epa,
                usage_boost=1.0,
                prop_line=bench_line,
                prop_stat=prop_stat,
                n_sims=n_sims,
                seed=seed + i,
                min_conf=min_conf,
                games_played=len(prior),
            )

            actual_val = float(row[stat_col])
            if actual_val == bench_line:
                continue

            pick_side = sim["rec_side"]
            pick_prob = sim["over_prob"] if pick_side == "OVER" else sim["under_prob"]
            hit = (actual_val > bench_line) if pick_side == "OVER" else (actual_val < bench_line)

            actual_over = 1.0 if actual_val > bench_line else 0.0
            brier = (sim["over_prob"] - actual_over) ** 2

            results.append({
                "Week": int(row["week"]),
                "Player": player,
                "Pos": row["pos"],
                "Opp": row["opp"],
                "Stat": prop_stat,
                "Bench Line": bench_line,
                "Projected": round(sim["target_mean"], 1),
                "Actual": round(actual_val, 1),
                "Pick": pick_side,
                "Conf %": round(pick_prob * 100, 1),
                "Qualified": pick_prob >= min_conf,
                "Result": "✅ HIT" if hit else "❌ MISS",
                "Hit_Bool": int(hit),
                "Profit_Units": 0.909 if hit else -1.0,
                "Brier": brier,
            })

    return pd.DataFrame(results)
