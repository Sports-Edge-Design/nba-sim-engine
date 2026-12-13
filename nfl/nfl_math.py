import numpy as np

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
    """Vectorized NFL team matchup Monte Carlo simulator."""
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
    usage_boost: float = 1.0,
    prop_line: float = 65.5,
    prop_stat: str = "Receiving Yards",
    n_sims: int = 10000,
    seed: int = 42,
) -> dict:
    """
    Simulates player-level NFL box score distributions across n_sims games,
    adjusted for opponent defensive EPA/play and custom usage multipliers.
    """
    rng = np.random.default_rng(seed)

    # Opponent defensive adjustment: positive opp_def_epa means weaker defense (+yards)
    matchup_mult = np.clip(1.0 + (opp_def_epa * 0.85), 0.78, 1.25) * usage_boost

    # Passing Yards (QB)
    mu_pass = max(0.0, pass_yds_pg * matchup_mult)
    sim_pass_yds = np.maximum(0.0, rng.normal(loc=mu_pass, scale=max(18.0, mu_pass * 0.28), size=n_sims))

    # Passing TDs (Poisson-gamma style variance)
    mu_pass_td = max(0.0, pass_tds_pg * matchup_mult)
    sim_pass_tds = rng.poisson(lam=mu_pass_td, size=n_sims).astype(float)

    # Rushing Yards (RB / QB)
    mu_rush = max(0.0, rush_yds_pg * matchup_mult)
    sim_rush_yds = np.maximum(0.0, rng.normal(loc=mu_rush, scale=max(8.0, mu_rush * 0.42), size=n_sims))

    # Receptions (WR / TE / RB)
    mu_rec = max(0.0, rec_pg * matchup_mult)
    sim_rec = np.maximum(0.0, np.round(rng.normal(loc=mu_rec, scale=max(1.1, mu_rec * 0.36), size=n_sims)))

    # Receiving Yards (WR / TE / RB)
    mu_rec_yds = max(0.0, rec_yds_pg * matchup_mult)
    sim_rec_yds = np.maximum(0.0, rng.normal(loc=mu_rec_yds, scale=max(12.0, mu_rec_yds * 0.44), size=n_sims))

    # Anytime Rush+Rec TDs
    mu_td = max(0.0, tds_pg * matchup_mult)
    sim_tds = rng.poisson(lam=mu_td, size=n_sims).astype(float)

    # Fantasy Points (PPR)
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
        "target_dist": target_dist,
    }
