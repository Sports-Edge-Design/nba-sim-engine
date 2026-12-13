import numpy as np
from scipy.stats import norm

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
    """
    Runs a vectorized NFL Monte Carlo game simulation using EPA/play and play volume.
    Note: Negative defensive EPA/play represents a stronger defense.
    """
    rng = np.random.default_rng(seed)

    # Expected plays per team (NFL average ~62-65 offensive plays)
    home_plays = rng.normal(loc=(home_pace + away_pace) / 2.0, scale=4.5, size=n_sims)
    away_plays = rng.normal(loc=(home_pace + away_pace) / 2.0, scale=4.5, size=n_sims)
    home_plays = np.clip(home_plays, 45, 85)
    away_plays = np.clip(away_plays, 45, 85)

    # Net expected EPA per play for each offense vs opposing defense
    home_net_epa = (home_epa_off + away_epa_def) / 2.0
    away_net_epa = (away_epa_off + home_epa_def) / 2.0

    # Baseline NFL points per play (~0.36 pts/play at 0.00 net EPA) + turnover/explosive variance
    base_ppp = 0.36
    home_sim_epa = rng.normal(loc=home_net_epa, scale=0.14, size=n_sims)
    away_sim_epa = rng.normal(loc=away_net_epa, scale=0.14, size=n_sims)

    home_scores = np.maximum(0, np.round(home_plays * (base_ppp + home_sim_epa) + (home_field_adv / 2.0)))
    away_scores = np.maximum(0, np.round(away_plays * (base_ppp + away_sim_epa) - (home_field_adv / 2.0)))

    margins = home_scores - away_scores  # Positive = Home wins by X
    totals = home_scores + away_scores

    # Win, Cover, and Over/Under probabilities
    home_win_prob = float(np.mean(margins > 0))
    away_win_prob = float(np.mean(margins < 0))
    tie_prob = float(np.mean(margins == 0))

    # Standard spread convention: home spread -3.5 means home must win by > 3.5
    home_cover_prob = float(np.mean((margins + spread_line) > 0))
    away_cover_prob = float(np.mean((margins + spread_line) < 0))

    over_prob = float(np.mean(totals > total_line))
    under_prob = float(np.mean(totals < total_line))

    return {
        "home_mean": float(np.mean(home_scores)),
        "away_mean": float(np.mean(away_scores)),
        "home_median": float(np.median(home_scores)),
        "away_median": float(np.median(away_scores)),
        "projected_margin": float(np.mean(margins)),
        "projected_total": float(np.mean(totals)),
        "home_win_prob": home_win_prob,
        "away_win_prob": away_win_prob,
        "tie_prob": tie_prob,
        "home_cover_prob": home_cover_prob,
        "away_cover_prob": away_cover_prob,
        "over_prob": over_prob,
        "under_prob": under_prob,
        "home_scores": home_scores,
        "away_scores": away_scores,
        "margins": margins,
        "totals": totals,
    }
