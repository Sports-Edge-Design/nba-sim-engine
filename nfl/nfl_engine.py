import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from nfl.nfl_data import load_nfl_team_metrics
from nfl.nfl_math import run_nfl_monte_carlo

def run_nfl_suite():
    st.markdown(
        "<h1 style='font-family:Orbitron,sans-serif;color:#38bdf8;margin-bottom:0;'>🏈 NFL MONTE CARLO ENGINE</h1>"
        "<p style='color:#94a3b8;margin-top:4px;'>EPA/Play & Pace Vectorized Matchup Simulator</p>",
        unsafe_allow_html=True,
    )

    with st.sidebar:
        st.header("⚙️ Simulation Controls")
        season = st.selectbox("Data Season", [2025, 2024], index=0, key="nfl_season")
        n_sims = st.select_slider("Simulations", options=[2500, 5000, 10000, 25000, 50000], value=10000, key="nfl_nsims")
        hfa = st.slider("Home Field Advantage (pts)", 0.0, 4.0, 1.8, 0.1, key="nfl_hfa")
        seed = st.number_input("Random Seed", min_value=1, max_value=99999, value=42, step=1, key="nfl_seed")

    df_teams = load_nfl_team_metrics(season=season)
    team_list = df_teams["team"].tolist()

    col1, col2 = st.columns(2)
    with col1:
        away_team = st.selectbox("Away Team", team_list, index=team_list.index("BUF"), key="nfl_away_team")
    with col2:
        home_team = st.selectbox("Home Team", team_list, index=team_list.index("KC"), key="nfl_home_team")

    away_row = df_teams[df_teams["team"] == away_team].iloc[0]
    home_row = df_teams[df_teams["team"] == home_team].iloc[0]

    with st.expander("🎛️ Fine-Tune Team EPA/Play, Pace & Market Lines", expanded=True):
        c1, c2, c3 = st.columns(3)
        with c1:
            st.subheader(f"{away_team} (Away)")
            away_off = st.number_input("Away Off EPA/play", -0.30, 0.35, float(round(away_row["off_epa"], 3)), 0.005, key="nfl_away_off")
            away_def = st.number_input("Away Def EPA/play", -0.30, 0.35, float(round(away_row["def_epa"], 3)), 0.005, key="nfl_away_def")
            away_pace = st.number_input("Away Plays/Game", 50.0, 75.0, float(round(away_row["pace"], 1)), 0.5, key="nfl_away_pace")
        with c2:
            st.subheader(f"{home_team} (Home)")
            home_off = st.number_input("Home Off EPA/play", -0.30, 0.35, float(round(home_row["off_epa"], 3)), 0.005, key="nfl_home_off")
            home_def = st.number_input("Home Def EPA/play", -0.30, 0.35, float(round(home_row["def_epa"], 3)), 0.005, key="nfl_home_def")
            home_pace = st.number_input("Home Plays/Game", 50.0, 75.0, float(round(home_row["pace"], 1)), 0.5, key="nfl_home_pace")
        with c3:
            st.subheader("📊 Market Lines")
            spread_line = st.number_input(f"Home Spread ({home_team})", -24.5, 24.5, -2.5, 0.5, key="nfl_spread")
            total_line = st.number_input("Game Total (O/U)", 30.0, 68.0, 47.5, 0.5, key="nfl_total")

    res = run_nfl_monte_carlo(
        home_epa_off=home_off,
        home_epa_def=home_def,
        away_epa_off=away_off,
        away_epa_def=away_def,
        home_pace=home_pace,
        away_pace=away_pace,
        home_field_adv=hfa,
        spread_line=spread_line,
        total_line=total_line,
        n_sims=n_sims,
        seed=int(seed),
    )

    st.divider()
    m1, m2, m3, m4 = st.columns(4)
    m1.metric(f"{away_team} Projected Score", f"{res['away_mean']:.1f}", f"{res['away_win_prob']*100:.1f}% Win")
    m2.metric(f"{home_team} Projected Score", f"{res['home_mean']:.1f}", f"{res['home_win_prob']*100:.1f}% Win")
    m3.metric(f"{home_team} Cover ({spread_line:+.1f})", f"{res['home_cover_prob']*100:.1f}%", f"Fair Line: {-res['projected_margin']:+.1f}")
    m4.metric(f"Over {total_line:.1f} Prob", f"{res['over_prob']*100:.1f}%", f"Proj Total: {res['projected_total']:.1f}")

    chart_col1, chart_col2 = st.columns(2)
    with chart_col1:
        fig_margin = go.Figure()
        fig_margin.add_trace(go.Histogram(x=res["margins"], nbinsx=45, marker_color="#38bdf8", opacity=0.85, name="Margin"))
        fig_margin.add_vline(x=-spread_line, line_dash="dash", line_color="#10b981", annotation_text=f"Spread ({-spread_line:+.1f})")
        fig_margin.update_layout(
            title=f"Projected Margin Distribution ({home_team} - {away_team})",
            xaxis_title="Home Margin (pts)",
            yaxis_title="Simulated Games",
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(15,23,42,0.6)",
        )
        st.plotly_chart(fig_margin, use_container_width=True, key="nfl_margin_chart")

    with chart_col2:
        fig_total = go.Figure()
        fig_total.add_trace(go.Histogram(x=res["totals"], nbinsx=45, marker_color="#10b981", opacity=0.85, name="Total"))
        fig_total.add_vline(x=total_line, line_dash="dash", line_color="#38bdf8", annotation_text=f"Total ({total_line:.1f})")
        fig_total.update_layout(
            title="Projected Combined Total Distribution",
            xaxis_title="Total Points",
            yaxis_title="Simulated Games",
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(15,23,42,0.6)",
        )
        st.plotly_chart(fig_total, use_container_width=True, key="nfl_total_chart")
