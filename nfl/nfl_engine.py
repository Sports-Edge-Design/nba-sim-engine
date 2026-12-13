import streamlit as st
import pandas as pd
import plotly.graph_objects as go
from nfl.nfl_data import load_nfl_team_metrics, load_nfl_player_metrics
from nfl.nfl_math import run_nfl_monte_carlo, run_nfl_player_monte_carlo


def run_nfl_suite():
    st.markdown(
        "<h1 style='font-family:Orbitron,sans-serif;color:#38bdf8;margin-bottom:0;'>🏈 NFL MONTE CARLO ENGINE</h1>"
        "<p style='color:#94a3b8;margin-top:4px;'>Team Matchup & Player Prop Vectorized Simulator</p>",
        unsafe_allow_html=True,
    )

    with st.sidebar:
        st.header("⚙️ Simulation Controls")
        season = st.selectbox("Data Season", [2026, 2025, 2024], index=0, key="nfl_season")
        n_sims = st.select_slider("Simulations", options=[2500, 5000, 10000, 25000, 50000], value=10000, key="nfl_nsims")
        hfa = st.slider("Home Field Advantage (pts)", 0.0, 4.0, 1.8, 0.1, key="nfl_hfa")
        seed = st.number_input("Random Seed", min_value=1, max_value=99999, value=42, step=1, key="nfl_seed")

    df_teams = load_nfl_team_metrics(season=season)
    df_players = load_nfl_player_metrics(season=season)
    team_list = df_teams["team"].tolist()

    tab_game, tab_player = st.tabs(["🏈 Game Matchup Simulator", "🎯 Player Prop Simulator"])

    # ================= TAB 1: GAME MATCHUP =================
    with tab_game:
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

    # ================= TAB 2: PLAYER PROP SIMULATOR =================
    with tab_player:
        p_col1, p_col2, p_col3 = st.columns([2, 1, 1])
        player_options = ["Custom Player"] + df_players["player"].tolist()
        with p_col1:
            selected_player = st.selectbox("Select NFL Player", player_options, index=1 if len(player_options) > 1 else 0, key="nfl_player_select")
        with p_col2:
            opp_team = st.selectbox("Opponent Defense", team_list, index=team_list.index("KC"), key="nfl_player_opp")
        with p_col3:
            usage_boost = st.slider("Usage / Volume Multiplier", 0.70, 1.35, 1.00, 0.05, key="nfl_player_usage")

        if selected_player != "Custom Player":
            prow = df_players[df_players["player"] == selected_player].iloc[0]
            default_pos = prow["pos"]
            default_pass_yds = float(round(prow["pass_yds"], 1))
            default_pass_tds = float(round(prow["pass_tds"], 2))
            default_rush_yds = float(round(prow["rush_yds"], 1))
            default_rec = float(round(prow["rec"], 1))
            default_rec_yds = float(round(prow["rec_yds"], 1))
            default_tds = float(round(prow["tds"], 2))
        else:
            default_pos = "WR"
            default_pass_yds, default_pass_tds = 0.0, 0.0
            default_rush_yds, default_rec, default_rec_yds, default_tds = 5.0, 5.5, 72.0, 0.50

        opp_def_epa = float(df_teams[df_teams["team"] == opp_team].iloc[0]["def_epa"])

        with st.expander("🎛️ Player Per-Game Stat Inputs & Prop Line", expanded=True):
            i1, i2, i3, i4 = st.columns(4)
            with i1:
                pos = st.selectbox("Position", ["QB", "RB", "WR", "TE"], index=["QB", "RB", "WR", "TE"].index(default_pos), key="nfl_p_pos")
                pass_yds_in = st.number_input("Pass Yds / Game", 0.0, 450.0, default_pass_yds, 2.5, key="nfl_p_pass_yds")
                pass_tds_in = st.number_input("Pass TDs / Game", 0.0, 5.0, default_pass_tds, 0.1, key="nfl_p_pass_tds")
            with i2:
                rush_yds_in = st.number_input("Rush Yds / Game", 0.0, 200.0, default_rush_yds, 1.5, key="nfl_p_rush_yds")
                rec_in = st.number_input("Receptions / Game", 0.0, 15.0, default_rec, 0.2, key="nfl_p_rec")
            with i3:
                rec_yds_in = st.number_input("Rec Yds / Game", 0.0, 200.0, default_rec_yds, 1.5, key="nfl_p_rec_yds")
                tds_in = st.number_input("Rush+Rec TDs / Game", 0.0, 3.0, default_tds, 0.05, key="nfl_p_tds")
            with i4:
                prop_options = [
                    "Passing Yards",
                    "Passing TDs",
                    "Rushing Yards",
                    "Receptions",
                    "Receiving Yards",
                    "Rush + Rec Yards",
                    "Anytime TD (0.5)",
                    "Fantasy Points (PPR)",
                ]
                default_prop_idx = 0 if pos == "QB" else (2 if pos == "RB" else 4)
                prop_stat = st.selectbox("Target Prop Market", prop_options, index=default_prop_idx, key="nfl_p_prop_stat")
                auto_line = (
                    round(pass_yds_in) - 0.5 if prop_stat == "Passing Yards"
                    else round(rush_yds_in) - 0.5 if prop_stat == "Rushing Yards"
                    else round(rec_in) - 0.5 if prop_stat == "Receptions"
                    else round(rec_yds_in) - 0.5 if prop_stat == "Receiving Yards"
                    else 0.5
                )
                prop_line = st.number_input("Sportsbook Prop Line", 0.0, 450.0, float(max(0.5, auto_line)), 0.5, key="nfl_p_prop_line")

        p_res = run_nfl_player_monte_carlo(
            position=pos,
            pass_yds_pg=pass_yds_in,
            pass_tds_pg=pass_tds_in,
            rush_yds_pg=rush_yds_in,
            rec_pg=rec_in,
            rec_yds_pg=rec_yds_in,
            tds_pg=tds_in,
            opp_def_epa=opp_def_epa,
            usage_boost=usage_boost,
            prop_line=prop_line,
            prop_stat=prop_stat,
            n_sims=n_sims,
            seed=int(seed),
        )

        st.divider()
        pm1, pm2, pm3, pm4 = st.columns(4)
        pm1.metric(f"Projected {prop_stat}", f"{p_res['target_mean']:.1f}", f"Median: {p_res['target_median']:.1f}")
        pm2.metric(f"Over {prop_line:.1f} Prob", f"{p_res['over_prob']*100:.1f}%", f"Under: {p_res['under_prob']*100:.1f}%")
        pm3.metric("Floor / Ceiling (P10–P90)", f"{p_res['p10']:.1f} – {p_res['p90']:.1f}", f"vs {opp_team} Def ({opp_def_epa:+.3f})")
        pm4.metric("Projected PPR Fantasy", f"{p_res['ppr_mean']:.1f} pts", f"TDs: {p_res['tds_mean'] + p_res['pass_tds_mean']:.2f}")

        # Full Simulated Box Score Summary Table
        box_df = pd.DataFrame([{
            "Player": selected_player,
            "Pos": pos,
            "Pass Yds": round(p_res["pass_yds_mean"], 1),
            "Pass TDs": round(p_res["pass_tds_mean"], 2),
            "Rush Yds": round(p_res["rush_yds_mean"], 1),
            "Receptions": round(p_res["rec_mean"], 1),
            "Rec Yds": round(p_res["rec_yds_mean"], 1),
            "Rush+Rec TDs": round(p_res["tds_mean"], 2),
            "PPR Pts": round(p_res["ppr_mean"], 1),
        }])
        st.dataframe(box_df, use_container_width=True, hide_index=True)

        fig_prop = go.Figure()
        fig_prop.add_trace(go.Histogram(x=p_res["target_dist"], nbinsx=40, marker_color="#38bdf8", opacity=0.85, name=prop_stat))
        fig_prop.add_vline(x=prop_line, line_dash="dash", line_color="#10b981", annotation_text=f"Line ({prop_line:.1f})")
        fig_prop.update_layout(
            title=f"{selected_player} — {prop_stat} Simulation Distribution ({n_sims:,} runs)",
            xaxis_title=prop_stat,
            yaxis_title="Simulated Games",
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(15,23,42,0.6)",
        )
        st.plotly_chart(fig_prop, use_container_width=True, key="nfl_player_prop_chart")
