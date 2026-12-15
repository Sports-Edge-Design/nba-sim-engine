import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from nfl.nfl_data import (
    load_nfl_team_metrics,
    load_nfl_player_metrics,
    load_nfl_weekly_logs,
    load_nfl_slate_context,
    load_nfl_injury_report,
    load_auto_baseline_lines,
    load_espn_nfl_live_injuries,
)
from nfl.nfl_math import run_nfl_monte_carlo, run_nfl_player_monte_carlo, run_player_backtest


def _dfs_round(val: float) -> float:
    return max(0.5, float(np.floor(val)) + 0.5)


@st.cache_data(ttl=900)
def build_nfl_slate_edges(
    df_players: pd.DataFrame,
    df_teams: pd.DataFrame,
    df_logs: pd.DataFrame,
    df_slate: pd.DataFrame,
    df_inj: pd.DataFrame,
    live_lines: dict,
    n_sims: int = 10000,
    seed: int = 42,
) -> pd.DataFrame:
    if df_players.empty or df_slate.empty:
        return pd.DataFrame()

    def_map = df_teams.set_index("team")["def_epa"].to_dict()
    pass_def_map = df_teams.set_index("team")["pass_def_epa"].to_dict()
    rush_def_map = df_teams.set_index("team")["rush_def_epa"].to_dict()

    team_ctx = {}
    for _, srow in df_slate.iterrows():
        away, home = srow["away"], srow["home"]
        spread_h = float(srow.get("spread_home", 0.0))
        wind = float(srow.get("wind", 6.0))
        is_dome = str(srow.get("roof", "outdoors")).lower() in ("dome", "closed")
        team_ctx[away] = {
            "opp": home,
            "matchup": f"{away} @ {home}",
            "spread": -spread_h,
            "wind": wind,
            "is_dome": is_dome,
        }
        team_ctx[home] = {
            "opp": away,
            "matchup": f"{away} @ {home}",
            "spread": spread_h,
            "wind": wind,
            "is_dome": is_dome,
        }

    out_players = set()
    questionable_players = set()
    team_wr_boost = {}
    team_rb_boost = {}

    if not df_inj.empty:
        for _, irow in df_inj.iterrows():
            status = str(irow["status"]).strip().lower()
            pname = str(irow["player"]).strip()
            t = str(irow["team"]).strip()
            p_pos = str(irow["pos"]).strip()
            if status in ("out", "ir", "injured reserve", "doubtful", "suspended"):
                out_players.add(pname)
                match_p = df_players[(df_players["player"] == pname) & (df_players["team"] == t)]
                if not match_p.empty:
                    if p_pos in ("WR", "TE") and float(match_p.iloc[0]["rec_yds"]) >= 55.0:
                        team_wr_boost[t] = min(1.22, team_wr_boost.get(t, 1.0) + 0.14)
                    elif p_pos == "RB" and float(match_p.iloc[0]["rush_yds"]) >= 55.0:
                        team_rb_boost[t] = min(1.24, team_rb_boost.get(t, 1.0) + 0.16)
            elif status == "questionable":
                questionable_players.add(pname)

    logs_sorted = df_logs.sort_values(["player", "week"]).copy()
    logs_sorted["rush_rec"] = logs_sorted["rush_yds"] + logs_sorted["rec_yds"]
    logs_sorted["fantasy"] = (
        logs_sorted["pass_yds"] * 0.04
        + logs_sorted["pass_tds"] * 4.0
        + logs_sorted["rush_yds"] * 0.10
        + logs_sorted["rec"] * 1.0
        + logs_sorted["rec_yds"] * 0.10
        + logs_sorted["tds"] * 6.0
    )

    rows = []
    for idx, prow in df_players.iterrows():
        team = prow["team"]
        player = prow["player"]
        if team not in team_ctx or player in out_players:
            continue

        pos = prow["pos"]
        p_logs = logs_sorted[logs_sorted["player"] == player]
        games_played = len(p_logs)
        if games_played < 3:
            continue

        if pos == "QB" and prow["pass_yds"] < 165.0:
            continue
        if pos == "RB" and (prow["rush_yds"] + prow["rec_yds"]) < 42.0:
            continue
        if pos in ("WR", "TE") and prow["rec_yds"] < 32.0:
            continue

        ctx = team_ctx[team]
        opp = ctx["opp"]
        opp_def_epa = float(def_map.get(opp, 0.0))
        opp_pass_def = float(pass_def_map.get(opp, opp_def_epa))
        opp_rush_def = float(rush_def_map.get(opp, opp_def_epa))

        usage_mult = 1.0
        tags = []
        if pos in ("WR", "TE") and team in team_wr_boost:
            usage_mult *= team_wr_boost[team]
            tags.append(f"+{int((team_wr_boost[team]-1)*100)}% WR1 Out")
        elif pos == "RB" and team in team_rb_boost:
            usage_mult *= team_rb_boost[team]
            tags.append(f"+{int((team_rb_boost[team]-1)*100)}% RB1 Out")

        if pos in ("QB", "WR", "TE") and abs(opp_pass_def) >= 0.05:
            tags.append(f"PassDef {opp_pass_def:+.2f}")
        elif pos == "RB" and abs(opp_rush_def) >= 0.05:
            tags.append(f"RushDef {opp_rush_def:+.2f}")

        if player in questionable_players:
            usage_mult *= 0.93
            tags.append("Q-Tag")
        if not ctx["is_dome"] and ctx["wind"] >= 15.0:
            tags.append(f"💨 {int(ctx['wind'])}mph")
        if ctx["spread"] <= -7.0:
            tags.append(f"Fav {ctx['spread']:+.1f}")
        elif ctx["spread"] >= 7.0:
            tags.append(f"Dog +{ctx['spread']:.1f}")
        if games_played < 6:
            tags.append(f"LowSample({games_played}g)")

        recent5 = p_logs.tail(5)
        l10 = p_logs.tail(10)

        blend_pass_yds = 0.55 * float(prow["pass_yds"]) + 0.45 * float(recent5["pass_yds"].mean())
        blend_pass_tds = 0.55 * float(prow["pass_tds"]) + 0.45 * float(recent5["pass_tds"].mean())
        blend_rush_yds = 0.55 * float(prow["rush_yds"]) + 0.45 * float(recent5["rush_yds"].mean())
        blend_rec = 0.55 * float(prow["rec"]) + 0.45 * float(recent5["rec"].mean())
        blend_rec_yds = 0.55 * float(prow["rec_yds"]) + 0.45 * float(recent5["rec_yds"].mean())
        blend_tds = 0.55 * float(prow["tds"]) + 0.45 * float(recent5["tds"].mean())

        markets = []
        if pos == "QB":
            markets.append(("PASS YDS", "Passing Yards", _dfs_round(prow["pass_yds"]), "pass_yds"))
            if prow["pass_tds"] >= 1.1:
                markets.append(("PASS TDS", "Passing TDs", 1.5, "pass_tds"))
            if prow["rush_yds"] >= 18.0:
                markets.append(("RUSH YDS", "Rushing Yards", _dfs_round(prow["rush_yds"]), "rush_yds"))
            markets.append(("FANTASY", "Fantasy Points (PPR)", _dfs_round(p_logs["fantasy"].mean()), "fantasy"))
        elif pos == "RB":
            if prow["rush_yds"] >= 35.0:
                markets.append(("RUSH YDS", "Rushing Yards", _dfs_round(prow["rush_yds"]), "rush_yds"))
            markets.append(("RUSH+REC", "Rush + Rec Yards", _dfs_round(prow["rush_yds"] + prow["rec_yds"]), "rush_rec"))
            if prow["rec"] >= 2.2:
                markets.append(("REC", "Receptions", _dfs_round(prow["rec"]), "rec"))
            markets.append(("FANTASY", "Fantasy Points (PPR)", _dfs_round(p_logs["fantasy"].mean()), "fantasy"))
        else:
            markets.append(("REC YDS", "Receiving Yards", _dfs_round(prow["rec_yds"]), "rec_yds"))
            if prow["rec"] >= 2.8:
                markets.append(("REC", "Receptions", _dfs_round(prow["rec"]), "rec"))
            markets.append(("FANTASY", "Fantasy Points (PPR)", _dfs_round(p_logs["fantasy"].mean()), "fantasy"))

        for short_stat, full_stat, est_line, log_col in markets:
            live_val = live_lines.get((player.lower(), short_stat))
            if live_val is not None:
                line_val = live_val
                line_src = "LIVE API"
            else:
                line_val = est_line
                line_src = "MODEL EST"

            sim = run_nfl_player_monte_carlo(
                position=pos,
                pass_yds_pg=blend_pass_yds,
                pass_tds_pg=blend_pass_tds,
                rush_yds_pg=blend_rush_yds,
                rec_pg=blend_rec,
                rec_yds_pg=blend_rec_yds,
                tds_pg=blend_tds,
                opp_def_epa=opp_def_epa,
                opp_pass_def_epa=opp_pass_def,
                opp_rush_def_epa=opp_rush_def,
                usage_boost=usage_mult,
                prop_line=float(line_val),
                prop_stat=full_stat,
                n_sims=n_sims,
                seed=int(seed + idx),
                games_played=games_played,
                team_spread=ctx["spread"],
                wind_mph=ctx["wind"],
                is_dome=ctx["is_dome"],
            )

            over_p = sim["over_prob"]
            under_p = sim["under_prob"]
            if over_p >= under_p:
                direction = "OVER"
                raw_prob = over_p
                l10_hit = (l10[log_col] > line_val).mean() * 100.0
            else:
                direction = "UNDER"
                raw_prob = under_p
                l10_hit = (l10[log_col] < line_val).mean() * 100.0

            cal_prob = 0.50 + 0.42 * (raw_prob - 0.50)
            sim_prob = float(np.clip(cal_prob * 100.0, 50.0, 68.0))
            proj_mean = sim["target_mean"]
            edge_val = proj_mean - line_val
            context_str = " | ".join(tags) if tags else "Normal"

            rows.append({
                "PLAYER": player,
                "MATCHUP": ctx["matchup"],
                "STAT": short_stat,
                "DIRECTION": direction,
                "LINE": round(float(line_val), 1),
                "SOURCE": line_src,
                "PROJ MEAN": round(float(proj_mean), 1),
                "EDGE": round(float(edge_val), 1),
                "SIM PROB %": round(float(sim_prob), 1),
                "L10 HIT %": f"{int(round(l10_hit))}%",
                "CONTEXT": context_str,
            })

    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).sort_values("SIM PROB %", ascending=False).reset_index(drop=True)


def run_nfl_suite():
    with st.sidebar:
        st.header("⚙️ NFL Engine Controls")
        if st.button("🔄 Refresh Live Rosters & Injuries", use_container_width=True, key="nfl_force_refresh"):
            st.cache_data.clear()
            st.rerun()

        season = st.selectbox("Data Season", [2026, 2025, 2024], index=0, key="nfl_season")
        hfa = st.slider("Home Field Advantage (pts)", 0.0, 4.0, 1.8, 0.1, key="nfl_hfa")
        seed = st.number_input("Random Seed", min_value=1, max_value=99999, value=42, step=1, key="nfl_seed")

    df_teams = load_nfl_team_metrics(season=season)
    df_players = load_nfl_player_metrics(season=season)
    df_logs = load_nfl_weekly_logs(season=season)
    df_slate = load_nfl_slate_context(season=season)

    df_inj = load_espn_nfl_live_injuries()
    if df_inj.empty:
        df_inj = load_nfl_injury_report(season=season)

    live_lines = load_auto_baseline_lines(season=season)
    team_list = df_teams["team"].tolist()

    slate_week = int(df_slate["week"].iloc[0]) if (not df_slate.empty and "week" in df_slate.columns) else "Current"
    live_status = f"🟢 Auto-Synced Baseline Lines & Live ESPN Injuries ({len(live_lines)} player benchmarks)"
 st.markdown("<div style='height: 18px;'></div>", unsafe_allow_html=True)

    nfl_page = st.radio(]
        "NFL View",
        [
            "⚡ Slate Edges & Top DFS Picks",
            "🏈 Game Matchup Simulator",
            "🎯 Single Player Prop Lab",
            "📈 Historical Backtest",
        ],
        horizontal=True,
        label_visibility="collapsed",
        key="nfl_nav_page",
    )
    sims_per_prop = st.session_state.get("nfl_edge_nsims", 10000)
    st.divider()

    # ================= TAB 1: SLATE EDGES & TOP DFS PICKS =================
    if nfl_page == "⚡ Slate Edges & Top DFS Picks":
        st.markdown(
            f"<h1 style='font-family:Orbitron,sans-serif;color:#f8fafc;margin-bottom:4px;'>⚡ Week {slate_week} Slate Edges & Research Picks</h1>"
            f"<p style='color:#94a3b8;margin-top:0;'>{live_status} • For quantitative research purposes only</p>",
            unsafe_allow_html=True,
        )

        ctrl1, ctrl2, ctrl3 = st.columns([1.2, 2.2, 1.2])
        with ctrl1:
            min_prob = st.slider("Min Sim Win Probability (%)", 50, 85, 58, 1, key="nfl_edge_min_prob")
        with ctrl2:
            all_markets = ["PASS YDS", "PASS TDS", "RUSH YDS", "REC YDS", "REC", "RUSH+REC", "FANTASY"]
            selected_markets = st.multiselect(
                "Filter Markets",
                options=all_markets,
                default=all_markets,
                key="nfl_edge_markets",
            )
        with ctrl3:
            sims_per_prop = st.selectbox(
                "Simulations per Prop",
                options=[2500, 5000, 10000, 25000],
                index=2,
                key="nfl_edge_nsims",
            )

        edges_df = build_nfl_slate_edges(
            df_players=df_players,
            df_teams=df_teams,
            df_logs=df_logs,
            df_slate=df_slate,
            df_inj=df_inj,
            live_lines=live_lines,
            n_sims=int(sims_per_prop),
            seed=int(seed),
        )

        if not edges_df.empty:
            filtered = edges_df[
                (edges_df["SIM PROB %"] >= float(min_prob))
                & (edges_df["STAT"].isin(selected_markets))
            ].reset_index(drop=True)
        else:
            filtered = pd.DataFrame()

        k1, k2, k3, k4 = st.columns(4)
        qual_count = len(filtered)
        k1.metric("Qualifying Edges", f"{qual_count}")

        if qual_count > 0:
            top_row = filtered.iloc[0]
            top_label = f"{top_row['PLAYER']} ({top_row['STAT']})"
            top_sub = f"{top_row['DIRECTION']} {top_row['LINE']} ({top_row['SIM PROB %']:.1f}%)"
            lock_count = int((filtered["SIM PROB %"] >= 62.0).sum())
            over_count = int((filtered["DIRECTION"] == "OVER").sum())
            under_count = int((filtered["DIRECTION"] == "UNDER").sum())
        else:
            top_label = "None"
            top_sub = "Lower filter %"
            lock_count = 0
            over_count, under_count = 0, 0

        k2.metric("Top Edge Play", top_label, top_sub)
        k3.metric("62%+ Lock Plays", f"{lock_count}")
        k4.metric("Over / Under Split", f"{over_count}O / {under_count}U")

        st.markdown("### 🔥 Highest-Probability Slate Edges")
        if not filtered.empty:
            st.dataframe(filtered, use_container_width=True, height=560, hide_index=True)
            csv_edges = filtered.to_csv(index=False).encode("utf-8")
            st.download_button("⬇️ Export Slate Edges (CSV)", csv_edges, "nfl_slate_edges.csv", "text/csv", key="nfl_edges_csv")
        else:
            st.info("No props match the current probability and market filters. Lower **Min Sim Win Probability (%)** or select more markets.")

    # ================= TAB 2: GAME MATCHUP SIMULATOR =================
    elif nfl_page == "🏈 Game Matchup Simulator":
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
            n_sims=int(sims_per_prop),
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

    # ================= TAB 3: SINGLE PLAYER PROP LAB =================
    elif nfl_page == "🎯 Single Player Prop Lab":
        p_col1, p_col2, p_col3 = st.columns([2, 1, 1])
        player_options = ["Custom Player"] + (df_players["player"].tolist() if not df_players.empty else [])
        with p_col1:
            selected_player = st.selectbox("Select NFL Player", player_options, index=1 if len(player_options) > 1 else 0, key="nfl_player_select")
        with p_col2:
            opp_team = st.selectbox("Opponent Defense", team_list, index=team_list.index("BAL"), key="nfl_player_opp")
        with p_col3:
            usage_boost = st.slider("Injury / Depth Chart Usage Boost", 0.70, 1.35, 1.00, 0.05, key="nfl_player_usage")

        if selected_player != "Custom Player" and not df_players.empty:
            prow = df_players[df_players["player"] == selected_player].iloc[0]
            default_pos = prow["pos"]
            default_games = int(prow["games"])
            default_pass_yds = float(round(prow["pass_yds"], 1))
            default_pass_tds = float(round(prow["pass_tds"], 2))
            default_rush_yds = float(round(prow["rush_yds"], 1))
            default_rec = float(round(prow["rec"], 1))
            default_rec_yds = float(round(prow["rec_yds"], 1))
            default_tds = float(round(prow["tds"], 2))
        else:
            default_pos, default_games = "WR", 10
            default_pass_yds, default_pass_tds = 0.0, 0.0
            default_rush_yds, default_rec, default_rec_yds, default_tds = 5.0, 5.5, 72.0, 0.50

        opp_row = df_teams[df_teams["team"] == opp_team].iloc[0]
        opp_def_epa = float(opp_row["def_epa"])
        default_pass_def = float(round(opp_row["pass_def_epa"], 3))
        default_rush_def = float(round(opp_row["rush_def_epa"], 3))

        with st.expander("🎛️ Player Baselines, Pass/Run Def Split, Weather & Game Script", expanded=True):
            i1, i2, i3, i4 = st.columns(4)
            with i1:
                pos = st.selectbox("Position", ["QB", "RB", "WR", "TE"], index=["QB", "RB", "WR", "TE"].index(default_pos), key="nfl_p_pos")
                pass_yds_in = st.number_input("Pass Yds / Game", 0.0, 450.0, default_pass_yds, 2.5, key="nfl_p_pass_yds")
                pass_tds_in = st.number_input("Pass TDs / Game", 0.0, 5.0, default_pass_tds, 0.1, key="nfl_p_pass_tds")
                games_in = st.number_input("Games Played (Sample Size)", 1, 17, default_games, 1, key="nfl_p_games")
            with i2:
                rush_yds_in = st.number_input("Rush Yds / Game", 0.0, 200.0, default_rush_yds, 1.5, key="nfl_p_rush_yds")
                rec_in = st.number_input("Receptions / Game", 0.0, 15.0, default_rec, 0.2, key="nfl_p_rec")
                pass_def_in = st.number_input(f"{opp_team} Pass Def EPA/play", -0.30, 0.30, default_pass_def, 0.01, key="nfl_p_pass_def")
                rush_def_in = st.number_input(f"{opp_team} Rush Def EPA/play", -0.30, 0.30, default_rush_def, 0.01, key="nfl_p_rush_def")
            with i3:
                rec_yds_in = st.number_input("Rec Yds / Game", 0.0, 200.0, default_rec_yds, 1.5, key="nfl_p_rec_yds")
                tds_in = st.number_input("Rush+Rec TDs / Game", 0.0, 3.0, default_tds, 0.05, key="nfl_p_tds")
                team_spread_in = st.number_input("Team Spread (-Fav / +Dog)", -21.0, 21.0, -3.0, 0.5, key="nfl_p_spread")
                wind_in = st.number_input("Wind Speed (mph)", 0.0, 45.0, 6.0, 1.0, key="nfl_p_wind")
                is_dome_in = st.checkbox("Indoor / Dome Stadium", value=False, key="nfl_p_dome")
            with i4:
                prop_options = [
                    "Passing Yards",
                    "Passing TDs",
                    "Rushing Yards",
                    "Receptions",
                    "Receiving Yards",
                    "Rush + Rec Yards",
                    "Fantasy Points (PPR)",
                ]
                default_prop_idx = 0 if pos == "QB" else (2 if pos == "RB" else 4)
                prop_stat = st.selectbox("Target Prop Market", prop_options, index=default_prop_idx, key="nfl_p_prop_stat")
                auto_line = (
                    _dfs_round(pass_yds_in) if prop_stat == "Passing Yards"
                    else _dfs_round(rush_yds_in) if prop_stat == "Rushing Yards"
                    else _dfs_round(rec_in) if prop_stat == "Receptions"
                    else _dfs_round(rec_yds_in) if prop_stat == "Receiving Yards"
                    else 1.5
                )
                prop_line = st.number_input("Market Prop Line", 0.0, 450.0, float(max(0.5, auto_line)), 0.5, key="nfl_p_prop_line")

        p_res = run_nfl_player_monte_carlo(
            position=pos,
            pass_yds_pg=pass_yds_in,
            pass_tds_pg=pass_tds_in,
            rush_yds_pg=rush_yds_in,
            rec_pg=rec_in,
            rec_yds_pg=rec_yds_in,
            tds_pg=tds_in,
            opp_def_epa=opp_def_epa,
            opp_pass_def_epa=float(pass_def_in),
            opp_rush_def_epa=float(rush_def_in),
            usage_boost=usage_boost,
            prop_line=prop_line,
            prop_stat=prop_stat,
            n_sims=int(sims_per_prop),
            seed=int(seed),
            min_conf=min_prob / 100.0,
            games_played=int(games_in),
            team_spread=float(team_spread_in),
            wind_mph=float(wind_in),
            is_dome=bool(is_dome_in),
        )

        st.divider()
        pm1, pm2, pm3, pm4 = st.columns(4)
        pm1.metric(f"Projected {prop_stat}", f"{p_res['target_mean']:.1f}", f"Median: {p_res['target_median']:.1f}")
        pm2.metric(f"Over / Under ({prop_line:.1f})", f"O: {p_res['over_prob']*100:.1f}% | U: {p_res['under_prob']*100:.1f}%", f"Edge vs -110: {p_res['edge_pct']:+.1f}%")
        pm3.metric("Hit Signal Grade", f"{p_res['hit_tier']}", f"Lean: {p_res['rec_side']} {prop_line:.1f}")
        pm4.metric("Floor / Ceiling (P10–P90)", f"{p_res['p10']:.1f} – {p_res['p90']:.1f}", f"PPR: {p_res['ppr_mean']:.1f} pts")

        fig_prop = go.Figure()
        fig_prop.add_trace(go.Histogram(x=p_res["target_dist"], nbinsx=40, marker_color="#38bdf8", opacity=0.85, name=prop_stat))
        fig_prop.add_vline(x=prop_line, line_dash="dash", line_color="#10b981", annotation_text=f"Line ({prop_line:.1f})")
        fig_prop.update_layout(
            title=f"{selected_player} — {prop_stat} Simulation Distribution ({sims_per_prop:,} runs)",
            xaxis_title=prop_stat,
            yaxis_title="Simulated Games",
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(15,23,42,0.6)",
        )
        st.plotly_chart(fig_prop, use_container_width=True, key="nfl_player_prop_chart")

    # ================= TAB 4: HISTORICAL BACKTEST =================
    elif nfl_page == "📈 Historical Backtest":
        st.subheader("📈 Walk-Forward Historical Backtest Engine")
        st.caption("Simulates every week out-of-sample using ONLY prior weeks' stats + Pass/Run Def EPA splits + sample-size shrinkage.")

        b_col1, b_col2, b_col3 = st.columns([2, 2, 1])
        with b_col1:
            bt_stat = st.selectbox(
                "Backtest Market",
                ["Receiving Yards", "Rushing Yards", "Passing Yards", "Receptions"],
                index=0,
                key="nfl_bt_stat",
            )
        with b_col2:
            bt_player = st.selectbox("Player Scope", ["ALL"] + (df_players["player"].tolist() if not df_players.empty else []), index=0, key="nfl_bt_player")
        with b_col3:
            st.write("")
            run_bt = st.button("🚀 Run Backtest", type="primary", key="nfl_run_bt_btn")

        if run_bt or "nfl_bt_results" not in st.session_state:
            with st.spinner("Running walk-forward Monte Carlo backtest across weekly logs..."):
                st.session_state["nfl_bt_results"] = run_player_backtest(
                    df_logs=df_logs,
                    df_teams=df_teams,
                    prop_stat=bt_stat,
                    min_conf=min_prob / 100.0,
                    n_sims=3000,
                    seed=int(seed),
                    player_filter=bt_player,
                )

        bt_df = st.session_state.get("nfl_bt_results", pd.DataFrame())
        if not bt_df.empty:
            qual_df = bt_df[bt_df["Qualified"]].copy()
            active_df = qual_df if not qual_df.empty else bt_df

            total_picks = len(active_df)
            wins = int(active_df["Hit_Bool"].sum())
            hit_rate = (wins / total_picks * 100.0) if total_picks > 0 else 0.0
            net_units = float(active_df["Profit_Units"].sum())
            roi_pct = (net_units / total_picks * 100.0) if total_picks > 0 else 0.0
            brier = float(active_df["Brier"].mean())

            bm1, bm2, bm3, bm4 = st.columns(4)
            bm1.metric(f"Qualified Plays (≥{min_prob}%)", f"{total_picks}", f"{wins}W - {total_picks - wins}L")
            bm2.metric("Backtest Hit Rate", f"{hit_rate:.1f}%", "Break-Even: 52.4%")
            bm3.metric("Net Profit (-110 Odds)", f"{net_units:+.2f} u", f"ROI: {roi_pct:+.1f}%")
            bm4.metric("Brier Calibration Score", f"{brier:.3f}", "Lower = Better (<0.25)")

            weekly_pnl = active_df.groupby("Week", as_index=False)["Profit_Units"].sum().sort_values("Week")
            weekly_pnl["Cumulative_Units"] = weekly_pnl["Profit_Units"].cumsum()

            fig_bt = go.Figure()
            fig_bt.add_trace(go.Scatter(
                x=weekly_pnl["Week"],
                y=weekly_pnl["Cumulative_Units"],
                mode="lines+markers",
                line=dict(color="#10b981", width=3),
                name="Cumulative Units",
            ))
            fig_bt.add_hline(y=0, line_dash="dash", line_color="#94a3b8")
            fig_bt.update_layout(
                title=f"Cumulative Backtest Profit ({bt_stat} | ≥{min_prob}% Confidence)",
                xaxis_title="NFL Week",
                yaxis_title="Cumulative Units",
                template="plotly_dark",
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(15,23,42,0.6)",
            )
            st.plotly_chart(fig_bt, use_container_width=True, key="nfl_bt_chart")

            st.dataframe(active_df.drop(columns=["Hit_Bool", "Profit_Units", "Brier"]), use_container_width=True, hide_index=True)
        else:
            st.warning("No qualifying backtest games found for that filter. Try selecting **ALL** players or lowering **Min Sim Win Probability (%)**.")
