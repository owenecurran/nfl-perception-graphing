"""Direct statistical tests for questions 3, 4 and 5 (these do not use the classifiers).

Q3  disagreement games: "lucky" (fantasy far above expected, below-average efficiency) vs.
    "unlucky" (fantasy far below expected, above-average efficiency) -> how were they perceived?
Q4  are spikes bigger after unexpectedly high or unexpectedly low games? Beat-vs-miss regression
    on weeks with no news flags, with standard errors clustered by player.
Q5  planned snap-count limits: does criticism follow lower totals even when per-snap
    efficiency holds up? Within-player and matched comparisons.
"""
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

import config


def q3_disagreement(df):
    d = df[df["label"].notna() & (df["news_flag"] == 0)].copy()
    d["group"] = np.select(
        [(d["surprise_z"] >= config.SURPRISE_Z) & (d["impact_z"] < 0),
         (d["surprise_z"] <= -config.SURPRISE_Z) & (d["impact_z"] > 0),
         d["surprise_z"].abs() < config.AS_EXPECTED_Z],
        ["lucky (inefficient, above-expected points)", "unlucky (efficient, below-expected points)",
         "as expected"], default="other")
    d = d[d["group"] != "other"]
    out = d.groupby("group").agg(
        games=("label", "size"),
        share_favorable=("label", lambda s: (s == 1).mean()),
        share_unfavorable=("label", lambda s: (s == 2).mean()),
        share_no_reaction=("label", lambda s: (s == 0).mean()),
        mean_spike=("spike", "mean"), mean_net_tone=("net_tone", "mean"),
        mean_critical_share=("critical_share", "mean")).reset_index()
    out.to_csv(config.OUTPUT_DIR / "q3_disagreement.csv", index=False)
    return out


def q4_asymmetry(df):
    d = df[(df["news_flag"] == 0) & df["surprise_z"].notna() & df["spike"].notna()].copy()
    d["beat"] = d["surprise_z"].clip(lower=0)
    d["miss"] = (-d["surprise_z"]).clip(lower=0)
    d["signed_score"] = d["spike"] * d["net_tone"].fillna(0)
    controls = ["prime_time", "is_home", "team_win", "log_baseline_views"]
    reg = d.dropna(subset=controls)
    rows = []
    for outcome in ("spike", "signed_score"):
        fit = smf.ols(f"{outcome} ~ beat + miss + C(position) + " + " + ".join(controls),
                      data=reg).fit(cov_type="cluster", cov_kwds={"groups": reg["player_id"]})
        diff = fit.t_test("miss - beat")
        rows.append({"outcome": outcome, "beta_beat": fit.params["beat"],
                     "beta_miss": fit.params["miss"],
                     "miss_minus_beat": float(diff.effect[0]),
                     "ci_low": float(diff.conf_int()[0][0]), "ci_high": float(diff.conf_int()[0][1]),
                     "p_value": float(diff.pvalue), "n_games": int(fit.nobs)})
    out = pd.DataFrame(rows)
    out.to_csv(config.OUTPUT_DIR / "q4_asymmetry.csv", index=False)

    # data for the response-curve figure: reactions by surprise bin
    d["bin"] = pd.cut(d["surprise_z"], bins=[-np.inf, -2, -1.5, -1, -0.5, 0.5, 1, 1.5, 2, np.inf])
    curve = d[d["label"].notna()].groupby("bin", observed=True).agg(
        games=("label", "size"), share_favorable=("label", lambda s: (s == 1).mean()),
        share_unfavorable=("label", lambda s: (s == 2).mean()),
        mean_spike=("spike", "mean")).reset_index()
    curve["bin"] = curve["bin"].astype(str)
    curve.to_csv(config.OUTPUT_DIR / "q4_response_curve.csv", index=False)
    return out, curve


def q5_snap_limits(df):
    d = df[df["position"].isin(["RB", "WR", "TE"]) & df["offense_pct"].notna()].copy()
    d["touches"] = d[["carries", "targets"]].fillna(0).sum(axis=1)
    d = d[(d["touches"] >= 5) | (d["snap_limited"] == 1)]
    full = d[(d["snap_limited"] == 0) & (d["news_flag"] == 0)]
    limited = d[d["snap_limited"] == 1]
    measures = ["fantasy_points_ppr", "ppr_per_snap", "epa_per_play", "critical_share", "spike"]

    # within player: his limited games vs. his own full games
    own = full.groupby("player_id")[measures].mean().add_suffix("_full")
    within = limited.join(own, on="player_id", how="inner")
    within_summary = pd.DataFrame({
        "limited": [within[m].mean() for m in measures],
        "same_players_full_games": [within[f"{m}_full"].mean() for m in measures]}, index=measures)

    # matched: each limited game vs. full games at the same position within 2 fantasy points
    matched = []
    for row in limited.itertuples():
        pool = full[(full["position"] == row.position)
                    & ((full["fantasy_points_ppr"] - row.fantasy_points_ppr).abs() <= 2)]
        if len(pool):
            matched.append({"critical_limited": row.critical_share,
                            "critical_matched_full": pool["critical_share"].mean(),
                            "eff_limited": row.epa_per_play,
                            "eff_matched_full": pool["epa_per_play"].mean()})
    matched = pd.DataFrame(matched)
    within_summary.to_csv(config.OUTPUT_DIR / "q5_within_player.csv")
    matched.describe().to_csv(config.OUTPUT_DIR / "q5_matched_summary.csv")
    return within_summary, matched


def q1_lines_vs_reaction(df):
    """Q1 with betting lines: how reactions line up with beating or missing a player's lines.
    Descriptive, on labeled games with no news flag. net_beat = lines beaten - lines missed.
    Also: when the game's biggest swing came in a given stat, how often was he praised or
    criticized? Saves q1_lines_vs_reaction.csv and q1_biggest_swing.csv."""
    d = df[df["label"].notna() & (df["news_flag"] == 0) & df["net_beat"].notna()].copy()
    d["lines_bin"] = pd.cut(d["net_beat"], [-99, -3, -2, -1, 0, 1, 2, 99],
                            labels=["-3 or worse", "-2", "-1", "0", "+1", "+2", "+3 or better"])
    shares = dict(games=("label", "size"),
                  share_favorable=("label", lambda s: (s == 1).mean()),
                  share_unfavorable=("label", lambda s: (s == 2).mean()),
                  share_no_reaction=("label", lambda s: (s == 0).mean()),
                  mean_spike=("spike", "mean"), mean_surprise_z=("surprise_z", "mean"))
    by_net = d.groupby("lines_bin", observed=True).agg(**shares).reset_index()
    by_net.to_csv(config.OUTPUT_DIR / "q1_lines_vs_reaction.csv", index=False)

    from src.prop_lines import LOWER_IS_BETTER, MARKETS
    b = d[d["biggest_market"].notna()].copy()
    good = (b["biggest_result"] == "over") ^ b["biggest_market"].isin(LOWER_IS_BETTER)
    b["biggest_direction"] = np.where(good, "beat", "missed")
    b["stat"] = b["biggest_market"].map(lambda k: MARKETS[k][0])
    by_stat = b.groupby(["stat", "biggest_direction"]).agg(**shares).reset_index()
    by_stat.to_csv(config.OUTPUT_DIR / "q1_biggest_swing.csv", index=False)
    return by_net, by_stat
