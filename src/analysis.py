"""Direct statistical tests for questions 3, 4 and 5 (these do not use the classifiers).

Q3  disagreement games: "lucky" (fantasy far above expected, below-average efficiency) vs.
    "unlucky" (fantasy far below expected, above-average efficiency) -> how were they perceived?
    q3_luck: per fantasy point, is TD luck rewarded like points from his chances?
Q4  are spikes bigger after unexpectedly high or unexpectedly low games? Beat-vs-miss regression
    on weeks with no news flags, with standard errors clustered by player.
Q5  planned snap-count limits: does criticism follow lower totals even when per-snap
    efficiency holds up? Within-player and matched comparisons.
Q2 by audience (audience_split): his own team's subreddit vs. r/nfl. Does each audience's
    attention and tone follow fantasy surprise, efficiency impact, or the team's result?
pay_and_pedigree: are highly paid or first-round players judged differently for the same game?
judged_harsher: which players (and which teams' players, by own fans and by r/nfl) get a harsher
    or kinder tone than games like theirs usually get?
betting_talk: how much of the talk about a player is about betting, and does it follow his
    lines (beaten / missed) beyond his fantasy surprise? Is betting talk harsher?
Label checks (for the report):
    source_agreement    do the Wikipedia, Reddit and YouTube spikes (and Reddit vs. YouTube
                        tone) rise and fall together?
    reaction_duration   Wikipedia views day by day after favorable, unfavorable and
                        no-reaction games: does criticism linger longer than praise?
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


LUCK_PARTS = {"chances_ppr": "from his chances", "td_over_ppr": "TDs above expected",
              "yards_over_ppr": "yards and catches above expected"}


def q3_luck(df):
    """Q3 with a second luck measure: per fantasy point, does the public reward points from his
    chances (volume), TDs above what those chances predicted (TD luck) and yards/catches above
    expected (making more of his chances) the same? Uses expected.add_opportunity.

    Outcomes: the combined spike (all player-games) and net tone (3+ toned items). Per point,
    holding the other parts, the pre-game expected PPR (so 'from his chances' means more chances
    than expected), the result, prime time, home, baseline views and position fixed. Weeks
    without news; CIs clustered by player. Run for all positions and for QB / RB-WR-TE (a QB's
    'yards above expected' includes interceptions). Saves q3_luck.csv."""
    if "chances_ppr" not in df:
        print("  Q3 luck skipped: no expected-points columns")
        return None
    parts = list(LUCK_PARTS)
    base = df[(df["news_flag"] == 0)].dropna(
        subset=parts + ["expected_ppr", "log_baseline_views", "team_win", "prime_time", "is_home"])
    rows = []
    for outcome, sample in (("spike", base.dropna(subset=["spike"])),
                            ("tone", base[base["n_toned"] >= config.MIN_TONED_ITEMS])):
        y = "spike" if outcome == "spike" else "net_tone"
        for group, s in (("all positions", sample), ("QB", sample[sample["position"] == "QB"]),
                         ("RB/WR/TE", sample[sample["position"] != "QB"])):
            pos = " + C(position)" if group != "QB" else ""
            fit = smf.ols(f"{y} ~ " + " + ".join(parts) + " + expected_ppr + team_win + prime_time"
                          " + is_home + log_baseline_views" + pos, data=s).fit(
                cov_type="cluster", cov_kwds={"groups": s["player_id"]})
            tests = [(LUCK_PARTS[p], p) for p in parts] + [
                ("TD luck minus chances", "td_over_ppr - chances_ppr"),
                ("yards above expected minus TD luck", "yards_over_ppr - td_over_ppr")]
            for name, expr in tests:
                t = fit.t_test(expr + " = 0")
                lo, hi = t.conf_int()[0]
                rows.append({"outcome": outcome, "positions": group, "part": name,
                             "per_point": float(t.effect[0]), "ci_low": lo, "ci_high": hi,
                             "p_value": float(t.pvalue), "player_games": int(fit.nobs)})
    out = pd.DataFrame(rows)
    out.to_csv(config.OUTPUT_DIR / "q3_luck.csv", index=False)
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


AUDIENCES = {"own_sub": "Own team's subreddit", "rnfl": "r/nfl"}
DRIVERS = {"surprise_z": "fantasy surprise (+1 SD)", "impact_z": "efficiency impact (+1 SD)",
           "team_win": "team won"}


def _verdict(tone):
    return pd.Series(np.select([tone > config.TONE_MARGIN, tone < -config.TONE_MARGIN],
                               ["favorable", "unfavorable"], "mixed"), index=tone.index)


def audience_split(df):
    """Q2 by audience: his own team's subreddit (own fans) vs. r/nfl (both teams' fans and
    neutral fans), using the label's Reddit counts split by where the comment was posted.
    Only games where both threads were there (the label's coverage rule).

    audience_summary.csv    pooled counts and net tone per audience, overall and by result
    audience_agreement.csv  verdict in each audience (+/-0.2 net tone), games where both have
                            3+ toned comments
    audience_effects.csv    each audience's Reddit spike and net tone regressed on fantasy
                            surprise, efficiency impact and the result together (plus prime
                            time, home, baseline views, position), weeks without news. Both
                            audiences in one model with an audience interaction, standard
                            errors clustered by player, so the r/nfl - own differences get CIs.
                            Tone uses games where BOTH audiences have 3+ toned comments, so
                            the two are compared on the same games."""
    if "own_sub_mentions" not in df:
        print("  audience split skipped: no per-audience Reddit columns")
        return None
    d = df[df["own_sub_mentions"].notna()].copy()
    for a in AUDIENCES:
        toned = d[f"{a}_critical"] + d[f"{a}_positive"]
        d[f"{a}_tone"] = ((d[f"{a}_positive"] - d[f"{a}_critical"]) / toned).where(
            toned >= config.MIN_TONED_ITEMS)

    rows = []
    total = sum(d[f"{a}_mentions"].sum() for a in AUDIENCES)
    for result, g in (("all games", d), ("team won", d[d["team_win"] == 1]),
                      ("team lost or tied", d[d["team_win"] == 0])):
        for a, name in AUDIENCES.items():
            m, c, p = (g[f"{a}_{k}"].sum() for k in ("mentions", "critical", "positive"))
            rows.append({"result": result, "audience": name, "player_games": len(g),
                         "mentions": m, "critical": c, "positive": p,
                         "share_of_all_mentions": m / total if result == "all games" else np.nan,
                         "critical_per_mention": c / m, "positive_per_mention": p / m,
                         "net_tone": (p - c) / (p + c),
                         "games_with_tone": int(g[f"{a}_tone"].notna().sum())})
    summary = pd.DataFrame(rows)
    summary.to_csv(config.OUTPUT_DIR / "audience_summary.csv", index=False)

    both = d.dropna(subset=["own_sub_tone", "rnfl_tone"])
    agree = pd.crosstab(_verdict(both["own_sub_tone"]).rename("own team's subreddit"),
                        _verdict(both["rnfl_tone"]).rename("r/nfl"))
    agree.to_csv(config.OUTPUT_DIR / "audience_agreement.csv")

    ctrl = ["prime_time", "is_home", "log_baseline_views"]
    base = d[d["news_flag"] == 0].dropna(subset=list(DRIVERS) + ctrl)
    formula = ("y ~ (" + " + ".join(DRIVERS) + " + " + " + ".join(ctrl)
               + " + C(position)) * rnfl")
    rows = []
    for outcome, sample in (("spike", base), ("tone", base.dropna(subset=["own_sub_tone", "rnfl_tone"]))):
        long = pd.concat([sample.assign(y=sample[f"{a}_{outcome}"], rnfl=int(a == "rnfl"))
                          for a in AUDIENCES]).dropna(subset=["y"])
        fit = smf.ols(formula, data=long).fit(cov_type="cluster",
                                              cov_kwds={"groups": long["player_id"]})
        tests = []
        for v, name in DRIVERS.items():
            tests += [("Own team's subreddit", name, v), ("r/nfl", name, f"{v} + {v}:rnfl"),
                      ("r/nfl minus own", name, f"{v}:rnfl")]
        tests += [("Own team's subreddit", "fantasy minus efficiency", "surprise_z - impact_z"),
                  ("r/nfl", "fantasy minus efficiency",
                   "surprise_z + surprise_z:rnfl - impact_z - impact_z:rnfl"),
                  ("r/nfl minus own", "fantasy minus efficiency", "surprise_z:rnfl - impact_z:rnfl")]
        for audience, driver, expr in tests:
            t = fit.t_test(expr + " = 0")
            lo, hi = t.conf_int()[0]
            rows.append({"outcome": outcome, "audience": audience, "driver": driver,
                         "estimate": float(t.effect[0]), "ci_low": lo, "ci_high": hi,
                         "p_value": float(t.pvalue), "player_games": len(sample)})
    effects = pd.DataFrame(rows)
    effects.to_csv(config.OUTPUT_DIR / "audience_effects.csv", index=False)
    return summary, agree, effects


def pay_and_pedigree(df):
    """Are highly paid or first-round players judged differently for the same game?
    (features.add_pay_and_draft). Outcomes: the combined spike and net tone (3+ toned items).
    The game is held fixed: fantasy surprise, efficiency impact, pre-game expected points,
    result, prime time, home, his usual Wikipedia views (fame) and position. Weeks without news;
    CIs clustered by player. Three versions:
      across players   pay (+1 SD within position) and first-round pick
      slopes           ... plus pay x surprise and first round x surprise: does a big game earn
                       a highly paid player less extra praise?
      within player    player fixed effects, players whose pay changed: the same player before
                       and after a new contract (first round is constant within a player)
    Saves pay_pedigree.csv."""
    if "pay_z" not in df:
        print("  pay and pedigree skipped: no pay columns")
        return None
    ctl = (" + surprise_z + impact_z + expected_ppr + team_win + prime_time + is_home"
           " + log_baseline_views")
    base = df[df["news_flag"] == 0].dropna(subset=["pay_z", "surprise_z", "impact_z",
                                                   "expected_ppr", "log_baseline_views"])
    names = {"pay_z": "pay +1 SD", "first_round": "first-round pick",
             "pay_z:surprise_z": "pay +1 SD x fantasy surprise",
             "surprise_z:first_round": "first-round pick x fantasy surprise"}
    rows = []
    for outcome, sample in (("spike", base.dropna(subset=["spike"])),
                            ("tone", base[base["n_toned"] >= config.MIN_TONED_ITEMS])):
        y = "spike" if outcome == "spike" else "net_tone"
        changed = sample[sample.groupby("player_id")["cap_pct"].transform("nunique") > 1]
        for version, formula, data in (
                ("across players", f"{y} ~ pay_z + first_round" + ctl + " + C(position)", sample),
                ("slopes", f"{y} ~ pay_z + first_round + pay_z:surprise_z + surprise_z:first_round"
                 + ctl + " + C(position)", sample),
                ("within player", f"{y} ~ pay_z" + ctl + " + C(player_id)", changed)):
            fit = smf.ols(formula, data=data).fit(cov_type="cluster",
                                                  cov_kwds={"groups": data["player_id"]})
            ci = fit.conf_int()
            for term in [t for t in names if t in fit.params.index]:
                rows.append({"outcome": outcome, "version": version, "term": names[term],
                             "estimate": fit.params[term], "ci_low": ci.loc[term, 0],
                             "ci_high": ci.loc[term, 1], "p_value": fit.pvalues[term],
                             "player_games": int(fit.nobs), "players": data["player_id"].nunique()})
    out = pd.DataFrame(rows)
    out.to_csv(config.OUTPUT_DIR / "pay_pedigree.csv", index=False)
    return out


HARSH_MIN_GAMES = 10        # games with 3+ toned items a player needs to be ranked
HARSH_GAME = ("surprise_z + impact_z + expected_ppr + team_win + prime_time + is_home"
              " + log_baseline_views + C(position) + C(season)")
HARSH_AUDIENCES = {"own_sub": "own fans (team subreddit)", "rnfl": "r/nfl"}


def _shrunk_means(resid, groups):
    """Each group's mean leftover tone, pulled toward 0 by how little data it has (empirical
    Bayes): effect = mean x tau2 / (tau2 + sigma2 / n), where tau2 is the spread of the true
    group effects and sigma2 the game-to-game noise within a group (method of moments).
    A player with 3 games barely moves from 0; one with 60 keeps most of his mean."""
    g = resid.groupby(groups)
    n, m = g.size(), g.mean()
    sigma2 = float(((resid - groups.map(m)) ** 2).sum() / (len(resid) - len(n)))
    many = n >= 2
    tau2 = max(float(m[many].var() - (sigma2 / n[many]).mean()), 1e-9)
    w = tau2 / (tau2 + sigma2 / n)
    sd = np.sqrt(w * sigma2 / n)
    out = pd.DataFrame({"games": n, "mean_leftover": m, "effect": w * m,
                        "ci_low": w * m - 1.96 * sd, "ci_high": w * m + 1.96 * sd})
    return out, tau2, sigma2


def _split_half(resid, groups, order, min_games):
    """Correlation of a group's mean leftover in its odd vs. even games (in date order): near 0
    means the ranking is noise; high means the same players are judged harsher again and again."""
    d = pd.DataFrame({"r": resid, "g": groups, "o": order}).sort_values(["g", "o"])
    d["half"] = d.groupby("g").cumcount() % 2
    h = d.groupby(["g", "half"])["r"].agg(["mean", "size"]).unstack()
    ok = (h["size"] >= min_games / 2).all(axis=1)
    return float(h.loc[ok, ("mean", 0)].corr(h.loc[ok, ("mean", 1)])), int(ok.sum())


def _full_name_counts(df):
    """Toned Reddit comments that name the player unambiguously (full name or nickname, never a
    last name alone, the rule YouTube titles already follow), summed per player-game and
    audience. A last name alone can mean someone else: in r/bengals "Brown" is often the owner
    Mike Brown or lineman Orlando Brown, and counting those made RB Chase Brown look like the
    most criticized player in the league. Uses the saved first 300 characters of each comment,
    so a name further in is missed. About 29% of toned comments pass (Dec 15 data)."""
    from src.text_tools import build_matcher
    path = config.PERCEPTION_DIR / "reddit_comments.parquet"
    if not path.exists():
        return None
    rc = pd.read_parquet(path, columns=["player_id", "game_id", "subreddit", "text", "critical",
                                        "positive"])
    rc = rc[rc["critical"].astype(bool) | rc["positive"].astype(bool)]
    matcher = build_matcher(df[["player_id", "player_display_name"]].drop_duplicates("player_id"),
                            allow_last_name=False)
    found, keep = {}, []
    for pid, text in zip(rc["player_id"], rc["text"]):
        if text not in found:
            found[text] = matcher(text)
        keep.append(pid in found[text])
    rc = rc[keep]
    rc = rc.assign(aud=np.where(rc["subreddit"].eq("nfl"), "rnfl", "own_sub"),
                   critical=rc["critical"].astype(int), positive=rc["positive"].astype(int))
    out = rc.pivot_table(index=["player_id", "game_id"], columns="aud",
                         values=["critical", "positive"], aggfunc="sum", fill_value=0)
    out.columns = [f"full_{aud}_{v}" for v, aud in out.columns]
    return out


def _rank(data, y, unit, order, min_games):
    """Fit y on the game, then each unit's shrunk mean leftover plus the checks for the summary."""
    import warnings
    from statsmodels.stats.anova import anova_lm
    fit = smf.ols(f"{y} ~ {HARSH_GAME}", data=data).fit()
    with warnings.catch_warnings():          # unit dummies overlap position/season: expected
        warnings.simplefilter("ignore")
        full = smf.ols(f"{y} ~ {HARSH_GAME} + C({unit})", data=data).fit()
        p_value = float(anova_lm(fit, full)["Pr(>F)"].iloc[1])
    eff, tau2, sigma2 = _shrunk_means(fit.resid, data[unit])
    r_half, n_half = _split_half(fit.resid, data[unit], order.loc[data.index], 2 * min_games)
    stats = {"player_games": int(fit.nobs), "units": len(eff),
             "ranked": int((eff["games"] >= min_games).sum()), "sd_true_effects": np.sqrt(tau2),
             "sd_game_noise": np.sqrt(sigma2), "share_of_leftover_variance": tau2 / (tau2 + sigma2),
             "f_test_p": p_value, "split_half_r": r_half, "split_half_units": n_half}
    return eff, stats


def judged_harsher(df):
    """Who gets a harsher or kinder tone than games like theirs usually get? Net tone (3+ toned
    items) is fitted on the game: fantasy surprise, efficiency impact, pre-game expected points,
    result, prime time, home, his usual Wikipedia views (fame), position and season (the same
    game controls as pay_and_pedigree, plus season). Weeks without news. What the game doesn't
    explain is averaged per player (or team), shrunk toward 0 for small samples.

    Main version: only comments that name him by full name or nickname (_full_name_counts) plus
    YouTube titles (which already need a full name). The label's counts, which also take a last
    name alone, are kept as a comparison (`*_any_mention` columns): a player who ranks high there
    but not here is probably a name mix-up.

    harsher_players.csv  players with HARSH_MIN_GAMES+ toned games: effect (net tone vs. games
                         like his, -1..+1 scale; negative = judged harsher), 95% interval, raw
                         mean net tone, games, win share
    harsher_teams.csv    the same per team (the player's team that game) and audience: his own
                         team's subreddit (how harsh each fan base is on its own players) and
                         r/nfl (how the league-wide sub treats each team's players)
    harsher_summary.csv  per ranking: spread of the true effects (SD), share of the leftover
                         variance they explain, F-test that the units differ at all (unit
                         dummies vs. none), and the odd/even-games split-half correlation"""
    need = ["surprise_z", "impact_z", "expected_ppr", "team_win", "prime_time", "is_home",
            "log_baseline_views"]
    base = df[df["news_flag"] == 0].dropna(subset=need).copy()
    order = base["season"] * 100 + base["week"]
    full = _full_name_counts(df)
    if full is None:
        print("  judged harsher skipped: no reddit_comments.parquet")
        return None
    base = base.join(full, on=["player_id", "game_id"])
    for aud in HARSH_AUDIENCES:
        for v in ("critical", "positive"):
            base[f"full_{aud}_{v}"] = base.get(f"full_{aud}_{v}", 0)
            base[f"full_{aud}_{v}"] = base[f"full_{aud}_{v}"].fillna(0)

    def tone_sample(pos, crit):
        toned = pos + crit
        keep = toned >= config.MIN_TONED_ITEMS
        return base[keep].assign(y=((pos - crit) / toned)[keep])

    yt_c, yt_p = base["yt_critical"].fillna(0), base["yt_positive"].fillna(0)
    versions = {   # (ranking, audience, matching) -> sample with y = net tone
        ("players", "all comments and titles", "full"): tone_sample(
            base["full_own_sub_positive"] + base["full_rnfl_positive"] + yt_p,
            base["full_own_sub_critical"] + base["full_rnfl_critical"] + yt_c),
        ("players", "all comments and titles", "any"): tone_sample(base["n_positive"],
                                                                  base["n_critical"])}
    for aud, name in HARSH_AUDIENCES.items():
        versions["teams", name, "full"] = tone_sample(base[f"full_{aud}_positive"],
                                                      base[f"full_{aud}_critical"])
        if f"{aud}_positive" in base:
            versions["teams", name, "any"] = tone_sample(base[f"{aud}_positive"],
                                                         base[f"{aud}_critical"])

    effects, summary = {}, []
    for (who, audience, matching), data in versions.items():
        unit = "player_id" if who == "players" else "team"
        min_games = HARSH_MIN_GAMES if who == "players" else 20
        eff, stats = _rank(data, "y", unit, order, min_games)
        if matching == "full":
            info = data.sort_values(["season", "week"]).groupby(unit).agg(
                **({"player": ("player_display_name", "last"), "position": ("position", "last"),
                    "team": ("team", "last")} if who == "players" else {}),
                mean_net_tone=("y", "mean"), win_share=("team_win", "mean"))
            eff = eff.join(info)
        effects[who, audience, matching] = eff
        summary.append({"ranking": who, "audience": audience,
                        "matching": "full name or nickname" if matching == "full"
                        else "any mention (incl. last name alone)", **stats})

    def with_any(who, audience):
        main = effects[who, audience, "full"]
        any_ = effects.get((who, audience, "any"))
        if any_ is not None:
            main = main.join(any_[["effect", "games"]].add_suffix("_any_mention"))
        return main

    players = with_any("players", "all comments and titles")
    players = players[players["games"] >= HARSH_MIN_GAMES].sort_values("effect").reset_index()
    teams = pd.concat([with_any("teams", name).assign(audience=name).reset_index()
                       for name in HARSH_AUDIENCES.values()], ignore_index=True)
    summary = pd.DataFrame(summary)
    players.to_csv(config.OUTPUT_DIR / "harsher_players.csv", index=False)
    teams.to_csv(config.OUTPUT_DIR / "harsher_teams.csv", index=False)
    summary.to_csv(config.OUTPUT_DIR / "harsher_summary.csv", index=False)
    return players, teams, summary


BET_DRIVERS = {"props_beat": "+1 line beaten", "props_missed": "+1 line missed",
               "surprise_z": "fantasy surprise (+1 SD)", "impact_z": "efficiency impact (+1 SD)",
               "team_win": "team won"}
BET_MIN_MENTIONS = 10          # a share of betting talk needs enough comments to mean something


def _tone(pos, crit):
    return (pos - crit) / (pos + crit) if (pos + crit) else np.nan


def betting_talk(df):
    """Betting talk: Reddit comments and YouTube titles naming him that use betting terms
    (text_tools.betting: parlays, props, the over/under, sportsbooks, 'my last leg' ...).
    Analysis only; never part of the label or the model inputs.

    betting_summary.csv  per group: mentions, betting mentions per 100, net tone of betting talk
                         vs. the rest of the talk about him, and the share of his critical /
                         positive items that are betting talk. Groups: all games, audience
                         (own team's subreddit vs. r/nfl), position, season, his lines
                         (missed more / even / beat more) and the label.
    betting_effects.csv  regressions on weeks without news, CIs clustered by player:
                         betting talk (log(1 + count)), its share of mentions (games with 10+
                         mentions) and its net tone (3+ toned betting items) on lines beaten,
                         lines missed, fantasy surprise, efficiency impact and the result, plus
                         prime time, home, his usual Wikipedia views and position. Beaten and
                         missed lines are counted separately, so 'missed minus beaten' says
                         whether bettors talk more after a miss."""
    if "n_betting" not in df:
        print("  betting talk skipped: no betting columns (run reddit-recount and youtube-match)")
        return None
    d = df[df["n_betting"].notna() & df["n_tone_items"].notna()].copy()
    d["lines"] = pd.Series(np.select([d["net_beat"] < 0, d["net_beat"] > 0], ["missed more", "beat more"],
                                     "even"), index=d.index).where(d["net_beat"].notna())
    d["label_name"] = d["label"].map({0: "no reaction", 1: "favorable", 2: "unfavorable"})

    def row(group, value, g):
        bp, bc = g["n_betting_positive"].sum(), g["n_betting_critical"].sum()
        p, c = g["n_positive"].sum(), g["n_critical"].sum()
        return {"group": group, "value": value, "player_games": len(g),
                "mentions": g["n_tone_items"].sum(), "betting": g["n_betting"].sum(),
                "betting_per_100_mentions": 100 * g["n_betting"].sum() / g["n_tone_items"].sum(),
                "games_with_betting_talk": (g["n_betting"] > 0).mean(),
                "net_tone_betting": _tone(bp, bc), "net_tone_other": _tone(p - bp, c - bc),
                "betting_share_of_critical": bc / c if c else np.nan,
                "betting_share_of_positive": bp / p if p else np.nan}

    rows = [row("all games", "all", d)]
    if "own_sub_betting" in d:
        for a, name in AUDIENCES.items():
            g = d[d[f"{a}_mentions"].notna()]
            m, b = g[f"{a}_mentions"].sum(), g[f"{a}_betting"].sum()
            rows.append({"group": "audience (Reddit only)", "value": name, "player_games": len(g),
                         "mentions": m, "betting": b, "betting_per_100_mentions": 100 * b / m,
                         "games_with_betting_talk": (g[f"{a}_betting"] > 0).mean()})
    for col, group in (("position", "position"), ("season", "season"), ("lines", "his lines"),
                       ("label_name", "label")):
        for v, g in d[d[col].notna()].groupby(col):
            rows.append(row(group, v, g))
    summary = pd.DataFrame(rows)
    summary.to_csv(config.OUTPUT_DIR / "betting_summary.csv", index=False)

    ctrl = ["prime_time", "is_home", "log_baseline_views"]
    base = d[d["news_flag"] == 0].dropna(subset=list(BET_DRIVERS) + ctrl)
    base = base.assign(log_betting=np.log1p(base["n_betting"]),
                       betting_tone=(base["n_betting_positive"] - base["n_betting_critical"])
                       / (base["n_betting_positive"] + base["n_betting_critical"]).replace(0, np.nan))
    toned = base["n_betting_positive"] + base["n_betting_critical"]
    rows = []
    for outcome, y, sample in (
            ("betting talk, log(1 + count)", "log_betting", base),
            ("betting share of mentions", "betting_share", base[base["n_tone_items"] >= BET_MIN_MENTIONS]),
            ("net tone of betting talk", "betting_tone", base[toned >= config.MIN_TONED_ITEMS])):
        if len(sample) < 100:
            print(f"  betting talk: only {len(sample)} games for '{outcome}', skipped")
            continue
        fit = smf.ols(f"{y} ~ " + " + ".join(list(BET_DRIVERS) + ctrl) + " + C(position)",
                      data=sample).fit(cov_type="cluster", cov_kwds={"groups": sample["player_id"]})
        tests = [(name, v) for v, name in BET_DRIVERS.items()] + [
            ("missed minus beaten", "props_missed - props_beat")]
        for name, expr in tests:
            t = fit.t_test(expr + " = 0")
            lo, hi = t.conf_int()[0]
            rows.append({"outcome": outcome, "driver": name, "estimate": float(t.effect[0]),
                         "ci_low": lo, "ci_high": hi, "p_value": float(t.pvalue),
                         "player_games": int(fit.nobs), "players": sample["player_id"].nunique()})
    effects = pd.DataFrame(rows)
    effects.to_csv(config.OUTPUT_DIR / "betting_effects.csv", index=False)
    return summary, effects


SPIKES = {"wiki_spike": "Wikipedia", "reddit_spike": "Reddit", "yt_spike": "YouTube"}


def source_agreement(df):
    """Do the three attention sources agree? Saves source_agreement.csv:
    - spike correlations for each pair of sources (Pearson and Spearman), all seasons and split
      2021-23 / 2024-26 (YouTube Shorts were sparse early on),
    - among games that count as a reaction (combined spike >= 1.5x): the share where 1, 2 or 3
      sources were at 1.5x or more on their own,
    - Reddit vs. YouTube net tone, games where each has 3+ toned items."""
    d = df.assign(era=np.where(df["season"] <= 2023, "2021-23", "2024-26"))
    rows = []
    for era, g in [("all seasons", d)] + list(d.groupby("era")):
        for i, a in enumerate(SPIKES):
            for b in list(SPIKES)[i + 1:]:
                p = g[[a, b]].dropna()
                for method in ("pearson", "spearman"):
                    rows.append({"measure": f"spike correlation ({method})", "seasons": era,
                                 "what": f"{SPIKES[a]} vs. {SPIKES[b]}",
                                 "value": p[a].corr(p[b], method=method), "player_games": len(p)})
    reacted = d[d["spike"] >= config.SPIKE_THRESHOLD]
    n_up = (reacted[list(SPIKES)] >= config.SPIKE_THRESHOLD).sum(axis=1)
    for k in (1, 2, 3):
        rows.append({"measure": "reacted games: sources at 1.5x+ on their own", "seasons": "all seasons",
                     "what": f"{k} of 3", "value": (n_up == k).mean(), "player_games": len(reacted)})
    if {"reddit_critical", "yt_critical"} <= set(d.columns):     # not in synthetic runs
        tone = {}
        for src in ("reddit", "yt"):
            toned = d[f"{src}_critical"] + d[f"{src}_positive"]
            tone[src] = ((d[f"{src}_positive"] - d[f"{src}_critical"]) / toned).where(
                toned >= config.MIN_TONED_ITEMS)
        both = pd.DataFrame(tone).dropna()
        rows.append({"measure": "tone correlation (pearson)", "seasons": "all seasons",
                     "what": "Reddit vs. YouTube net tone", "value": both["reddit"].corr(both["yt"]),
                     "player_games": len(both)})
    out = pd.DataFrame(rows)
    out.to_csv(config.OUTPUT_DIR / "source_agreement.csv", index=False)
    return out


def reaction_duration(df, wiki, days=range(-3, 7)):
    """Wikipedia views day by day around game day, relative to his usual views (the median
    over the 14 days before kickoff, as in log_baseline_views), by label. Weeks without news,
    labeled games, and only games where his next game is 7+ days later (so the next game's
    bump stays out of the window).

    reaction_duration.csv       geometric mean of views / usual for each label and day
    reaction_duration_test.csv  favorable vs. unfavorable games: mean log views over days 3-5
                                given the peak (max over days 0-2), clustered by player; once
                                with fame and position only, once also holding the game fixed
                                (fantasy surprise, result, prime time)."""
    d = df.sort_values(["player_id", "game_date"])
    d = d.assign(days_to_next=(d.groupby("player_id")["game_date"].shift(-1) - d["game_date"]).dt.days)
    g = d[(d["news_flag"] == 0) & d["label"].notna() & d["log_baseline_views"].notna()
          & (d["days_to_next"] >= 7)]
    w = wiki.assign(date=pd.to_datetime(wiki["date"]))
    long = pd.concat([g[["player_id", "game_id", "game_date", "label", "log_baseline_views"]]
                      .assign(day=k, date=g["game_date"] + pd.Timedelta(days=k)) for k in days])
    long = long.merge(w[["player_id", "date", "views"]], on=["player_id", "date"], how="inner")
    long["log_ratio"] = np.log(long["views"] + 1) - long["log_baseline_views"]   # base = log1p(median)
    names = {0: "no reaction", 1: "favorable", 2: "unfavorable"}
    curve = long.groupby(["label", "day"]).agg(log_ratio=("log_ratio", "mean"),
                                                player_games=("game_id", "size")).reset_index()
    curve["reaction"] = curve["label"].map(names)
    curve["views_vs_usual"] = np.exp(curve["log_ratio"])
    curve = curve[["reaction", "day", "views_vs_usual", "player_games"]]
    curve.to_csv(config.OUTPUT_DIR / "reaction_duration.csv", index=False)

    wide = long.pivot_table(index=["player_id", "game_id", "label"], columns="day",
                            values="log_ratio").reset_index()
    wide["peak"] = wide[[0, 1, 2]].max(axis=1)
    wide["late"] = wide[[3, 4, 5]].mean(axis=1)
    r = wide[wide["label"] > 0].dropna(subset=["peak", "late"]).merge(
        df[["player_id", "game_id", "position", "log_baseline_views", "surprise_z", "team_win",
            "prime_time"]], on=["player_id", "game_id"]).dropna(subset=["surprise_z"])
    r["unfavorable"] = (r["label"] == 2).astype(int)
    rows = []
    for name, extra in (("fame and position only", ""),
                        ("also fantasy surprise, result, prime time", " + surprise_z + team_win + prime_time")):
        fit = smf.ols("late ~ peak + unfavorable + log_baseline_views + C(position)" + extra,
                      data=r).fit(cov_type="cluster", cov_kwds={"groups": r["player_id"]})
        lo, hi = fit.conf_int().loc["unfavorable"]
        rows.append({"controls": name, "unfavorable_minus_favorable": fit.params["unfavorable"],
                     "ci_low": lo, "ci_high": hi, "p_value": fit.pvalues["unfavorable"],
                     "player_games": int(fit.nobs)})
    test = pd.DataFrame(rows)
    test.to_csv(config.OUTPUT_DIR / "reaction_duration_test.csv", index=False)
    return curve, test
