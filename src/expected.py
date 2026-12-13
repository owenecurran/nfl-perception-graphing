"""Pre-game expected fantasy points and each game's surprise score (z).

Expected points use only what was known before kickoff: the player's recent and
season-to-date averages, last season's average, his team's Vegas implied points,
the opponent's recent fantasy points allowed to his position, and home/away.
One linear regression per position, fit on the training seasons only.
z = (actual - expected) / residual SD for that position (training seasons).
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

import config

PRIOR_FEATURES = ["prev4_ppr", "season_to_date_ppr", "prev_season_ppr", "opp_allowed_pos",
                  "team_implied", "is_home"]


def add_prior_features(pg):
    pg = pg.sort_values(["player_id", "season", "week"]).copy()
    g = pg.groupby("player_id")["fantasy_points_ppr"]
    pg["prev4_ppr"] = g.transform(lambda s: s.shift(1).rolling(4, min_periods=1).mean())
    pg["n_prior_games"] = pg.groupby("player_id").cumcount()
    pg["season_to_date_ppr"] = pg.groupby(["player_id", "season"])["fantasy_points_ppr"].transform(
        lambda s: s.shift(1).expanding().mean())
    season_avg = pg.groupby(["player_id", "season"])["fantasy_points_ppr"].mean().rename("prev_season_ppr")
    season_avg = season_avg.reset_index().assign(season=lambda d: d["season"] + 1)
    pg = pg.merge(season_avg, on=["player_id", "season"], how="left")

    # Fantasy points each defense allowed to each position, averaged over its previous 4 games
    allowed = (pg.groupby(["opponent_team", "position", "season", "week"])["fantasy_points_ppr"]
               .sum().rename("allowed").reset_index()
               .sort_values(["opponent_team", "position", "season", "week"]))
    allowed["opp_allowed_pos"] = allowed.groupby(["opponent_team", "position"])["allowed"].transform(
        lambda s: s.shift(1).rolling(4, min_periods=1).mean())
    pg = pg.merge(allowed.drop(columns="allowed"),
                  on=["opponent_team", "position", "season", "week"], how="left")
    return pg


def add_surprise(pg):
    """Adds expected_ppr, surprise_z and surprise_group (high / low / as_expected / between)."""
    pg = add_prior_features(pg)
    eligible = (pg["n_prior_games"] >= config.MIN_PRIOR_GAMES) | pg["prev_season_ppr"].notna()
    X = pg[PRIOR_FEATURES].copy()
    X["season_to_date_ppr"] = X["season_to_date_ppr"].fillna(X["prev4_ppr"])
    X["prev_season_ppr"] = X["prev_season_ppr"].fillna(X["prev4_ppr"])
    pg["expected_ppr"] = np.nan
    pg["surprise_z"] = np.nan
    train = pg["season"].isin(config.TRAIN_SEASONS)
    for pos in config.POSITIONS:
        rows = (pg["position"] == pos) & eligible
        fit_rows = rows & train
        Xp = X[rows]
        fill = X[fit_rows].median()
        model = LinearRegression().fit(X[fit_rows].fillna(fill), pg.loc[fit_rows, "fantasy_points_ppr"])
        pred = model.predict(Xp.fillna(fill))
        resid_sd = np.std(pg.loc[fit_rows, "fantasy_points_ppr"] - model.predict(X[fit_rows].fillna(fill)))
        pg.loc[rows, "expected_ppr"] = pred
        pg.loc[rows, "surprise_z"] = (pg.loc[rows, "fantasy_points_ppr"] - pred) / resid_sd
    z = pg["surprise_z"]
    pg["surprise_group"] = np.select(
        [z >= config.SURPRISE_Z, z <= -config.SURPRISE_Z, z.abs() < config.AS_EXPECTED_Z],
        ["high", "low", "as_expected"], default="between")
    pg.loc[z.isna(), "surprise_group"] = "no_score"
    return pg


def add_opportunity(pg):
    """Splits each game's fantasy points into what his chances should have produced and what
    he made of them (ffopportunity's in-game expected points; for analysis.q3_luck, not a model
    input, because it is computed from the game itself):
      chances_ppr     expected PPR from his targets, carries and pass attempts
      td_over_ppr     TD points above what those chances predicted (4 per passing TD, 6 per
                      rushing/receiving TD): "TD luck"
      yards_over_ppr  everything else above expected: yards, catches, interceptions, 2-pt tries
    Games where he had no chances stay missing."""
    from src.nflverse_data import load_ff_opportunity
    o = load_ff_opportunity(sorted(pg["season"].unique()))
    o = o.assign(chances_ppr=o["total_fantasy_points_exp"],
                 td_over_ppr=4 * o["pass_touchdown_diff"]
                 + 6 * (o["rec_touchdown_diff"] + o["rush_touchdown_diff"]))
    o["yards_over_ppr"] = o["total_fantasy_points_diff"] - o["td_over_ppr"]
    cols = ["chances_ppr", "td_over_ppr", "yards_over_ppr"]
    o = o.drop_duplicates(["player_id", "season", "week"])[["player_id", "season", "week"] + cols]
    return pg.drop(columns=cols, errors="ignore").merge(o, on=["player_id", "season", "week"],
                                                        how="left")
