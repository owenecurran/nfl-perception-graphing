"""Impact model (supporting step) and question 6.

Impact model: ridge regression predicting a player's win probability added (WPA, summed over
plays where he was the passer, rusher or receiver) from low-attention efficiency stats that are
not built from EPA/WPA. Training-season rows get out-of-fold predictions (grouped by player) so
the classifiers never see in-sample impact scores; other seasons use the model fit on all
training rows. The result is the `impact_score` feature, plus `impact_z` (within position).

Q6: do efficiency stats predict outcomes better than fantasy stats?
  same game: this game's stats -> this game's WPA
  next game: his averages over the previous 4 games -> this game's WPA (the fairer test)
"""
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import RidgeCV
from sklearn.metrics import r2_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import config
from src.features import EFFICIENCY_CORE, FANTASY

ALPHAS = np.logspace(-2, 3, 20)


def _ridge():
    return make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler(),
                         RidgeCV(alphas=ALPHAS))


def _design(df, cols):
    X = df[cols].copy()
    for pos in config.POSITIONS:                    # position dummies: stats mean different things
        X[f"pos_{pos}"] = (df["position"] == pos).astype(int)
    # drop columns that are entirely missing (e.g. FTN in 2021-only subsets)
    return X.loc[:, X.notna().any()]


def _save_weights(model, columns):
    """What the impact model learned: win probability added per one unit of each stat
    (e.g. one game-winning TD, one clutch drop). Saved to outputs/impact_weights.csv."""
    imputer, scaler, ridge = model[0], model[1], model[-1]
    names = imputer.get_feature_names_out(columns)
    w = pd.DataFrame({"feature": names, "wpa_per_unit": ridge.coef_ / scaler.scale_,
                      "standardized_coef": ridge.coef_})
    w = w[~w["feature"].str.startswith("missingindicator_")]
    w.sort_values("standardized_coef", key=abs, ascending=False).to_csv(
        config.OUTPUT_DIR / "impact_weights.csv", index=False)
    return w


def add_impact_score(pg):
    pg = pg.copy()
    has_target = pg["total_wpa"].notna()
    train = pg["season"].isin(config.TRAIN_SEASONS) & has_target
    X = _design(pg, EFFICIENCY_CORE)
    y = pg["total_wpa"]
    pg["impact_score"] = np.nan

    # out-of-fold for training seasons
    folds = GroupKFold(n_splits=5)
    tr_idx = np.where(train)[0]
    for fit_i, pred_i in folds.split(tr_idx, groups=pg.loc[train, "player_id"]):
        m = _ridge().fit(X.iloc[tr_idx[fit_i]], y.iloc[tr_idx[fit_i]])
        pg.loc[pg.index[tr_idx[pred_i]], "impact_score"] = m.predict(X.iloc[tr_idx[pred_i]])
    # full-train model for everything else
    m = _ridge().fit(X[train], y[train])
    rest = ~train
    pg.loc[rest, "impact_score"] = m.predict(X[rest])
    _save_weights(m, X.columns)

    # standardize within position using training-season mean/SD
    stats = pg[train].groupby("position")["impact_score"].agg(["mean", "std"])
    pg["impact_z"] = (pg["impact_score"] - pg["position"].map(stats["mean"])) / pg["position"].map(stats["std"])
    return pg


def _lagged(pg, cols, n=config.BASELINE_GAMES):
    pg = pg.sort_values(["player_id", "season", "week"])
    lag = pg.groupby("player_id")[cols].transform(lambda s: s.shift(1).rolling(n, min_periods=2).mean())
    return lag.reindex(pg.index)


def run_q6(pg):
    """R² on test seasons for efficiency vs. fantasy stats, same game and next game."""
    pg = pg[pg["total_wpa"].notna()].sort_values(["player_id", "season", "week"]).copy()
    fit_rows = pg["season"].isin(config.TRAIN_SEASONS + config.VAL_SEASONS)
    test_rows = pg["season"].isin(config.TEST_SEASONS)
    results = []
    for name, cols in (("efficiency", EFFICIENCY_CORE), ("fantasy", FANTASY)):
        for version in ("same_game", "next_game"):
            src = pg[cols] if version == "same_game" else _lagged(pg, cols)
            df = pd.concat([src, pg[["position", "total_wpa"]]], axis=1)
            if version == "next_game":
                df = df[src.notna().any(axis=1)]
            X = _design(df, cols)
            fr, te = fit_rows.loc[df.index], test_rows.loc[df.index]
            model = _ridge().fit(X[fr], df.loc[fr, "total_wpa"])
            pred = model.predict(X[te])
            results.append({"feature_set": name, "version": version, "n_test": int(te.sum()),
                            "r2_test": r2_score(df.loc[te, "total_wpa"], pred)})
    out = pd.DataFrame(results)
    out.to_csv(config.OUTPUT_DIR / "q6_outcome_r2.csv", index=False)
    return out
