"""Tune, refit and test both models on each feature group (questions 1 and 2).

For each feature group (fantasy / efficiency / all), each model:
  1. random search on train (2021-23), scored by macro-F1 on validation (2024)
  2. refit the best settings on train + validation (MLP: same number of epochs as its best run)
  3. predict the test seasons (2025-26)
Writes outputs/metrics_test.csv, bootstrap CIs, confusion matrices, test predictions,
MLP training histories and logistic-regression coefficients.
"""
import json

import numpy as np
import pandas as pd

import config
from src import evaluate as ev
from src import models as M


def split(df):
    labeled = df[df["label"].notna()].copy()
    labeled["label"] = labeled["label"].astype(int)
    return (labeled[labeled["season"].isin(config.TRAIN_SEASONS)],
            labeled[labeled["season"].isin(config.VAL_SEASONS)],
            labeled[labeled["season"].isin(config.TEST_SEASONS)])


def _tune_mlp(cols, train, val, n_trials, rng):
    prep = M.Preprocessor(cols).fit(train)
    best = None
    for _ in range(n_trials):
        params = M.sample_mlp_params(rng)
        model, hist = M.train_mlp(prep, train, val, params)
        score = hist["val_macro_f1"].max()
        if best is None or score > best[0]:
            best = (score, params, int(hist.loc[hist["val_macro_f1"].idxmax(), "epoch"]), hist)
    return best


def _tune_logreg(cols, train, val, n_trials, rng):
    prep = M.Preprocessor(cols).fit(train)
    best = None
    for _ in range(n_trials):
        params = M.sample_logreg_params(rng)
        model = M.train_logreg(prep, train, params)
        score = ev.macro_f1(val["label"], M.predict_logreg(model, prep, val))
        if best is None or score > best[0]:
            best = (score, params)
    return best


def run(df, n_trials=config.N_TUNING_TRIALS, groups=None):
    rng = np.random.default_rng(config.RANDOM_SEED)
    train, val, test = split(df)
    print(f"Labeled rows  train {len(train)}  val {len(val)}  test {len(test)}")
    print("Train class counts:", train["label"].value_counts().sort_index().to_dict())
    full = pd.concat([train, val])
    preds, metrics, settings = {}, [], {}
    for group in groups or M.FEATURE_GROUPS:
        cols = M.FEATURE_GROUPS[group] + M.PERCEPTION_CONTEXT
        cols = [c for c in cols if c in df.columns]

        # Model 1: MLP
        score, params, best_epoch, hist = _tune_mlp(cols, train, val, n_trials, rng)
        hist.to_csv(config.OUTPUT_DIR / f"mlp_history_{group}.csv", index=False)
        prep = M.Preprocessor(cols).fit(full)
        mlp, _ = M.train_mlp(prep, full, None, params, fixed_epochs=best_epoch)
        preds[f"mlp_{group}"] = M.predict_mlp(mlp, prep, test)
        settings[f"mlp_{group}"] = {**params, "epochs": best_epoch, "val_macro_f1": score}

        # Model 2: logistic regression
        lscore, lparams = _tune_logreg(cols, train, val, n_trials, rng)
        lprep = M.Preprocessor(cols).fit(full)
        logreg = M.train_logreg(lprep, full, lparams)
        preds[f"logreg_{group}"] = M.predict_logreg(logreg, lprep, test)
        settings[f"logreg_{group}"] = {**lparams, "val_macro_f1": lscore}
        if group == "all":
            names = lprep.cols + [f"{c}_missing" for c in lprep.flag_cols] + \
                [f"pos_{p}" for p in lprep.positions] + [f"team_{t}" for t in lprep.teams]
            coef = pd.DataFrame(logreg.coef_.T, index=names,
                                columns=[config.LABELS[c] for c in logreg.classes_])
            coef.to_csv(config.OUTPUT_DIR / "logreg_coefficients_all.csv")

        for name in (f"mlp_{group}", f"logreg_{group}"):
            rep, cm = ev.report(test["label"], preds[name])
            cm.to_csv(config.OUTPUT_DIR / f"confusion_{name}.csv")
            metrics.append({"run": name, "macro_f1": ev.macro_f1(test["label"], preds[name]),
                            **{f"recall_{k}": rep.loc[k, "recall"] for k in config.LABELS.values()},
                            **{f"precision_{k}": rep.loc[k, "precision"] for k in config.LABELS.values()}})
            print(f"  {name:22s} test macro-F1 {metrics[-1]['macro_f1']:.3f}")

    metrics = pd.DataFrame(metrics)
    metrics.to_csv(config.OUTPUT_DIR / "metrics_test.csv", index=False)
    ev.bootstrap_ci(test["label"], preds, test["player_id"]).to_csv(
        config.OUTPUT_DIR / "bootstrap_macro_f1.csv", index=False)
    out = test[["player_id", "player_display_name", "season", "week", "game_id", "label"]].copy()
    for name, p in preds.items():
        out[f"pred_{name}"] = p
    out.to_csv(config.OUTPUT_DIR / "test_predictions.csv", index=False)
    with open(config.OUTPUT_DIR / "best_settings.json", "w") as f:
        json.dump(settings, f, indent=2)
    return metrics, out
