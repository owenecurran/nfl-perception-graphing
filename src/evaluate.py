"""Metrics: macro-F1 (main), per-class precision/recall, confusion matrices, and
player-clustered bootstrap confidence intervals for macro-F1 and for differences between runs."""
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix, f1_score

import config


def macro_f1(y, pred):
    return f1_score(y, pred, average="macro", labels=list(config.LABELS))


def report(y, pred):
    rep = classification_report(y, pred, labels=list(config.LABELS),
                                target_names=list(config.LABELS.values()), output_dict=True,
                                zero_division=0)
    cm = confusion_matrix(y, pred, labels=list(config.LABELS))
    cm = pd.DataFrame(cm, index=[f"true_{v}" for v in config.LABELS.values()],
                      columns=[f"pred_{v}" for v in config.LABELS.values()])
    return pd.DataFrame(rep).T, cm


def bootstrap_ci(y, preds, groups, reps=config.BOOTSTRAP_REPS, seed=config.RANDOM_SEED):
    """preds: dict name -> predictions on the same rows. Resamples whole players.
    Returns a table of macro-F1 CIs per run and for each pairwise difference."""
    rng = np.random.default_rng(seed)
    y, groups = np.asarray(y), np.asarray(groups)
    players = np.unique(groups)
    rows_by_player = {p: np.where(groups == p)[0] for p in players}
    names = list(preds)
    draws = {n: [] for n in names}
    for _ in range(reps):
        pick = rng.choice(players, size=len(players), replace=True)
        idx = np.concatenate([rows_by_player[p] for p in pick])
        for n in names:
            draws[n].append(macro_f1(y[idx], np.asarray(preds[n])[idx]))
    out = []
    for n in names:
        d = np.array(draws[n])
        out.append({"comparison": n, "macro_f1": macro_f1(y, preds[n]),
                    "ci_low": np.percentile(d, 2.5), "ci_high": np.percentile(d, 97.5)})
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            d = np.array(draws[a]) - np.array(draws[b])
            out.append({"comparison": f"{a} minus {b}",
                        "macro_f1": macro_f1(y, preds[a]) - macro_f1(y, preds[b]),
                        "ci_low": np.percentile(d, 2.5), "ci_high": np.percentile(d, 97.5)})
    return pd.DataFrame(out)
