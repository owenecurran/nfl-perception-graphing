"""The two compared models, both trained from scratch:

  Model 1  PyTorch MLP classifier: numeric features + learned position/team embeddings ->
           fully connected ReLU layers with dropout -> 3-class output (softmax inside the loss).
           Adam, class-weighted cross-entropy, early stopping on validation macro-F1.
  Model 2  Multinomial logistic regression (scikit-learn), same inputs with one-hot
           position/team, class_weight="balanced".

Each feature group (fantasy / efficiency / all) is combined with the same shared context
(PERCEPTION_CONTEXT: game situation, his usual pageviews, recent output, news flags, pay/draft).
Both get the same Preprocessor: medians from the training rows fill gaps (with a missing-value
indicator per column that has gaps) and numeric columns are standardized with training stats.
"""
import copy

import numpy as np
import pandas as pd
import sklearn
import torch
from torch import nn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

import config
from src.features import CONTEXT, EFFICIENCY, FANTASY, TRADITIONAL

# Shared context every feature group gets (added Dec 12), so the fantasy-vs-efficiency comparison
# (Q2) stays fair. Chosen on the validation years only (2024, and 2023 trained on 2021-22): each
# group's MLP rose about 0.02-0.04 macro-F1 in both years, logistic regression 0.01-0.03.
RECENT_OUTPUT = ["prev4_ppr", "season_to_date_ppr", "prev_season_ppr", "expected_ppr",
                 "n_prior_games", "offense_pct"]                        # src/expected.py, snap share
NEWS_FLAGS = ["injury_pre", "injured_in_game", "returning", "team_changed", "trade_window",
              "snap_limited"]                                          # src/flags.py
PAY_DRAFT = ["pay_z", "cap_pct", "draft_pick", "first_round"]          # features.add_pay_and_draft
PERCEPTION_CONTEXT = CONTEXT + ["log_baseline_views"] + RECENT_OUTPUT + NEWS_FLAGS + PAY_DRAFT
FEATURE_GROUPS = {
    "fantasy": FANTASY + ["surprise_z"],
    "efficiency": EFFICIENCY + ["impact_score"],
    "all": FANTASY + ["surprise_z"] + TRADITIONAL + EFFICIENCY + ["impact_score"],
}
N_CLASSES = 3


class Preprocessor:
    def __init__(self, numeric_cols):
        self.numeric_cols = numeric_cols

    def fit(self, df):
        X = df[self.numeric_cols].astype(float)
        self.cols = [c for c in self.numeric_cols if X[c].notna().any()]
        X = X[self.cols]
        self.medians = X.median()
        self.flag_cols = [c for c in self.cols if X[c].isna().any()]
        filled = self._fill(X)
        self.mean, self.std = filled.mean(), filled.std().replace(0, 1)
        self.positions = {p: i + 1 for i, p in enumerate(sorted(df["position"].dropna().unique()))}
        self.teams = {t: i + 1 for i, t in enumerate(sorted(df["team"].dropna().unique()))}
        return self

    def _fill(self, X):
        out = X.fillna(self.medians)
        for c in self.flag_cols:
            out[f"{c}_missing"] = X[c].isna().astype(float)
        return out

    def numeric(self, df):
        X = self._fill(df[self.cols].astype(float))
        base = (X[self.cols] - self.mean[self.cols]) / self.std[self.cols]
        flags = X[[f"{c}_missing" for c in self.flag_cols]]
        return pd.concat([base, flags], axis=1).to_numpy(np.float32)

    def categories(self, df):
        pos = df["position"].map(self.positions).fillna(0).astype(int).to_numpy()
        team = df["team"].map(self.teams).fillna(0).astype(int).to_numpy()
        return pos, team

    def onehot(self, df):
        pos, team = self.categories(df)
        P = np.eye(len(self.positions) + 1, dtype=np.float32)[pos]
        T = np.eye(len(self.teams) + 1, dtype=np.float32)[team]
        return np.hstack([self.numeric(df), P[:, 1:], T[:, 1:]])


def class_weights(y):
    counts = np.bincount(y.astype(int), minlength=N_CLASSES).astype(float)
    return len(y) / (N_CLASSES * np.maximum(counts, 1))


# ------------------------------------------------------------------ Model 1: MLP
class PerceptionMLP(nn.Module):
    def __init__(self, n_numeric, n_positions, n_teams, hidden=64, layers=2, dropout=0.2,
                 pos_dim=2, team_dim=4):
        super().__init__()
        self.pos_emb = nn.Embedding(n_positions + 1, pos_dim)     # index 0 = unknown
        self.team_emb = nn.Embedding(n_teams + 1, team_dim)
        blocks, width = [], n_numeric + pos_dim + team_dim
        for _ in range(layers):
            blocks += [nn.Linear(width, hidden), nn.ReLU(), nn.Dropout(dropout)]
            width = hidden
        self.body = nn.Sequential(*blocks)
        self.out = nn.Linear(width, N_CLASSES)                   # logits; softmax is in the loss

    def forward(self, x, pos, team):
        h = torch.cat([x, self.pos_emb(pos), self.team_emb(team)], dim=1)
        return self.out(self.body(h))


def _tensors(prep, df):
    pos, team = prep.categories(df)
    return (torch.tensor(prep.numeric(df)), torch.tensor(pos), torch.tensor(team))


def train_mlp(prep, train_df, val_df, params, max_epochs=200, patience=15, fixed_epochs=None):
    """Train with early stopping on validation macro-F1. If fixed_epochs is given (refit on
    train+val), train exactly that long with no validation set. Returns model, history."""
    torch.manual_seed(config.RANDOM_SEED)
    X, P, T = _tensors(prep, train_df)
    y = torch.tensor(train_df["label"].astype(int).to_numpy())
    model = PerceptionMLP(X.shape[1], len(prep.positions), len(prep.teams), hidden=params["hidden"],
                          layers=params["layers"], dropout=params["dropout"],
                          team_dim=params["team_dim"])
    opt = torch.optim.Adam(model.parameters(), lr=params["lr"], weight_decay=params["weight_decay"])
    loss_fn = nn.CrossEntropyLoss(weight=torch.tensor(class_weights(y.numpy()), dtype=torch.float32))
    history, best, best_state, since_best = [], -1, None, 0
    epochs = fixed_epochs or max_epochs
    for epoch in range(1, epochs + 1):
        model.train()
        order = torch.randperm(len(y))
        total = 0.0
        for i in range(0, len(y), params["batch_size"]):
            b = order[i:i + params["batch_size"]]
            opt.zero_grad()
            loss = loss_fn(model(X[b], P[b], T[b]), y[b])
            loss.backward()
            opt.step()
            total += loss.item() * len(b)
        row = {"epoch": epoch, "train_loss": total / len(y)}
        if val_df is not None and fixed_epochs is None:
            pred = predict_mlp(model, prep, val_df)
            row["val_macro_f1"] = f1_score(val_df["label"].astype(int), pred, average="macro")
            if row["val_macro_f1"] > best:
                best, best_state, since_best = row["val_macro_f1"], copy.deepcopy(model.state_dict()), 0
                row["best"] = True
            else:
                since_best += 1
        history.append(row)
        if val_df is not None and fixed_epochs is None and since_best >= patience:
            break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, pd.DataFrame(history)


@torch.no_grad()
def predict_proba_mlp(model, prep, df):
    model.eval()
    X, P, T = _tensors(prep, df)
    return torch.softmax(model(X, P, T), dim=1).numpy()


def predict_mlp(model, prep, df):
    return predict_proba_mlp(model, prep, df).argmax(axis=1)


# ------------------------------------------------------------------ Model 2: logistic regression
def _sklearn_at_least(major, minor):
    v = sklearn.__version__.split(".")
    return (int(v[0]), int(v[1])) >= (major, minor)


def train_logreg(prep, train_df, params):
    l1 = params["penalty"] == "l1"
    solver = "saga" if l1 else "lbfgs"
    if _sklearn_at_least(1, 8):          # scikit-learn 1.8 replaced `penalty` with `l1_ratio`
        reg = {"l1_ratio": 1.0 if l1 else 0.0}
    else:
        reg = {"penalty": params["penalty"]}
    # random_state: the saga solver (L1) shuffles the rows, so without a seed an unconverged fit
    # gave slightly different scores on every run (Dec 12)
    model = LogisticRegression(C=params["C"], solver=solver, class_weight="balanced",
                               max_iter=5000, random_state=config.RANDOM_SEED, **reg)
    model.fit(prep.onehot(train_df), train_df["label"].astype(int))
    return model


def predict_logreg(model, prep, df):
    return model.predict(prep.onehot(df))


# ------------------------------------------------------------------ random search spaces
def sample_mlp_params(rng):
    return {"hidden": int(rng.choice([32, 64, 128])), "layers": int(rng.choice([1, 2, 3])),
            "dropout": float(rng.choice([0.0, 0.1, 0.2, 0.3, 0.5])),
            "lr": float(10 ** rng.uniform(-4, -2)), "weight_decay": float(10 ** rng.uniform(-6, -3)),
            "batch_size": int(rng.choice([64, 128, 256])), "team_dim": int(rng.choice([2, 4, 8]))}


def sample_logreg_params(rng):
    return {"C": float(10 ** rng.uniform(-3, 1)), "penalty": str(rng.choice(["l1", "l2"]))}
