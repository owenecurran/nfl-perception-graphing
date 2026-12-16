# %% [markdown]
# # Report charts
# Run the whole file (`python make_charts.py`) to save every figure as a PNG, or run it cell by
# cell in VS Code (click "Run Cell" above each `# %%`) to see each chart inline.
# Figures are saved to `outputs/<run>/figures/`. A synthetic test run gets a red
# "SYNTHETIC TEST DATA" stamp on every chart so it can't end up in the report by accident.

# %% Setup
import json
import sys
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import PathPatch
from matplotlib.path import Path as MplPath
from sklearn.metrics import f1_score

import config

INTERACTIVE = "ipykernel" in sys.modules           # VS Code interactive window / notebook
if not INTERACTIVE:
    matplotlib.use("Agg")

USE_SYNTHETIC = None        # None = real outputs if they exist, else the synthetic test run
real_dir, synth_dir = config.OUTPUT_DIR, config.OUTPUT_DIR / "SYNTHETIC_TEST_ONLY"
if USE_SYNTHETIC is None:
    USE_SYNTHETIC = not (real_dir / "metrics_test.csv").exists()
RUN = synth_dir if USE_SYNTHETIC else real_dir
LABELED = config.PROCESSED_DIR / ("labeled_SYNTHETIC.parquet" if USE_SYNTHETIC else "labeled.parquet")
FIG_DIR = RUN / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)
print(f"Reading {RUN}  ({'SYNTHETIC test data' if USE_SYNTHETIC else 'real data'})")

# Palette: validated reference palette (light mode). Blue/orange/aqua = series 1-3;
# favorable/unfavorable use the blue<->red diverging poles with a gray neutral for "none".
INK, INK_2 = "#191919", "#666666"
GRID, AXIS = "#e7e7e7", "#c2c2c2"
SERIES = ["#257de0", "#f47230", "#00b894"]
FAV, UNFAV, NONE = "#257de0", "#ec4647", "#b4b4b4"
SEQ_BLUE = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]

plt.rcParams.update({
    "font.family": ["Segoe UI", "Inter", "DejaVu Sans"], "font.size": 10,
    "text.color": INK, "axes.labelcolor": INK_2, "axes.edgecolor": AXIS,
    "xtick.color": INK_2, "ytick.color": INK_2, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.axisbelow": True, "legend.frameon": False, "figure.dpi": 110, "savefig.dpi": 200,
    "axes.titlesize": 12, "axes.titleweight": "semibold", "axes.titlelocation": "left",
})


def finish(fig, name):
    if USE_SYNTHETIC:
        fig.text(0.99, 0.01, "SYNTHETIC TEST DATA - not results", ha="right", va="bottom",
                 color="#ec4647", fontsize=8, fontweight="semibold")
    fig.savefig(FIG_DIR / f"{name}.png", bbox_inches="tight", facecolor="white")
    if INTERACTIVE:
        plt.show()
    plt.close(fig)
    print("saved", FIG_DIR / f"{name}.png")


def rounded_bar(ax, x, height, width, color, radius_frac=0.18, horizontal=False):
    """Bar with a rounded data end and a square baseline (from the chart style guide)."""
    r = min(width * radius_frac, abs(height) / 2) if height else 0
    s = 1 if height >= 0 else -1
    if not horizontal:
        x0, x1, y1 = x - width / 2, x + width / 2, height
        verts = [(x0, 0), (x0, y1 - s * r), (x0, y1), (x0 + r, y1), (x1 - r, y1), (x1, y1),
                 (x1, y1 - s * r), (x1, 0), (x0, 0)]
    else:
        y0, y1, x1 = x - width / 2, x + width / 2, height
        verts = [(0, y0), (x1 - s * r, y0), (x1, y0), (x1, y0 + r), (x1, y1 - r), (x1, y1),
                 (x1 - s * r, y1), (0, y1), (0, y0)]
    codes = [MplPath.MOVETO, MplPath.LINETO, MplPath.CURVE3, MplPath.CURVE3, MplPath.LINETO,
             MplPath.CURVE3, MplPath.CURVE3, MplPath.LINETO, MplPath.CLOSEPOLY]
    ax.add_patch(PathPatch(MplPath(verts, codes), facecolor=color, edgecolor="none"))


def load(name):
    path = RUN / f"{name}.csv"
    return pd.read_csv(path) if path.exists() else None


GROUPS = ["fantasy", "efficiency", "all"]
GROUP_NAMES = {"fantasy": "Fantasy only", "efficiency": "Efficiency only", "all": "All features"}
MODELS = {"mlp": "MLP", "logreg": "Logistic regression"}

# %% Figure 1 - Q1/Q2: test macro-F1 by model and feature group, with bootstrap 95% CIs
boot = load("bootstrap_macro_f1").set_index("comparison")
fig, ax = plt.subplots(figsize=(7, 4))
width = 0.28
for i, (key, name) in enumerate(MODELS.items()):
    for j, g in enumerate(GROUPS):
        row = boot.loc[f"{key}_{g}"]
        x = j + (i - 0.5) * (width + 0.04)
        rounded_bar(ax, x, row["macro_f1"], width, SERIES[i])
        ax.plot([x, x], [row["ci_low"], row["ci_high"]], color=INK, lw=1.2, solid_capstyle="round")
        ax.text(x, row["ci_high"] + 0.012, f"{row['macro_f1']:.2f}", ha="center", va="bottom",
                fontsize=8.5, color=INK)
    ax.bar(0, 0, color=SERIES[i], label=name)                  # legend handle
# Baseline: always answering "none" (macro-F1 of a constant guess; uniform random guessing
# would score lower still, because the reactions are rare)
test_labels = load("test_predictions")["label"]
always_none = f1_score(test_labels, np.zeros(len(test_labels), dtype=int), average="macro",
                       labels=list(config.LABELS))
ax.axhline(always_none, color=INK_2, lw=1, label="Always 'none'")
ax.set_xticks(range(len(GROUPS)), [GROUP_NAMES[g] for g in GROUPS])
ax.set_xlim(-0.6, len(GROUPS) - 0.4)
ax.set_ylim(0, max(boot["ci_high"]) + 0.16)
ax.set_ylabel("Test macro-F1 (2025-26)")
ax.grid(axis="x", visible=False)
ax.set_title("Which stats predict public perception?")
ax.legend(loc="upper center", ncols=3, fontsize=9)
finish(fig, "fig1_macro_f1")

# %% Figure 2 - confusion matrices for the all-features runs (row-normalized color, counts printed)
fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.8))
cmap = matplotlib.colors.LinearSegmentedColormap.from_list("seq", SEQ_BLUE)
for ax, (key, name) in zip(axes, MODELS.items()):
    cm = pd.read_csv(RUN / f"confusion_{key}_all.csv", index_col=0)
    share = cm.div(cm.sum(axis=1).replace(0, 1), axis=0).to_numpy()
    ax.imshow(share, cmap=cmap, vmin=0, vmax=1)
    for r in range(share.shape[0]):
        for c in range(share.shape[1]):
            ax.text(c, r, f"{cm.iat[r, c]:,}\n{share[r, c]:.0%}", ha="center", va="center",
                    fontsize=8.5, color="white" if share[r, c] > 0.5 else INK)
    labels = [s.replace("true_", "") for s in cm.index]
    ax.set_xticks(range(3), labels)
    ax.set_yticks(range(3), labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.grid(False)
    ax.set_title(name)
fig.suptitle("Where each model goes wrong (all features, test seasons)", x=0.02, ha="left",
             fontweight="semibold", fontsize=12)
fig.tight_layout()
finish(fig, "fig2_confusion_all")

# %% Figure 3 - MLP training curves (two panels: loss and validation macro-F1 have different scales)
fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 3.6))
for k, g in enumerate(GROUPS):
    h = load(f"mlp_history_{g}")
    if h is None:
        continue
    a1.plot(h["epoch"], h["train_loss"], color=SERIES[k], lw=2, label=GROUP_NAMES[g])
    a2.plot(h["epoch"], h["val_macro_f1"], color=SERIES[k], lw=2, label=GROUP_NAMES[g])
    best = h.loc[h["val_macro_f1"].idxmax()]
    a2.plot(best["epoch"], best["val_macro_f1"], "o", ms=8, color=SERIES[k], mec="white", mew=2)
a1.set_title("Training loss")
a1.set_xlabel("Epoch")
a2.set_title("Validation macro-F1 (2024)")
a2.set_xlabel("Epoch")
a2.legend(loc="lower right")
fig.text(0.02, -0.04, "Dots mark the epoch early stopping kept; the final model is refit on "
         "2021-24 for that many epochs.", fontsize=8, color=INK_2)
fig.tight_layout()
finish(fig, "fig3_mlp_training")

# %% Figure 4 - logistic regression: the stats that push hardest toward each reaction
coef = pd.read_csv(RUN / "logreg_coefficients_all.csv", index_col=0)
coef = coef[~coef.index.str.startswith(("team_", "pos_")) & ~coef.index.str.endswith("_missing")]
fig, axes = plt.subplots(1, 2, figsize=(10, 4.6))
for ax, cls in zip(axes, ["favorable", "unfavorable"]):
    top = coef[cls].reindex(coef[cls].abs().sort_values(ascending=False).index[:12])[::-1]
    for i, (feat, val) in enumerate(top.items()):
        rounded_bar(ax, i, val, 0.6, SERIES[0], horizontal=True)
    ax.set_yticks(range(len(top)), top.index)
    ax.axvline(0, color=AXIS, lw=1)
    lim = top.abs().max() * 1.15
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-0.6, len(top) - 0.4)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Coefficient (standardized features)")
    ax.set_title(f"Pushes toward {cls} (right) or away (left)", fontsize=11)
fig.tight_layout()
finish(fig, "fig4_logreg_coefficients")

# %% Figure 5 - Q4 response curve: reactions by surprise, on weeks without news flags
curve = load("q4_response_curve")
q4 = load("q4_asymmetry").set_index("outcome")
fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.8))
x = np.arange(len(curve))
for col, color, name in (("share_favorable", FAV, "Favorable"), ("share_unfavorable", UNFAV, "Unfavorable")):
    a1.plot(x, curve[col], color=color, lw=2, label=name)
    a1.plot(x, curve[col], "o", ms=7, color=color, mec="white", mew=2)
def bin_label(b):
    lo, hi = b.strip("(]").split(", ")
    if lo == "-inf":
        return f"below {hi}"
    if hi == "inf":
        return f"above {lo}"
    return f"{lo} to {hi}"


a1.set_xticks(x, [bin_label(b) for b in curve["bin"]], rotation=30, ha="right", fontsize=8)
a1.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0))
a1.set_xlabel("Fantasy surprise (z): below expected  <->  above expected")
a1.set_ylabel("Share of games")
a1.set_title("Reaction direction by surprise")
a1.legend(loc="upper center")
a2.plot(x, curve["mean_spike"], color=SERIES[0], lw=2)
a2.plot(x, curve["mean_spike"], "o", ms=7, color=SERIES[0], mec="white", mew=2)
a2.set_xticks(x, a1.get_xticklabels(), rotation=30, ha="right", fontsize=8)
a2.set_xlabel("Fantasy surprise (z)")
a2.set_ylabel("Mean attention spike (log ratio)")
r = q4.loc["spike"]
a2.set_title("Attention size by surprise")
a2.text(0.5, 0.97, f"beat slope {r['beta_beat']:.2f}, miss slope {r['beta_miss']:.2f}\n"
        f"miss - beat = {r['miss_minus_beat']:.2f} [{r['ci_low']:.2f}, {r['ci_high']:.2f}]",
        transform=a2.transAxes, va="top", ha="center", fontsize=8.5, color=INK_2)
fig.tight_layout()
finish(fig, "fig5_q4_response_curve")

# %% Figure 6 - Q6: do efficiency or fantasy stats predict win probability added?
q6 = load("q6_outcome_r2")
fig, ax = plt.subplots(figsize=(6.5, 3.8))
versions = ["same_game", "next_game"]
for i, fs in enumerate(["efficiency", "fantasy"]):
    for j, v in enumerate(versions):
        val = q6[(q6["feature_set"] == fs) & (q6["version"] == v)]["r2_test"].iloc[0]
        xpos = j + (i - 0.5) * 0.32
        rounded_bar(ax, xpos, val, 0.28, SERIES[i])
        ax.text(xpos, val + 0.008, f"{val:.2f}", ha="center", va="bottom", fontsize=8.5)
    ax.bar(0, 0, color=SERIES[i], label=f"{fs.capitalize()} stats")
ax.set_xticks([0, 1], ["Same game", "Next game (previous 4-game averages)"])
ax.set_xlim(-0.6, 1.6)
ax.set_ylabel("Test R² (2025-26)")
ax.grid(axis="x", visible=False)
ax.set_title("Predicting a player's win probability added")
ax.legend(loc="upper right")
finish(fig, "fig6_q6_outcome_r2")

# %% Figure 7 - Q3 quadrant: player-season averages for the latest full season
df = pd.read_parquet(LABELED)
season = max(s for s in config.TEST_SEASONS if (df["season"] == s).sum() > 3000)
d = df[(df["season"] == season) & df["surprise_z"].notna()]
ps = d.groupby(["player_id", "player_display_name", "position"]).agg(
    x=("surprise_z", "mean"), y=("impact_z", "mean"), games=("week", "size"),
    fav=("label", lambda s: (s == 1).mean()), unf=("label", lambda s: (s == 2).mean())).reset_index()
ps = ps[ps["games"] >= 6]
ps["net"] = ps["fav"] - ps["unf"]
div = matplotlib.colors.LinearSegmentedColormap.from_list("div", [UNFAV, "#e2e2e2", FAV])
fig, ax = plt.subplots(figsize=(8.5, 6.2))
sc = ax.scatter(ps["x"], ps["y"], c=ps["net"], cmap=div, vmin=-0.5, vmax=0.5, s=46,
                edgecolors="white", linewidths=1.5)
ax.axhline(0, color=AXIS, lw=1)
ax.axvline(0, color=AXIS, lw=1)
ax.margins(x=0.15, y=0.08)
# Label the most extreme players, skipping any label that would crowd one already placed
placed = []
xr, yr = np.ptp(ps["x"]), np.ptp(ps["y"])
for row in ps.assign(dist=(ps["x"] / xr).abs() + (ps["y"] / yr).abs()).nlargest(15, "dist").itertuples():
    if any(abs(row.x - px) < 0.12 * xr and abs(row.y - py) < 0.05 * yr for px, py in placed):
        continue
    right_side = row.x > ps["x"].quantile(0.8)
    ax.annotate(row.player_display_name, (row.x, row.y), xytext=(-6 if right_side else 6, 4),
                textcoords="offset points", ha="right" if right_side else "left", fontsize=8,
                color=INK)
    placed.append((row.x, row.y))
    if len(placed) == 7:
        break
for (tx, ty, text, ha, va) in ((0.98, 0.02, "Above-expected points,\nless efficient", "right", "bottom"),
                               (0.02, 0.98, "Efficient,\nbelow-expected points", "left", "top")):
    ax.text(tx, ty, text, transform=ax.transAxes, ha=ha, va=va, fontsize=8.5, color=INK_2)
cb = fig.colorbar(sc, ax=ax, shrink=0.7, pad=0.02)
cb.set_label("Favorable minus unfavorable share", color=INK_2)
cb.outline.set_visible(False)
ax.set_xlabel("Mean fantasy surprise (z)")
ax.set_ylabel("Mean winning impact (z)")
ax.set_title(f"{season}: fantasy surprise vs. winning impact (players with 6+ games)")
ax.text(0, -0.13, "Each dot is one player's season average. Full searchable version: "
        "run build_explorer.py.", transform=ax.transAxes, fontsize=8, color=INK_2)
finish(fig, "fig7_q3_quadrant")

# %% Figure 8 - Q5: snap-limited games vs. the same players' full games
w = pd.read_csv(RUN / "q5_within_player.csv", index_col=0)
panels = [("fantasy_points_ppr", "PPR points"), ("ppr_per_snap", "PPR points per snap"),
          ("critical_share", "Critical share of reactions")]
fig, axes = plt.subplots(1, 3, figsize=(10, 3.4))
for ax, (m, title) in zip(axes, panels):
    vals = [w.loc[m, "limited"], w.loc[m, "same_players_full_games"]]
    for i, v in enumerate(vals):
        rounded_bar(ax, i, v, 0.5, SERIES[i])
        ax.text(i, v, f"{v:.2f}", ha="center", va="bottom", fontsize=8.5)
    ax.set_xticks([0, 1], ["Snap-limited", "Full games"])
    ax.set_xlim(-0.6, 1.6)
    ax.set_ylim(0, max(vals) * 1.2)
    ax.grid(axis="x", visible=False)
    ax.set_title(title, fontsize=11)
fig.suptitle("Snap-limited games vs. the same players' full games", x=0.02, ha="left",
             fontweight="semibold", fontsize=12)
fig.tight_layout()
finish(fig, "fig8_q5_snap_limits")

# %% Figure 9 - Q1 with betting lines: reactions vs. lines beaten, and which stat's swing matters
q1n, q1s = load("q1_lines_vs_reaction"), load("q1_biggest_swing")
if q1n is None or q1s is None:      # older run: compute the tables from the labeled data
    from src import analysis, prop_lines
    _old_out = config.OUTPUT_DIR
    config.OUTPUT_DIR = RUN
    q1n, q1s = analysis.q1_lines_vs_reaction(prop_lines.add_prop_summary(pd.read_parquet(LABELED)))
    config.OUTPUT_DIR = _old_out
fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={"width_ratios": [1, 1.15]})
x = np.arange(len(q1n))
for col, color, name in (("share_favorable", FAV, "Favorable"), ("share_unfavorable", UNFAV, "Unfavorable")):
    a1.plot(x, q1n[col], color=color, lw=2, label=name)
    a1.plot(x, q1n[col], "o", ms=7, color=color, mec="white", mew=2)
a1.set_xticks(x, q1n["lines_bin"], fontsize=8.5)
a1.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0))
a1.set_xlabel("Lines beaten minus lines missed that game")
a1.set_ylabel("Share of games")
a1.set_title("Reaction by lines beaten")
a1.legend(loc="upper center")
order = q1s.groupby("stat")["games"].sum().sort_values().index
beat = q1s[q1s["biggest_direction"] == "beat"].set_index("stat").reindex(order)
miss = q1s[q1s["biggest_direction"] == "missed"].set_index("stat").reindex(order)
h = 0.36
for i, stat in enumerate(order):
    rounded_bar(a2, i + h / 2 + 0.02, beat.loc[stat, "share_favorable"], h, FAV, horizontal=True)
    rounded_bar(a2, i - h / 2 - 0.02, miss.loc[stat, "share_unfavorable"], h, UNFAV, horizontal=True)
a2.barh(0, 0, color=FAV, label="Favorable, when he beat that line most")
a2.barh(0, 0, color=UNFAV, label="Unfavorable, when he missed it most")
a2.set_yticks(range(len(order)), order)
a2.set_ylim(-0.6, len(order) - 0.4)
a2.set_xlim(0, max(beat["share_favorable"].max(), miss["share_unfavorable"].max()) * 1.15)
a2.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0))
a2.grid(axis="y", visible=False)
a2.set_title("When the game's biggest swing was in...")
a2.legend(loc="upper center", bbox_to_anchor=(0.45, -0.1), ncols=2, fontsize=8.5)
fig.text(0.02, -0.07, "Lines are pre-game estimates (previous 6 games, rounded to .5) unless sportsbook lines "
         "were loaded. Weeks with trade, injury or off-field news are left out.", fontsize=8, color=INK_2)
fig.tight_layout()
finish(fig, "fig9_q1_lines")

# %% Figure 10 - Q2 by audience: what moves attention and tone in his team's subreddit vs. r/nfl
eff = load("audience_effects")
if eff is None:                     # older run: compute it from the labeled data if it has the columns
    from src import analysis
    _old_out = config.OUTPUT_DIR
    config.OUTPUT_DIR = RUN
    split = analysis.audience_split(pd.read_parquet(LABELED))
    config.OUTPUT_DIR = _old_out
    eff = split[2] if split is not None else None
if eff is None:
    print("Figure 10 skipped: labeled data has no per-audience Reddit columns (re-run run_pipeline.py)")
else:
    drivers = ["fantasy surprise (+1 SD)", "efficiency impact (+1 SD)", "team won"]
    driver_names = ["Fantasy surprise\n+1 SD", "Efficiency impact\n+1 SD", "Team won\n(vs. lost)"]
    auds = [("Own team's subreddit", SERIES[0]), ("r/nfl", SERIES[1])]
    panels = [("spike", "Reddit attention", "Change in mentions vs. his previous 4 games",
               lambda v: np.expm1(v), lambda v: f"{v:+.0%}"),
              ("tone", "Reddit tone", "Change in net tone (scale -1 to +1)",
               lambda v: v, lambda v: f"{v:+.2f}")]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    h = 0.34
    for ax, (outcome, title, xlabel, tf, fmt) in zip(axes, panels):
        e = eff[(eff["outcome"] == outcome) & eff["driver"].isin(drivers)
                & eff["audience"].isin([a for a, _ in auds])].set_index(["audience", "driver"])
        span = tf(e[["ci_low", "ci_high"]].to_numpy())
        pad = 0.03 * (span.max() - min(span.min(), 0))
        for i, drv in enumerate(drivers):
            y0 = len(drivers) - 1 - i                         # first driver on top
            for j, (aud, color) in enumerate(auds):
                y = y0 + (h / 2 + 0.02) * (1 if j == 0 else -1)
                r = e.loc[(aud, drv)]
                v, lo, hi = tf(r["estimate"]), tf(r["ci_low"]), tf(r["ci_high"])
                rounded_bar(ax, y, v, h, color, horizontal=True)
                ax.plot([lo, hi], [y, y], color=INK, lw=1.2, solid_capstyle="round")
                ax.text(hi + pad if v >= 0 else lo - pad, y, fmt(v), va="center",
                        ha="left" if v >= 0 else "right", fontsize=8.5, color=INK)
        ax.axvline(0, color=AXIS, lw=1)
        lo_all, hi_all = min(span.min(), 0), max(span.max(), 0)
        ax.set_xlim(lo_all - 0.22 * (hi_all - lo_all) * (lo_all < 0), hi_all + 0.22 * (hi_all - lo_all))
        ax.set_yticks(range(len(drivers)), driver_names[::-1])
        ax.set_ylim(-0.6, len(drivers) - 0.4)
        ax.grid(axis="y", visible=False)
        if outcome == "spike":
            ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0))
        ax.set_xlabel(xlabel)
        ax.set_title(title, fontsize=11)
    for aud, color in auds:
        axes[0].barh(0, 0, color=color, label=aud)            # legend handles
    fig.legend(loc="upper right", ncols=2, fontsize=9, bbox_to_anchor=(0.99, 1.0))
    fig.suptitle("Q2 by audience: own fans vs. r/nfl", x=0.02, ha="left",
                 fontweight="semibold", fontsize=12)
    n_tone = int(eff.loc[eff["outcome"] == "tone", "player_games"].iloc[0])
    fig.text(0.02, -0.06, "Each bar holds the other two fixed (plus prime time, home, baseline views, position). "
             "Weeks without news. Lines: 95% CIs clustered by player.\n"
             f"Tone: the {n_tone:,} games where both audiences have 3+ toned comments. Team subreddits "
             "count only their own players; r/nfl mixes both teams' fans with neutral fans.",
             fontsize=8, color=INK_2)
    fig.tight_layout()
    finish(fig, "fig10_q2_audiences")

# %% Figure 11 - how long a reaction lasts: Wikipedia views day by day around game day
dur, dur_test = load("reaction_duration"), load("reaction_duration_test")
if dur is None and not USE_SYNTHETIC and (config.PERCEPTION_DIR / "wiki_daily.parquet").exists():
    from src import analysis
    _old_out = config.OUTPUT_DIR
    config.OUTPUT_DIR = RUN
    from src.labels import wiki_views
    dur, dur_test = analysis.reaction_duration(pd.read_parquet(LABELED), wiki_views())
    config.OUTPUT_DIR = _old_out
if dur is None:
    print("Figure 11 skipped: no reaction_duration.csv (needs real Wikipedia data)")
else:
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    styles = [("no reaction", NONE, "No reaction"), ("unfavorable", UNFAV, "Unfavorable"),
              ("favorable", FAV, "Favorable")]
    for key, color, name in styles:
        c = dur[dur["reaction"] == key].sort_values("day")
        n = int(c.loc[c["day"] == 0, "player_games"].iloc[0])
        ax.plot(c["day"], c["views_vs_usual"], color=color, lw=2, label=f"{name} ({n:,} games)")
        ax.plot(c["day"], c["views_vs_usual"], "o", ms=6, color=color, mec="white", mew=1.5)
        last = c.iloc[-1]
        ax.annotate(f"{last['views_vs_usual']:.1f}×", (last["day"], last["views_vs_usual"]),
                    xytext=(8, 0), textcoords="offset points", va="center", fontsize=8.5, color=INK)
    ax.axhline(1, color=INK_2, lw=1, ls=(0, (4, 3)))
    ax.text(dur["day"].min(), 1.04, "his usual day", fontsize=8, color=INK_2, va="bottom")
    ax.axvline(0, color=AXIS, lw=1)
    ax.set_yscale("log")
    ax.set_yticks([0.5, 1, 2, 5, 10], ["0.5×", "1×", "2×", "5×", "10×"])
    ax.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.set_xticks(sorted(dur["day"].unique()))
    ax.set_xlim(dur["day"].min() - 0.3, dur["day"].max() + 0.8)
    ax.set_xlabel("Days from game day")
    ax.set_ylabel("Wikipedia views vs. his usual day")
    ax.set_title("Wikipedia views around game day, by reaction")
    ax.legend(loc="upper right", fontsize=8.5)
    note = ("Weeks without news; only games with his next game 7+ days later. Usual = median daily views "
            "over the 14 days before. Geometric means.")
    if dur_test is not None:
        t = dur_test.iloc[-1]
        note += (f"\nDays 3-5, same peak, holding the game fixed: unfavorable minus favorable "
                 f"{t['unfavorable_minus_favorable']:+.2f} log points [{t['ci_low']:.2f}, {t['ci_high']:.2f}].")
    ax.text(0, -0.2, note, transform=ax.transAxes, fontsize=8, color=INK_2, va="top")
    finish(fig, "fig11_reaction_duration")

# %% Figure 12 - Q3 luck: is a fantasy point from TD luck rewarded like one from his chances?
luck = load("q3_luck")
if luck is None and "chances_ppr" in pd.read_parquet(LABELED, columns=None).columns:
    from src import analysis
    _old_out = config.OUTPUT_DIR
    config.OUTPUT_DIR = RUN
    luck = analysis.q3_luck(pd.read_parquet(LABELED))
    config.OUTPUT_DIR = _old_out
if luck is None:
    print("Figure 12 skipped: labeled data has no expected-points columns (re-run run_pipeline.py)")
else:
    parts = ["from his chances", "TDs above expected", "yards and catches above expected"]
    part_names = ["Points from\nhis chances", "TD points above\nexpected (TD luck)",
                  "Yards and catches\nabove expected"]
    panels = [("spike", "Attention", "Change in attention per 10 fantasy points",
               lambda v: np.expm1(10 * v), lambda v: f"{v:+.0%}"),
              ("tone", "Tone", "Change in net tone per 10 fantasy points",
               lambda v: 10 * v, lambda v: f"{v:+.2f}")]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.6))
    for ax, (outcome, title, xlabel, tf, fmt) in zip(axes, panels):
        e = luck[(luck["outcome"] == outcome) & (luck["positions"] == "all positions")].set_index("part")
        span = tf(e.loc[parts, ["ci_low", "ci_high"]].to_numpy())
        pad = 0.03 * span.max()
        for i, p in enumerate(parts):
            y = len(parts) - 1 - i
            v, lo, hi = (tf(e.loc[p, k]) for k in ("per_point", "ci_low", "ci_high"))
            rounded_bar(ax, y, v, 0.5, SERIES[0], horizontal=True)
            ax.plot([lo, hi], [y, y], color=INK, lw=1.2, solid_capstyle="round")
            ax.text(hi + pad, y, fmt(v), va="center", ha="left", fontsize=8.5, color=INK)
        ax.axvline(0, color=AXIS, lw=1)
        ax.set_xlim(0, span.max() * 1.25)
        ax.set_yticks(range(len(parts)), part_names[::-1])
        ax.set_ylim(-0.6, len(parts) - 0.4)
        ax.grid(axis="y", visible=False)
        if outcome == "spike":
            ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0))
        ax.set_xlabel(xlabel)
        ax.set_title(title, fontsize=11)
    fig.suptitle("Q3: fantasy points split by where they came from", x=0.02, ha="left",
                 fontweight="semibold", fontsize=12)
    n_s = int(luck.loc[(luck["outcome"] == "spike") & (luck["positions"] == "all positions"), "player_games"].iloc[0])
    n_t = int(luck.loc[(luck["outcome"] == "tone") & (luck["positions"] == "all positions"), "player_games"].iloc[0])
    fig.text(0.02, -0.08, "Expected points from his chances: ffopportunity (ffverse, via nflverse). Each bar holds the "
             "other parts, pre-game expected points, result, prime time,\nhome, baseline views and position fixed. "
             f"Weeks without news. Lines: 95% CIs clustered by player. Attention: {n_s:,} games; "
             f"tone: {n_t:,} games with 3+ toned items.", fontsize=8, color=INK_2)
    fig.tight_layout()
    finish(fig, "fig12_q3_luck")

# %% Figure 13 - pay and pedigree: is a highly paid or first-round player judged differently?
pay = load("pay_pedigree")
if pay is None and "pay_z" in pd.read_parquet(LABELED).columns:
    from src import analysis
    _old_out = config.OUTPUT_DIR
    config.OUTPUT_DIR = RUN
    pay = analysis.pay_and_pedigree(pd.read_parquet(LABELED))
    config.OUTPUT_DIR = _old_out
if pay is None:
    print("Figure 13 skipped: labeled data has no pay columns (re-run run_pipeline.py)")
else:
    rows = [("across players", "pay +1 SD", "Paid 1 SD more\n(vs. other players)"),
            ("within player", "pay +1 SD", "Paid 1 SD more\n(same player, after a raise)"),
            ("across players", "first-round pick", "First-round pick")]
    panels = [("spike", "Attention", "Change in attention", lambda v: np.expm1(v), lambda v: f"{v:+.1%}"),
              ("tone", "Tone", "Change in net tone (scale -1 to +1)", lambda v: v, lambda v: f"{v:+.3f}")]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.6))
    for ax, (outcome, title, xlabel, tf, fmt) in zip(axes, panels):
        e = pay[pay["outcome"] == outcome].set_index(["version", "term"])
        vals = [[tf(e.loc[(v, t), k]) for k in ("estimate", "ci_low", "ci_high")] for v, t, _ in rows]
        lo_all, hi_all = min(min(x[1] for x in vals), 0), max(max(x[2] for x in vals), 0)
        pad = 0.03 * (hi_all - lo_all)
        for i, (v, lo, hi) in enumerate(vals):
            y = len(rows) - 1 - i
            rounded_bar(ax, y, v, 0.5, SERIES[0], horizontal=True)
            ax.plot([lo, hi], [y, y], color=INK, lw=1.2, solid_capstyle="round")
            ax.text(hi + pad if v >= 0 else lo - pad, y, fmt(v), va="center",
                    ha="left" if v >= 0 else "right", fontsize=8.5, color=INK)
        ax.axvline(0, color=AXIS, lw=1)
        ax.set_xlim(lo_all - 0.3 * (hi_all - lo_all) * (lo_all < 0), hi_all + 0.3 * (hi_all - lo_all))
        ax.set_yticks(range(len(rows)), [r[2] for r in rows][::-1])
        ax.set_ylim(-0.6, len(rows) - 0.4)
        ax.grid(axis="y", visible=False)
        if outcome == "spike":
            ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0))
        ax.set_xlabel(xlabel)
        ax.set_title(title, fontsize=11)
    fig.suptitle("Pay and draft pedigree, for the same game", x=0.02, ha="left",
                 fontweight="semibold", fontsize=12)
    t = pay[(pay["outcome"] == "tone") & (pay["version"] == "within player")].iloc[0]
    fig.text(0.02, -0.08, "Pay: contract's yearly average as a share of the cap, standardized within position "
             "(OverTheCap via nflverse). Holding fixed: fantasy surprise, efficiency impact,\npre-game "
             "expected points, result, prime time, home, his usual Wikipedia views, position. Weeks without "
             f"news. Lines: 95% CIs clustered by player. Same player: {int(t['players'])} players whose pay changed.",
             fontsize=8, color=INK_2)
    fig.tight_layout()
    finish(fig, "fig13_pay_pedigree")

# %% Figures 14-15 - who is judged harsher (or kinder) than games like theirs?
harsh_p, harsh_t, harsh_s = load("harsher_players"), load("harsher_teams"), load("harsher_summary")
if harsh_p is None and not USE_SYNTHETIC:
    from src import analysis
    _old_out = config.OUTPUT_DIR
    config.OUTPUT_DIR = RUN
    _res = analysis.judged_harsher(pd.read_parquet(LABELED))
    config.OUTPUT_DIR = _old_out
    if _res is not None:
        harsh_p, harsh_t, harsh_s = _res
if harsh_p is None:
    print("Figures 14-15 skipped: no harsher_*.csv (needs real data: run run_pipeline.py)")
else:
    HOLD = ("Holding fixed: fantasy surprise, efficiency impact, pre-game expected points, result, "
            "prime time, home, his usual Wikipedia views, position, season. Weeks without news.")
    s_main = harsh_s[(harsh_s["ranking"] == "players") & (harsh_s["matching"] == "full name or nickname")].iloc[0]

    # Figure 14: the 10 harshest and 10 kindest players
    n_side = 10
    top = pd.concat([harsh_p.head(n_side), harsh_p.tail(n_side)])
    rows = list(top.itertuples())
    ys = [len(rows) - i + (1 if i < n_side else 0) for i in range(len(rows))]   # gap between the halves
    fig, ax = plt.subplots(figsize=(8, 7.4))
    span = np.r_[top["ci_low"], top["ci_high"], top["effect_any_mention"].dropna()]
    pad = 0.02 * (span.max() - span.min())
    for y, r in zip(ys, rows):
        color = UNFAV if r.effect < 0 else FAV
        ax.plot([r.ci_low, r.ci_high], [y, y], color=INK, lw=1.2, solid_capstyle="round", zorder=2)
        if pd.notna(r.effect_any_mention):
            ax.scatter(r.effect_any_mention, y, s=34, facecolor="white", edgecolor=INK_2, lw=1.1, zorder=3)
        ax.scatter(r.effect, y, s=58, color=color, edgecolor="white", lw=1.5, zorder=4)
        ax.text(r.ci_high + pad if r.effect >= 0 else r.ci_low - pad, y, f"{r.effect:+.2f}", va="center",
                ha="left" if r.effect >= 0 else "right", fontsize=8.5, color=INK)
    ax.axvline(0, color=AXIS, lw=1)
    ax.set_yticks(ys, [f"{r.player} ({r.position}, {int(r.games)} games)" for r in rows])
    ax.set_ylim(min(ys) - 0.8, max(ys) + 0.8)
    ax.set_xlim(span.min() - 0.12 * (span.max() - span.min()), span.max() + 0.12 * (span.max() - span.min()))
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Net tone vs. games like his (scale -1 to +1; below 0 = judged harsher)")
    ax.text(span.min() - 0.11 * (span.max() - span.min()), max(ys) + 0.55, "Judged harsher",
            fontsize=9, color=UNFAV, fontweight="semibold", va="bottom")
    ax.text(span.min() - 0.11 * (span.max() - span.min()), ys[n_side] + 0.55, "Judged kinder",
            fontsize=9, color=FAV, fontweight="semibold", va="bottom")
    ax.scatter([], [], s=58, color=INK_2, edgecolor="white", label="Comments naming him in full or by\n"
               "nickname, + YouTube titles (95% interval)")
    ax.scatter([], [], s=34, facecolor="white", edgecolor=INK_2, lw=1.1, label="Any mention, incl. last name alone")
    ax.legend(loc="upper right", fontsize=8.5, borderaxespad=0.2)
    fig.suptitle("Who is judged harsher for the same game?", x=0.02, ha="left",
                 fontweight="semibold", fontsize=12)
    fig.text(0.02, -0.1, "Holding fixed: fantasy surprise, efficiency impact, pre-game expected points, result, "
             "prime time, home,\nhis usual Wikipedia views, position, season. Weeks without news. What the game doesn't "
             "explain is\naveraged per player and shrunk toward 0 for small samples. "
             f"{int(s_main['ranked'])} players with 10+ games of 3+ toned items.\nPlayers differ beyond chance "
             f"(F-test p < 0.001), and the same players come out harsh or kind in their odd\nand even games "
             f"(r = {s_main['split_half_r']:.2f}). A last name alone can mean someone else (in r/bengals \"Brown\" is "
             "often\nthe owner), so the main dots count only full names and nicknames.",
             fontsize=8, color=INK_2)
    fig.tight_layout()
    finish(fig, "fig14_judged_harsher_players")

    # Figure 15: team fan bases (own subreddit) and r/nfl, teams sorted by their own fans
    auds = [("own fans (team subreddit)", "Own fans (team subreddit)", SERIES[0]), ("r/nfl", "r/nfl", SERIES[1])]
    t = harsh_t.set_index(["audience", "team"])
    order = t.loc[auds[0][0]].sort_values("effect").index.tolist()
    fig, axes = plt.subplots(1, 2, figsize=(9, 8.2), sharey=True, sharex=True)
    span = t[["ci_low", "ci_high"]].to_numpy()
    pad = 0.02 * (span.max() - span.min())
    for ax, (aud, title, color) in zip(axes, auds):
        for i, team in enumerate(order):
            y = len(order) - 1 - i                           # harshest own fans on top
            if (aud, team) not in t.index:
                continue
            r = t.loc[(aud, team)]
            ax.plot([r["ci_low"], r["ci_high"]], [y, y], color=INK, lw=1.0, solid_capstyle="round", zorder=2)
            ax.scatter(r["effect"], y, s=40, color=color, edgecolor="white", lw=1.2, zorder=3)
        ax.axvline(0, color=AXIS, lw=1)
        ax.set_yticks(range(len(order)), order[::-1])
        ax.set_ylim(-0.8, len(order) - 0.2)
        ax.grid(axis="y", visible=False)
        ax.set_xlabel("Net tone vs. games like his")
        n_games = t.loc[aud, "games"]
        ax.set_title(f"{title}\n{int(n_games.min())}-{int(n_games.max())} games per team", fontsize=10.5)
    ax.set_xlim(span.min() - 0.05 * (span.max() - span.min()), span.max() + 0.05 * (span.max() - span.min()))
    fig.suptitle("How harsh is each fan base on its players, for the same game?", x=0.02, ha="left",
                 fontweight="semibold", fontsize=12)
    s_own = harsh_s[(harsh_s["audience"] == auds[0][0]) & (harsh_s["matching"] == "full name or nickname")].iloc[0]
    s_nfl = harsh_s[(harsh_s["audience"] == auds[1][0]) & (harsh_s["matching"] == "full name or nickname")].iloc[0]
    fig.text(0.02, -0.06, f"Left: comments about a team's players in its own subreddit. Right: comments about that "
             "team's players in r/nfl. Teams sorted by the left panel; below 0 = harsher.\n"
             f"{HOLD} Only comments naming the player in full or by nickname.\nShrunk toward 0 for small samples; "
             f"lines: 95% intervals. Odd/even-games agreement: own fans r = {s_own['split_half_r']:.2f}, "
             f"r/nfl r = {s_nfl['split_half_r']:.2f}.", fontsize=8, color=INK_2)
    fig.tight_layout()
    finish(fig, "fig15_judged_harsher_teams")
