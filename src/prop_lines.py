"""Player prop lines and over/under results for every player-game, plus the game's spread/total.

Free historical sportsbook prop lines don't exist for 2021-2026 (the APIs that have them charge
for history), so by default each line is a PRE-GAME ESTIMATE built the way a book starts:
  expected = the player's average over his previous 6 games (any season, at least 3 games),
             shifted by one fixed amount per position and stat so that lines went over about
             half the time in 2021-23 (books aim for 50/50; a raw average sits too high because
             yardage is skewed and hot streaks cool off)
  line     = expected rounded to the nearest half point (x.5), so there are no pushes
Only stats a book would actually post are offered (e.g. no receiving line for a QB, no passing
line for a backup with almost no attempts).

Real lines: if you get sportsbook lines (The Odds API's historical endpoint has NFL props from
May 2023 on its paid plans; other vendors sell older seasons), save them as
data/perception/prop_lines.csv with columns
    season, week, player_id, market, line
(market = a key of MARKETS below, player_id = nflverse gsis id). Those rows replace the estimate
and are marked line_source = "sportsbook". Whole-number lines can push.

Game lines (spread and total) are real closing lines from nflverse schedules.

Outputs
  data/processed/prop_lines.parquet   one row per player-game-market:
      player_id, season, week, game_id, market, label, line, actual, expected, result,
      beat (+1 good for the player, -1 bad; turnovers count the other way), gap_z,
      biggest (largest |gap_z| that game, yes/no TD market excluded), line_source
  add_prop_summary(pg) adds per-game columns: props_over, props_under, props_beat,
      props_missed, net_beat,
      biggest_market, biggest_result, spread_result, total_line, total_points, total_result
"""
import numpy as np
import pandas as pd

import config
from src import nflverse_data as nd

PRIOR_GAMES, MIN_PRIOR = 6, 3

# key: (display name, stat column, positions, volume column, minimum expected volume)
MARKETS = {
    "pass_yds": ("Passing yards", "passing_yards", {"QB"}, "attempts", 15),
    "pass_tds": ("Passing TDs", "passing_tds", {"QB"}, "attempts", 15),
    # QB: a normal line. RB/WR/TE: shown only when they had one (see ONE_SIDED below)
    "turnovers": ("Turnovers", "turnovers", {"QB", "RB", "WR", "TE"}, "attempts", 15),
    "completions": ("Completions", "completions", {"QB"}, "attempts", 15),
    "pass_att": ("Pass attempts", "attempts", {"QB"}, "attempts", 15),
    "rush_yds": ("Rushing yards", "rushing_yards", {"QB", "RB", "WR"}, "rushing_yards", 12),
    "carries": ("Carries", "carries", {"RB"}, "carries", 5),
    "receptions": ("Receptions", "receptions", {"RB", "WR", "TE"}, "receptions", 1.5),
    "rec_yds": ("Receiving yards", "receiving_yards", {"RB", "WR", "TE"}, "receiving_yards", 12),
    "anytime_td": ("Anytime TD", "any_td", {"RB", "WR", "TE"}, "touches", 3),
}
LOWER_IS_BETTER = {"turnovers"}      # going over a turnover line is bad for the player
# Skill players turn it over so rarely that a two-sided line would almost always go under and
# pad their "lines beaten". So for them a turnover only counts against them: a 0.5 line that
# appears in games where they had one (a fumble lost or an interception off their hands).
ONE_SIDED = {("turnovers", "RB"), ("turnovers", "WR"), ("turnovers", "TE")}
SPORTSBOOK_CSV = config.PERCEPTION_DIR / "prop_lines.csv"


def _prior_mean(df, col):
    return df.groupby("player_id")[col].transform(
        lambda s: s.shift(1).rolling(PRIOR_GAMES, min_periods=MIN_PRIOR).mean())


def build(pg, save=True):
    """Long table of lines and results. pg: the player-game table (needs the stat columns)."""
    keys = ["player_id", "season", "week", "game_id", "position"]
    if "turnovers" not in pg:             # labeled files from before turnovers were added
        pg = pg.assign(turnovers=pg["passing_interceptions"].fillna(0) + pg["fumbles_lost"].fillna(0))
    one_sided = pg["position"].isin({pos for _, pos in ONE_SIDED})
    stats = sorted(({m[1] for m in MARKETS.values()} | {m[3] for m in MARKETS.values()})
                   - {"any_td", "touches"})
    d = pg[keys + stats + ["rushing_tds", "receiving_tds", "targets"]].copy()
    d = d.sort_values(["player_id", "season", "week"])
    num = stats + ["rushing_tds", "receiving_tds", "targets"]
    d[num] = d[num].fillna(0)
    d["any_td"] = ((d["rushing_tds"] + d["receiving_tds"]) > 0).astype(float)
    d["touches"] = d["carries"] + d["targets"]
    prior = {c: _prior_mean(d, c) for c in set(stats) | {"any_td", "touches"}}

    parts = []
    for key, (label, stat, positions, vol, min_vol) in MARKETS.items():
        m = d["position"].isin(positions)
        part = d.loc[m, keys].copy()
        part["market"], part["label"] = key, label
        part["actual"] = d.loc[m, stat]
        part["expected"] = prior[stat][m]
        part["offered"] = (prior[vol][m] >= min_vol) & part["expected"].notna()
        skill = one_sided[m] if key == "turnovers" else pd.Series(False, index=part.index)
        part.loc[skill, "offered"] = part.loc[skill, "actual"] >= 1    # skill turnovers: only when it happened
        if key != "anytime_td":   # per-position shift, fit on training seasons only
            fit = part["offered"] & part["season"].isin(config.TRAIN_SEASONS) & ~skill
            shift = (part["actual"] - part["expected"])[fit].groupby(part["position"][fit]).median()
            part["expected"] = (part["expected"] + part["position"].map(shift).fillna(0)).clip(lower=0)
        part["line"] = 0.5 if key == "anytime_td" else np.floor(part["expected"]) + 0.5
        if key == "turnovers":
            part.loc[one_sided[m], "line"] = 0.5
        parts.append(part)
    long = pd.concat(parts, ignore_index=True)
    long["line_source"] = "estimate"

    if SPORTSBOOK_CSV.exists():           # real lines replace the estimate where they exist
        book = pd.read_csv(SPORTSBOOK_CSV)[["season", "week", "player_id", "market", "line"]]
        long = long.merge(book.rename(columns={"line": "book_line"}),
                          on=["season", "week", "player_id", "market"], how="left")
        has = long["book_line"].notna()
        long.loc[has, "line"] = long.loc[has, "book_line"]
        long.loc[has, "line_source"] = "sportsbook"
        long.loc[has, "offered"] = True
        long = long.drop(columns="book_line")
        print(f"    prop lines: {has.sum()} sportsbook lines loaded from {SPORTSBOOK_CSV.name}")
    # spread used for "biggest swing": skill-player turnovers measured against all their games
    pool = long[long["offered"] | (long["market"] == "turnovers")]
    long = long[long["offered"]].drop(columns="offered")

    long["result"] = np.select([long["actual"] > long["line"], long["actual"] < long["line"]],
                               ["over", "under"], "push")
    sign = np.where(long["market"].isin(LOWER_IS_BETTER), -1, 1)
    long["beat"] = np.select([long["result"] == "push"], [0],
                             np.where(long["result"] == "over", 1, -1) * sign)   # +1 good for him
    # How big the miss or beat was, in units of that stat's usual spread for the position,
    # measured on the training seasons so later seasons don't set their own scale.
    train = pool[pool["season"].isin(config.TRAIN_SEASONS)]
    sd = (train["actual"] - train["expected"]).groupby([train["position"], train["market"]]).std()
    scale = long.set_index(["position", "market"]).index.map(sd).to_numpy(dtype=float)
    long["gap_z"] = (long["actual"] - long["line"]) / np.where(scale > 0, scale, np.nan)
    size = long["gap_z"].abs().where(long["market"] != "anytime_td")   # yes/no: not comparable
    top = size.dropna().groupby([long["player_id"], long["game_id"]]).idxmax()
    long["biggest"] = long.index.isin(top.to_numpy())      # one "biggest swing" per game
    long = long.drop(columns="position").reset_index(drop=True)
    if save:
        long.to_parquet(config.PROCESSED_DIR / "prop_lines.parquet", index=False)
    return long


def _game_lines(pg):
    s = nd.load_schedules(sorted(int(x) for x in pg["season"].unique()))
    s = s[["game_id", "total_line", "home_score", "away_score"]].copy()
    s["total_points"] = s["home_score"] + s["away_score"]
    return s[["game_id", "total_line", "total_points"]].drop_duplicates("game_id")


def _three_way(diff, above, below):
    out = pd.Series(None, index=diff.index, dtype=object)
    out[diff > 0], out[diff < 0], out[diff == 0] = above, below, "push"
    return out


def add_prop_summary(pg, long=None):
    """Per player-game over/under counts, the biggest swing, and spread/total results."""
    long = build(pg) if long is None else long
    pg = pg.drop(columns=[c for c in ("props_over", "props_under", "props_beat", "props_missed",
                                      "net_beat", "biggest_market",
                                      "biggest_result", "spread_result", "total_line",
                                      "total_points", "total_result") if c in pg], errors="ignore")
    counts = (long.pivot_table(index=["player_id", "game_id"], columns="result", values="line",
                               aggfunc="size", fill_value=0)
              .reindex(columns=["over", "under"], fill_value=0)
              .rename(columns={"over": "props_over", "under": "props_under"}).reset_index())
    good = (long.assign(b=long["beat"] > 0, m=long["beat"] < 0)
            .groupby(["player_id", "game_id"])[["b", "m"]].sum()
            .rename(columns={"b": "props_beat", "m": "props_missed"}).reset_index())
    big = (long[long["biggest"]][["player_id", "game_id", "market", "result"]]
           .rename(columns={"market": "biggest_market", "result": "biggest_result"}))
    out = (pg.merge(counts, on=["player_id", "game_id"], how="left")
             .merge(good, on=["player_id", "game_id"], how="left")
             .merge(big, on=["player_id", "game_id"], how="left")
             .merge(_game_lines(pg), on="game_id", how="left"))
    out.index = pg.index
    out["net_beat"] = out["props_beat"] - out["props_missed"]
    ats = out["team_margin"] - out["team_spread"]           # team_spread > 0 = team favored
    out["spread_result"] = _three_way(ats, "covered", "missed")
    out["total_result"] = _three_way(out["total_points"] - out["total_line"], "over", "under")
    return out
