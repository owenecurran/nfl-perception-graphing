"""Build the player-game table: one row per player per regular-season game.

Columns fall into the feature groups used throughout the project:
  FANTASY      fantasy points and the "bettable" box-score stats behind them
  TRADITIONAL  classic rate stats (passer rating, yards per attempt, ...)
  EFFICIENCY   low-attention stats (CPOE, catchable balls, YAC over expected, first downs,
               blocking context, success rate, EPA per play) and clutch moments
               (game-winning TD, game-winning drive, drops in the last 5 minutes of a close game)
  CONTEXT      game situation (home, prime time, Vegas implied points, result)
plus ids, dates, snap counts and win probability added (the Q6 target).
"""
import numpy as np
import pandas as pd

import config
from src import nflverse_data as nd

FANTASY = [
    "fantasy_points_ppr", "passing_yards", "passing_tds", "completions",
    "attempts", "carries", "rushing_yards", "rushing_tds", "receptions", "targets",
    "receiving_yards", "receiving_tds",
    "turnovers",          # turnovers he was responsible for (see _turnovers)
]
TRADITIONAL = ["passer_rating", "yards_per_attempt", "yards_per_carry", "yards_per_reception",
               "catch_rate"]
# Low-attention stats that are NOT built from EPA/WPA (safe inputs for the impact model and Q6)
EFFICIENCY_CORE = [
    "cpoe", "catchable_rate", "bad_throw_pct", "pressure_pct", "sack_rate",     # QB
    "yacoe_per_rec", "catch_rate_catchable", "drop_rate",                       # pass catchers
    "ybc_per_carry", "yac_contact_per_carry",                                   # rushers
    "first_downs", "first_down_rate",                                           # everyone
    # clutch moments, defined from the clock and score (not from WPA), so the models can learn
    # how much more a game-winner or a late drop matters than an ordinary play
    "gw_td", "gw_drive", "clutch_drops",
    # interceptions that bounced off his hands (FTN drop on the target; 2022+): a hidden cost
    "drop_ints",
]
EFFICIENCY = EFFICIENCY_CORE + ["epa_per_play", "success_rate", "clutch_epa"]
CONTEXT = ["is_home", "prime_time", "team_implied", "team_spread", "team_win", "team_margin"]


def _passer_rating(cmp, att, yds, td, ints):
    att = att.replace(0, np.nan)
    parts = [((cmp / att) - 0.3) * 5, ((yds / att) - 3) * 0.25, (td / att) * 20,
             2.375 - (ints / att) * 25]
    parts = [p.clip(0, 2.375) for p in parts]
    return (sum(parts) / 6) * 100


def _game_context(schedules):
    """One row per (game_id, team) with home/away, Vegas implied points and the result."""
    s = schedules[["game_id", "gameday", "gametime", "home_team", "away_team", "home_score",
                   "away_score", "spread_line", "total_line"]].copy()
    rows = []
    for side, other in (("home", "away"), ("away", "home")):
        sign = 1 if side == "home" else -1
        part = pd.DataFrame({
            "game_id": s["game_id"], "team": s[f"{side}_team"],
            "game_date": pd.to_datetime(s["gameday"]),
            "is_home": int(side == "home"),
            # nflverse spread_line is from the home team's view (positive = home favored)
            "team_spread": sign * s["spread_line"],
            "team_implied": (s["total_line"] + sign * s["spread_line"]) / 2,
            "team_margin": s[f"{side}_score"] - s[f"{other}_score"],
            "prime_time": (s["gametime"].fillna("13:00") >= "19:00").astype(int),
        })
        rows.append(part)
    ctx = pd.concat(rows, ignore_index=True)
    ctx["team_win"] = (ctx["team_margin"] > 0).astype(float).where(ctx["team_margin"].notna())
    return ctx


def _pbp_aggregates(pbp, ftn):
    """Per-player, per-game efficiency stats and win probability added from play-by-play."""
    pbp = pbp.copy()
    if len(ftn):
        f = ftn[["nflverse_game_id", "nflverse_play_id", "is_catchable_ball", "is_drop"]].rename(
            columns={"nflverse_game_id": "game_id", "nflverse_play_id": "play_id"})
        pbp = pbp.merge(f, on=["game_id", "play_id"], how="left")
    else:
        pbp["is_catchable_ball"] = np.nan
        pbp["is_drop"] = np.nan
    for col in ("is_catchable_ball", "is_drop"):
        pbp[col] = pbp[col].astype("float")

    # Every play a player touched (as passer, rusher or receiver), counted once
    roles = []
    for col in ("passer_player_id", "rusher_player_id", "receiver_player_id"):
        r = pbp.loc[pbp[col].notna(), ["game_id", "play_id", col, "epa", "wpa", "success",
                                        "first_down"]].rename(columns={col: "player_id"})
        roles.append(r)
    touched = pd.concat(roles).drop_duplicates(["game_id", "play_id", "player_id"])
    involved = touched.groupby(["game_id", "player_id"]).agg(
        plays=("play_id", "size"), total_epa=("epa", "sum"), total_wpa=("wpa", "sum"),
        success_rate=("success", "mean"), first_down_rate=("first_down", "mean")).reset_index()
    involved["epa_per_play"] = involved["total_epa"] / involved["plays"]

    # Passer stats on dropbacks
    db = pbp[(pbp["qb_dropback"] == 1) & pbp["passer_player_id"].notna()]
    att = db[db["pass_attempt"] == 1]
    qb = db.groupby(["game_id", "passer_player_id"]).agg(
        dropbacks=("play_id", "size"), sacks=("sack", "sum")).reset_index()
    qb = qb.merge(att.groupby(["game_id", "passer_player_id"]).agg(
        cpoe=("cpoe", "mean"), catchable_rate=("is_catchable_ball", "mean")).reset_index(),
        on=["game_id", "passer_player_id"], how="left")
    qb["sack_rate"] = qb["sacks"] / qb["dropbacks"]
    qb = qb.rename(columns={"passer_player_id": "player_id"})

    # Receiver stats on targets
    tg = pbp[(pbp["pass_attempt"] == 1) & (pbp["sack"] == 0) & pbp["receiver_player_id"].notna()].copy()
    tg["yacoe"] = np.where(tg["complete_pass"] == 1,
                           tg["yards_after_catch"] - tg["xyac_mean_yardage"], np.nan)
    rec = tg.groupby(["game_id", "receiver_player_id"]).agg(
        pbp_targets=("play_id", "size"), yacoe_per_rec=("yacoe", "mean"),
        catchable_targets=("is_catchable_ball", "sum"), drops=("is_drop", "sum"),
        ftn_charted=("is_catchable_ball", "count")).reset_index()
    caught_catchable = tg[tg["is_catchable_ball"] == 1].groupby(
        ["game_id", "receiver_player_id"])["complete_pass"].sum().rename("caught_catchable")
    rec = rec.merge(caught_catchable.reset_index(), on=["game_id", "receiver_player_id"], how="left")
    charted = rec["ftn_charted"] > 0
    rec["catch_rate_catchable"] = np.where(
        charted & (rec["catchable_targets"] > 0),
        rec["caught_catchable"] / rec["catchable_targets"].replace(0, np.nan), np.nan)
    rec["drop_rate"] = np.where(charted, rec["drops"] / rec["pbp_targets"], np.nan)
    rec = rec.rename(columns={"receiver_player_id": "player_id"})[
        ["game_id", "player_id", "yacoe_per_rec", "catch_rate_catchable", "drop_rate"]]

    out = involved.merge(qb[["game_id", "player_id", "cpoe", "catchable_rate", "sack_rate"]],
                         on=["game_id", "player_id"], how="left")
    return out.merge(rec, on=["game_id", "player_id"], how="left")


def _clutch(pbp, ftn):
    """Clutch moments per player-game, plus a table of key plays (with play descriptions).

    clutch play      4th quarter with <= CLUTCH_SECONDS left, or overtime, score within CLUTCH_MARGIN
    game-winning score  the last time the eventual winner took the lead, if it happened in that
                     late window. Its drive is the game-winning drive (a TD or a field goal).
    gw_td            scored or threw the game-winning touchdown
    gw_drive         touched the ball (pass, run or target) on the game-winning drive, so the QB and
                     skill players get credit for a game-winning field-goal drive too
    clutch_drops     dropped passes on clutch plays (FTN charting, 2022+; missing for 2021)
    clutch_plays, clutch_epa   his touches and total EPA on clutch plays
    """
    p = pbp[pbp["posteam"].notna()].sort_values(["game_id", "play_id"]).copy()
    if len(ftn):
        f = ftn[["nflverse_game_id", "nflverse_play_id", "is_drop"]].rename(
            columns={"nflverse_game_id": "game_id", "nflverse_play_id": "play_id"})
        p = p.merge(f, on=["game_id", "play_id"], how="left")
    else:
        p["is_drop"] = np.nan
    p["is_drop"] = p["is_drop"].astype(float)
    late = ((p["qtr"] == 4) & (p["quarter_seconds_remaining"] <= config.CLUTCH_SECONDS)) | (p["qtr"] >= 5)
    p["clutch"] = late & (p["score_differential"].abs() <= config.CLUTCH_MARGIN)
    p["late"] = late

    # Game-winning score: last play where the eventual winner went from not-leading to leading
    side = np.where(p["posteam"] == p["home_team"], 1, -1)
    p["lead_pre"] = p["score_differential"] * side           # home team's lead
    p["lead_post"] = p["score_differential_post"] * side
    final = p.groupby("game_id")["lead_post"].transform(lambda s: s.ffill().iloc[-1] if s.notna().any() else np.nan)
    winner = np.sign(final)
    go_ahead = (winner != 0) & (np.sign(p["lead_post"]) == winner) & (np.sign(p["lead_pre"]) != winner)
    gw = p[go_ahead].groupby("game_id").tail(1)
    gw = gw[gw["late"]]
    winner_team = np.where(np.sign(final.loc[gw.index]) > 0, gw["home_team"], gw["away_team"])
    gw = gw.assign(win_team=winner_team)[["game_id", "fixed_drive", "win_team", "play_id"]]
    # the scoring drive belongs to the winner's offense (skip defensive/return scores)
    drive = p.merge(gw[["game_id", "fixed_drive", "win_team"]], on=["game_id", "fixed_drive"])
    drive = drive[drive["posteam"] == drive["win_team"]]
    td_play = drive[(drive["touchdown"] == 1) & (drive["td_team"] == drive["posteam"])]
    fg_play = drive[drive["field_goal_result"] == "made"]
    drive_kind = {g: "TD" for g in td_play["game_id"]}
    drive_kind.update({g: "FG" for g in fg_play["game_id"] if g not in drive_kind})

    def touches(df):
        parts = [df[["game_id", "play_id", c]].rename(columns={c: "player_id"})
                 for c in ("passer_player_id", "rusher_player_id", "receiver_player_id")]
        return pd.concat(parts).dropna().drop_duplicates()

    on_drive = touches(drive).groupby(["game_id", "player_id"]).size().rename("gw_drive_plays").reset_index()
    scorers = pd.concat([td_play[["game_id", "play_id", "td_player_id"]].rename(columns={"td_player_id": "player_id"}),
                         td_play[["game_id", "play_id", "passer_player_id"]].rename(columns={"passer_player_id": "player_id"})]
                        ).dropna().drop_duplicates(["game_id", "player_id"])
    cl = p[p["clutch"]]
    clutch_touch = touches(cl).merge(cl[["game_id", "play_id", "epa"]], on=["game_id", "play_id"])
    out = clutch_touch.groupby(["game_id", "player_id"]).agg(
        clutch_plays=("play_id", "size"), clutch_epa=("epa", "sum")).reset_index()
    drops = cl[cl["is_drop"] == 1].groupby(["game_id", "receiver_player_id"]).size()
    drops = drops.rename("clutch_drops").rename_axis(["game_id", "player_id"]).reset_index()
    out = (out.merge(on_drive, on=["game_id", "player_id"], how="outer")
              .merge(scorers.assign(gw_td=1)[["game_id", "player_id", "gw_td"]], on=["game_id", "player_id"], how="outer")
              .merge(drops, on=["game_id", "player_id"], how="outer"))
    out["gw_drive"] = out["gw_drive_plays"].notna().astype(int)
    out["gw_td"] = out["gw_td"].fillna(0).astype(int)
    out["gw_score_type"] = np.where(out["gw_drive"] == 1, out["game_id"].map(drive_kind), None)

    # Key plays to show in the explorer
    def rows(df, kind, who="player_id"):
        return df.assign(kind=kind)[["game_id", "play_id", who, "kind", "qtr", "time", "desc", "wpa"]] \
                 .rename(columns={who: "player_id"})
    keys = [rows(td_play.merge(scorers[["game_id", "play_id", "player_id"]], on=["game_id", "play_id"]),
                 "Game-winning TD")]
    fg_players = touches(drive[drive["game_id"].isin([g for g, k in drive_kind.items() if k == "FG"])])
    keys.append(rows(fg_play.merge(fg_players[["game_id", "player_id"]].drop_duplicates(), on="game_id"),
                     "On the game-winning field-goal drive"))
    keys.append(rows(cl[cl["is_drop"] == 1], "Dropped pass in a clutch moment", who="receiver_player_id"))
    allt = touches(p).merge(p[["game_id", "play_id", "qtr", "time", "desc", "wpa"]], on=["game_id", "play_id"])
    allt = allt.dropna(subset=["wpa"]).sort_values("wpa")
    best = allt.groupby(["game_id", "player_id"]).tail(1)
    worst = allt.groupby(["game_id", "player_id"]).head(1)
    keys.append(best[best["wpa"] >= config.KEY_PLAY_WPA].assign(kind="Biggest play")[
        ["game_id", "play_id", "player_id", "kind", "qtr", "time", "desc", "wpa"]])
    keys.append(worst[worst["wpa"] <= -config.KEY_PLAY_WPA].assign(kind="Costliest play")[
        ["game_id", "play_id", "player_id", "kind", "qtr", "time", "desc", "wpa"]])
    key_plays = pd.concat(keys, ignore_index=True).drop_duplicates(["game_id", "player_id", "play_id"])
    return out.drop(columns=["gw_drive_plays"]), key_plays


def _turnovers(pbp, ftn):
    """Who was responsible for each turnover, per player-game, plus key plays.

    Interception off a receiver's hands = FTN charted the target as a drop. That one goes on the
    receiver (drop_ints), not the QB (ints_off_hands is subtracted from his interceptions).
    Lost fumbles go to the player who fumbled. FTN starts in 2022, so for 2021 every interception
    stays on the QB and drop_ints is missing.
    """
    p = pbp.copy()
    if len(ftn):
        f = ftn[["nflverse_game_id", "nflverse_play_id", "is_drop"]].rename(
            columns={"nflverse_game_id": "game_id", "nflverse_play_id": "play_id"})
        p = p.merge(f, on=["game_id", "play_id"], how="left")
    else:
        p["is_drop"] = np.nan
    ints = p[p["interception"] == 1]
    off_hands = ints[ints["is_drop"] == 1]
    rec = off_hands.groupby(["game_id", "receiver_player_id"]).size().rename("drop_ints")
    rec = rec.rename_axis(["game_id", "player_id"]).reset_index()
    qb = off_hands.groupby(["game_id", "passer_player_id"]).size().rename("ints_off_hands")
    qb = qb.rename_axis(["game_id", "player_id"]).reset_index()
    out = rec.merge(qb, on=["game_id", "player_id"], how="outer")

    def rows(df, kind, who):
        return df.assign(kind=kind)[["game_id", "play_id", who, "kind", "qtr", "time", "desc", "wpa"]] \
                 .rename(columns={who: "player_id"})
    fum = p[(p["fumble_lost"] == 1) & p["fumbled_1_player_id"].notna()]
    keys = pd.concat([
        rows(fum, "Lost fumble", "fumbled_1_player_id"),
        rows(ints[ints["is_drop"] != 1], "Interception thrown", "passer_player_id"),
        rows(off_hands, "Interception off his hands", "receiver_player_id"),
        rows(off_hands, "Interception off his receiver's hands (not charged to him)", "passer_player_id"),
    ], ignore_index=True)
    return out, keys


def build_player_games(seasons=config.SEASONS):
    ps = nd.load_player_stats(seasons)
    keep = ["player_id", "player_display_name", "position", "team", "opponent_team", "season",
            "week", "game_id"] + [c for c in FANTASY if c in ps.columns] + ["passing_interceptions",
            "passing_first_downs", "rushing_first_downs", "receiving_first_downs",
            "sack_fumbles_lost", "rushing_fumbles_lost", "receiving_fumbles_lost"]
    pg = ps[[c for c in keep if c in ps.columns]].copy()
    pg["fumbles_lost"] = pg[["sack_fumbles_lost", "rushing_fumbles_lost",
                             "receiving_fumbles_lost"]].fillna(0).sum(axis=1)
    pg["first_downs"] = pg[["passing_first_downs", "rushing_first_downs",
                            "receiving_first_downs"]].fillna(0).sum(axis=1)

    # Traditional rate stats
    pg["passer_rating"] = _passer_rating(pg["completions"], pg["attempts"], pg["passing_yards"],
                                         pg["passing_tds"], pg["passing_interceptions"])
    pg["yards_per_attempt"] = pg["passing_yards"] / pg["attempts"].replace(0, np.nan)
    pg["yards_per_carry"] = pg["rushing_yards"] / pg["carries"].replace(0, np.nan)
    pg["yards_per_reception"] = pg["receiving_yards"] / pg["receptions"].replace(0, np.nan)
    pg["catch_rate"] = pg["receptions"] / pg["targets"].replace(0, np.nan)

    # Game context
    pg = pg.merge(_game_context(nd.load_schedules(seasons)), on=["game_id", "team"], how="left")

    # Play-by-play efficiency + WPA
    pbp, ftn = nd.load_pbp(seasons), nd.load_ftn(seasons)
    pg = pg.merge(_pbp_aggregates(pbp, ftn), on=["game_id", "player_id"], how="left")

    # Clutch moments (and key plays with their descriptions, for the explorer)
    clutch, key_plays = _clutch(pbp, ftn)
    pg = pg.merge(clutch, on=["game_id", "player_id"], how="left")
    for c in ("gw_td", "gw_drive", "clutch_plays"):
        pg[c] = pg[c].fillna(0).astype(int)
    pg["clutch_epa"] = pg["clutch_epa"].fillna(0.0)
    charted = pg["season"] >= 2022                     # FTN drop charting starts in 2022
    pg["clutch_drops"] = pg["clutch_drops"].fillna(0).where(charted)

    # Turnovers he was responsible for: interceptions thrown, minus ones that bounced off a
    # receiver's hands, plus those that bounced off his own hands, plus fumbles he lost
    tov, tov_keys = _turnovers(pbp, ftn)
    pg = pg.merge(tov, on=["game_id", "player_id"], how="left")
    pg["ints_off_hands"] = pg["ints_off_hands"].fillna(0)
    pg["drop_ints"] = pg["drop_ints"].fillna(0).where(charted)
    pg["turnovers"] = (pg["passing_interceptions"].fillna(0) - pg["ints_off_hands"]
                       + pg["drop_ints"].fillna(0) + pg["fumbles_lost"])
    key_plays = pd.concat([key_plays, tov_keys], ignore_index=True).drop_duplicates(
        ["game_id", "player_id", "play_id", "kind"])
    key_plays.to_parquet(config.PROCESSED_DIR / "key_plays.parquet", index=False)

    # Pro Football Reference advanced stats (blocking context, bad throws)
    pfr_map = nd.pfr_to_gsis(seasons)
    rush = nd.load_pfr("rush", seasons)
    rush = rush.assign(player_id=rush["pfr_player_id"].map(pfr_map))[
        ["season", "week", "player_id", "rushing_yards_before_contact_avg",
         "rushing_yards_after_contact_avg"]].rename(columns={
            "rushing_yards_before_contact_avg": "ybc_per_carry",
            "rushing_yards_after_contact_avg": "yac_contact_per_carry"})
    pas = nd.load_pfr("pass", seasons)
    pas = pas.assign(player_id=pas["pfr_player_id"].map(pfr_map))[
        ["season", "week", "player_id", "passing_bad_throw_pct", "times_pressured_pct"]].rename(
        columns={"passing_bad_throw_pct": "bad_throw_pct", "times_pressured_pct": "pressure_pct"})
    for extra in (rush, pas):
        extra = extra.dropna(subset=["player_id"]).drop_duplicates(["season", "week", "player_id"])
        pg = pg.merge(extra, on=["season", "week", "player_id"], how="left")

    # Snap counts
    snaps = nd.load_snap_counts(seasons)
    snaps = snaps.assign(player_id=snaps["pfr_player_id"].map(pfr_map))[
        ["season", "week", "player_id", "offense_snaps", "offense_pct"]].dropna(subset=["player_id"])
    pg = pg.merge(snaps.drop_duplicates(["season", "week", "player_id"]),
                  on=["season", "week", "player_id"], how="left")
    pg["ppr_per_snap"] = pg["fantasy_points_ppr"] / pg["offense_snaps"].replace(0, np.nan)

    pg = pg.sort_values(["player_id", "season", "week"]).reset_index(drop=True)
    pg.to_parquet(config.PROCESSED_DIR / "player_games.parquet", index=False)
    return pg


def add_pay_and_draft(pg):
    """Pay and draft pedigree, for analysis.pay_and_pedigree and (since Dec 12) the models'
    shared context (models.PAY_DRAFT):
      cap_pct      his contract's average per year as a share of the salary cap, for the
                   contract in force that season (the latest one signed by then)
      pay_z        cap_pct standardized within his position (a QB's 10% is ordinary, a RB's isn't)
      draft_pick   overall pick (contracts, else rosters; the two agree on 99.8% of players);
                   missing = undrafted or unknown
      first_round  1 if picked in the top 32"""
    c = nd.load_contracts().dropna(subset=["gsis_id", "year_signed", "years"])
    c = c[c["years"] > 0]
    active = pd.concat([
        c[(c["year_signed"] <= s) & (c["year_signed"] + c["years"] - 1 >= s)]
        .sort_values("year_signed").drop_duplicates("gsis_id", keep="last")
        .assign(season=s)[["gsis_id", "season", "apy_cap_pct"]]
        for s in sorted(pg["season"].unique())]).rename(columns={"gsis_id": "player_id",
                                                                "apy_cap_pct": "cap_pct"})
    pg = pg.drop(columns=["cap_pct", "pay_z", "draft_pick", "first_round"], errors="ignore")
    pg = pg.merge(active, on=["player_id", "season"], how="left")
    pg["pay_z"] = pg.groupby("position")["cap_pct"].transform(lambda s: (s - s.mean()) / s.std())
    rw = nd.load_rosters_weekly(sorted(pg["season"].unique()))
    pick = (c.dropna(subset=["draft_overall"]).drop_duplicates("gsis_id")
            .set_index("gsis_id")["draft_overall"])
    pick = pick.combine_first(rw.dropna(subset=["gsis_id", "draft_number"])
                              .drop_duplicates("gsis_id").set_index("gsis_id")["draft_number"])
    pg["draft_pick"] = pg["player_id"].map(pick)
    pg["first_round"] = (pg["draft_pick"] <= 32).astype(int)
    return pg
