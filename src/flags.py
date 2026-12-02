"""News flags (weeks where something besides his play could explain a reaction)
and planned snap-count limits (Q5).

Flags added here (from nflverse); off-field flags are added in labels.py because they
need the perception data:
  injury_pre       listed Questionable/Doubtful, or limited / no practice that week
                   (rest days marked "Not injury related" don't count)
  injured_in_game  named in a play described as "... was injured during the play"
  trade_window     traded within TRADE_WINDOW_DAYS of the game
  team_changed     playing for a different team than in his previous game
  returning        missed at least one of his team's previous 2 games
  snap_limited     planned limit: snap share < 60% of his normal, returning or on the
                   injury report, and not injured during the game
Detail columns (text, for the explorer): injury_note (status, injury, practice), injury_play (the
play he was hurt on), trade_note (teams and date), prev_team, missed_weeks.
"""
import re

import numpy as np
import pandas as pd

import config
from src import nflverse_data as nd

INJURY_RE = re.compile(r"\b([A-Z]{2,3})-(\d{1,2})-[A-Za-z.'\- ]{1,30}? was injured")


def _injured_in_game(pbp, rosters):
    """{(game_id, gsis_id): description of the play he was hurt on}"""
    hits = []
    cols = ["game_id", "season", "week", "desc", "qtr", "time"]
    cols = [c for c in cols if c in pbp.columns]
    for row in pbp.loc[pbp["desc"].str.contains("was injured", na=False), cols].itertuples(index=False):
        for team, jersey in INJURY_RE.findall(row.desc):
            when = f"Q{int(row.qtr)} " if getattr(row, "qtr", None) == getattr(row, "qtr", None) else ""
            hits.append((row.game_id, row.season, row.week, team, int(jersey), when + row.desc))
    hits = pd.DataFrame(hits, columns=["game_id", "season", "week", "team", "jersey_number", "desc"])
    ros = rosters[["season", "week", "team", "jersey_number", "gsis_id"]].dropna().copy()
    ros["jersey_number"] = ros["jersey_number"].astype(int)
    hits = hits.merge(ros, on=["season", "week", "team", "jersey_number"], how="inner")
    return dict(zip(zip(hits["game_id"], hits["gsis_id"]), hits["desc"]))


def add_flags(pg, seasons=config.SEASONS):
    pg = pg.sort_values(["player_id", "season", "week"]).copy()

    # Injury report
    inj = nd.load_injuries(seasons)
    rest_day = (inj["report_primary_injury"].fillna("") + inj["practice_primary_injury"].fillna("")
                ).str.contains("Not injury related", case=False)        # veteran rest, not an injury
    report = inj["report_status"].isin(["Questionable", "Doubtful"]) & ~rest_day
    practice = inj["practice_status"].fillna("").str.contains("Limited|Did Not", regex=True) & ~rest_day
    flagged = inj.loc[report | practice, ["season", "week", "gsis_id"]].drop_duplicates()
    flagged = flagged.rename(columns={"gsis_id": "player_id"}).assign(injury_pre=1)
    pg = pg.merge(flagged, on=["season", "week", "player_id"], how="left")
    pg["injury_pre"] = pg["injury_pre"].fillna(0).astype(int)
    def _note(r):
        injury = r.report_primary_injury if isinstance(r.report_primary_injury, str) else r.practice_primary_injury
        injury = f" ({injury})" if isinstance(injury, str) and injury else ""
        practice = r.practice_status if isinstance(r.practice_status, str) else ""
        if isinstance(r.report_status, str) and r.report_status:
            return f"{r.report_status}{injury}" + (f"; practice: {practice}" if practice else "")
        return f"Practice report{injury}: {practice}"
    note = inj[report | practice].copy()
    note["note"] = [_note(r) for r in note.itertuples()]
    note = note.drop_duplicates(["season", "week", "gsis_id"]).rename(columns={"gsis_id": "player_id"})
    pg = pg.merge(note[["season", "week", "player_id", "note"]].rename(columns={"note": "injury_note"}),
                  on=["season", "week", "player_id"], how="left")

    # Injured during the game (play descriptions + weekly rosters to resolve jersey numbers)
    hurt = _injured_in_game(nd.load_pbp(seasons), nd.load_rosters_weekly(seasons))
    pg["injury_play"] = [hurt.get((g, p)) for g, p in zip(pg["game_id"], pg["player_id"])]
    pg["injured_in_game"] = pg["injury_play"].notna().astype(int)

    # Trades
    trades = nd.load_trades()
    trades = trades.assign(player_id=trades["pfr_id"].map(nd.pfr_to_gsis(seasons)),
                           trade_date=pd.to_datetime(trades["trade_date"]))
    trades = trades.dropna(subset=["player_id"])[["player_id", "trade_date", "gave", "received"]]
    tw = pg[["player_id", "game_id", "game_date"]].merge(trades, on="player_id", how="inner")
    near = (tw["game_date"] - tw["trade_date"]).abs().dt.days <= config.TRADE_WINDOW_DAYS
    tw = tw[near]
    trade_note = {(g, p): f"Traded from {gv} to {rc} on {d:%b %d, %Y}"   # gave = his old team
                  for g, p, gv, rc, d in zip(tw["game_id"], tw["player_id"], tw["gave"], tw["received"], tw["trade_date"])}
    pg["trade_note"] = [trade_note.get((g, p)) for g, p in zip(pg["game_id"], pg["player_id"])]
    pg["trade_window"] = pg["trade_note"].notna().astype(int)
    prev_team = pg.groupby("player_id")["team"].shift(1)
    prev_season = pg.groupby("player_id")["season"].shift(1)
    pg["prev_team"] = prev_team.where(prev_team.ne(pg["team"]) & prev_season.eq(pg["season"]))
    pg["team_changed"] = (prev_team.notna() & prev_team.ne(pg["team"])
                          & prev_season.eq(pg["season"])).astype(int)      # mid-season moves only

    # Returning from an absence: missed one of his team's previous 2 games this season
    sched = nd.load_schedules(seasons)
    team_weeks = pd.concat([sched[["season", "week", "home_team"]].rename(columns={"home_team": "team"}),
                            sched[["season", "week", "away_team"]].rename(columns={"away_team": "team"})])
    team_weeks = team_weeks.sort_values(["season", "team", "week"])
    team_weeks["prev1"] = team_weeks.groupby(["season", "team"])["week"].shift(1)
    team_weeks["prev2"] = team_weeks.groupby(["season", "team"])["week"].shift(2)
    pg = pg.merge(team_weeks, on=["season", "team", "week"], how="left")
    # "played" = any offensive or special-teams snap (box scores miss blockers and decoys)
    snaps = nd.load_snap_counts(seasons)
    snaps = snaps[(snaps["offense_snaps"].fillna(0) + snaps["st_snaps"].fillna(0)) > 0]
    snaps = snaps.assign(player_id=snaps["pfr_player_id"].map(nd.pfr_to_gsis(seasons)))
    played = set(zip(snaps["player_id"], snaps["season"], snaps["week"])) | \
        set(zip(pg["player_id"], pg["season"], pg["week"]))
    def missed(row):
        prevs = [int(w) for w in (row.prev2, row.prev1) if pd.notna(w)]
        return ", ".join(str(w) for w in prevs if (row.player_id, row.season, w) not in played) or None
    pg["missed_weeks"] = [missed(r) for r in pg[["player_id", "season", "prev1", "prev2"]].itertuples()]
    pg["returning"] = pg["missed_weeks"].notna().astype(int)
    pg = pg.drop(columns=["prev1", "prev2"])

    # Planned snap limits
    pg["snap_baseline"] = pg.groupby("player_id")["offense_pct"].transform(
        lambda s: s.shift(1).rolling(4, min_periods=2).mean())
    pg["snap_limited"] = ((pg["offense_pct"] < config.SNAP_LIMIT_FRACTION * pg["snap_baseline"])
                          & (pg["snap_baseline"] >= config.SNAP_LIMIT_MIN_BASELINE)
                          & ((pg["returning"] == 1) | (pg["injury_pre"] == 1))
                          & (pg["injured_in_game"] == 0)).astype(int)

    pg["news_flag_nfl"] = pg[["injury_pre", "injured_in_game", "trade_window",
                              "team_changed"]].max(axis=1)
    return pg
