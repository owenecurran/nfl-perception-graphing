"""Download nflverse tables with nflreadpy and cache them as parquet.

Every loader returns a pandas DataFrame for the requested seasons,
regular season only where the table has a game_type/season_type column.
"""
import pandas as pd
import nflreadpy as nfl

import config

PBP_COLUMNS = [
    "game_id", "play_id", "season", "week", "season_type", "game_date", "posteam", "defteam",
    "home_team", "away_team", "qtr", "down", "play_type", "desc",
    "passer_player_id", "rusher_player_id", "receiver_player_id",
    "pass_attempt", "rush_attempt", "complete_pass", "qb_dropback", "sack", "qb_hit",
    "interception", "fumble_lost", "touchdown", "first_down", "success",
    "epa", "wpa", "wp", "cpoe", "air_yards", "yards_after_catch", "xyac_mean_yardage",
    "yards_gained",
    # game clock and score, for clutch moments (game-winning scores, late drops)
    "time", "quarter_seconds_remaining", "game_seconds_remaining", "score_differential",
    "score_differential_post", "td_team", "td_player_id", "fixed_drive", "fixed_drive_result",
    "field_goal_result",
    # who fumbled (to charge lost fumbles to the right player)
    "fumbled_1_player_id",
]


def _cached(name, seasons, loader, required=()):
    """Load one table per season, caching each season to data/raw/<name>_<season>.parquet.
    A cached file missing any `required` column (written by an older version) is re-downloaded."""
    frames = []
    for season in seasons:
        season = int(season)     # nflreadpy rejects numpy integers (e.g. from df["season"].unique())
        path = config.RAW_DIR / f"{name}_{season}.parquet"
        if path.exists():
            df = pd.read_parquet(path)
            if set(required) <= set(df.columns):
                frames.append(df)
                continue
            print(f"    refreshing cached {name} {season} (new columns needed)")
        df = loader(season)
        df.to_parquet(path, index=False)
        frames.append(df)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def _regular_season(df):
    """Keep regular-season rows. Column names differ across seasons (season_type vs game_type),
    so a row counts as regular season if either column says REG."""
    cols = [c for c in ("season_type", "game_type") if c in df.columns]
    if not cols:
        return df
    mask = pd.Series(False, index=df.index)
    for col in cols:
        mask |= df[col].eq("REG")
    return df[mask].copy()


def load_player_stats(seasons=config.SEASONS):
    df = _cached("player_stats", seasons, lambda s: nfl.load_player_stats([s]).to_pandas())
    df = _regular_season(df)
    return df[df["position"].isin(config.POSITIONS)].copy()


def load_pbp(seasons=config.SEASONS):
    def loader(s):
        df = nfl.load_pbp([s]).to_pandas()
        return df[[c for c in PBP_COLUMNS if c in df.columns]]
    return _regular_season(_cached("pbp", seasons, loader, required=["score_differential_post", "time", "fumbled_1_player_id"]))


def load_schedules(seasons=config.SEASONS):
    return _regular_season(_cached("schedules", seasons, lambda s: nfl.load_schedules([s]).to_pandas()))


def load_snap_counts(seasons=config.SEASONS):
    return _regular_season(_cached("snaps", seasons, lambda s: nfl.load_snap_counts([s]).to_pandas()))


def load_injuries(seasons=config.SEASONS):
    return _regular_season(_cached("injuries", seasons, lambda s: nfl.load_injuries([s]).to_pandas()))


def load_rosters_weekly(seasons=config.SEASONS):
    return _regular_season(_cached("rosters_weekly", seasons,
                                   lambda s: nfl.load_rosters_weekly([s]).to_pandas()))


def load_ftn(seasons=config.SEASONS):
    """FTN charting (CC-BY-SA 4.0, credit FTN Data via nflverse). Available from 2022."""
    seasons = [s for s in seasons if s >= 2022]
    return _cached("ftn", seasons, lambda s: nfl.load_ftn_charting([s]).to_pandas())


def load_pfr(stat_type, seasons=config.SEASONS):
    """Pro Football Reference weekly advanced stats: 'pass', 'rush' or 'rec'."""
    return _regular_season(_cached(
        f"pfr_{stat_type}", seasons,
        lambda s: nfl.load_pfr_advstats([s], stat_type=stat_type, summary_level="week").to_pandas()))


def load_trades():
    path = config.RAW_DIR / "trades.parquet"
    if not path.exists():
        nfl.load_trades().to_pandas().to_parquet(path, index=False)
    return pd.read_parquet(path)


def pfr_to_gsis(seasons=config.SEASONS):
    """Map Pro Football Reference IDs to gsis IDs (the player_id used everywhere else)."""
    rw = load_rosters_weekly(seasons)
    ids = rw[["pfr_id", "gsis_id"]].dropna().drop_duplicates("pfr_id")
    return dict(zip(ids["pfr_id"], ids["gsis_id"]))
