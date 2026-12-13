"""Run the perception collectors (on your own computer: they need internet access).

  python collect_data.py wikipedia
  python collect_data.py wikipedia-update   # add redirect views (renamed articles), refresh to today
  python collect_data.py reddit --seasons 2025 2026
  $env:YOUTUBE_API_KEY="..."   (PowerShell; bash: export YOUTUBE_API_KEY=...)
  python collect_data.py youtube-discover
  # edit data/perception/youtube_channel_candidates.csv (keep ~100 channels), then:
  python collect_data.py youtube-crawl
  python collect_data.py youtube-update      # new Shorts since each channel's last crawl

After editing the name matcher or tone words in src/text_tools.py (no internet needed):
  python collect_data.py reddit-recount      # redo Reddit counts from the saved comments
  python collect_data.py youtube-match       # redo YouTube player tags from the saved videos

After changing how a team sub's post-game thread is recognized (POSTGAME_BY_SUB):
  python collect_data.py reddit --research-teams MIN

Add --limit N to any step to try it on a few players / games / channels first.

Each step saves progress as it goes and skips work already done, so it is safe to re-run.
Start YouTube daily pulls early: views keep changing, uploads do not.
"""
import argparse
import os
import re

import pandas as pd

import config
from src import nflverse_data as nd


def players_and_rosters(seasons):
    ps = nd.load_player_stats(seasons)
    players = ps[["player_id", "player_display_name"]].drop_duplicates("player_id")
    by_game = {g: d[["player_id", "player_display_name", "team"]].drop_duplicates("player_id")
               for g, d in ps.groupby("game_id")}
    return ps, players, by_game


BLOCK_SHARE = 0.5   # a teammate who sat out blocks a shared last name at >= half the PPR points


def bystanders_by_game(seasons, by_game):
    """{game_id: teammates who sat out but still matter for name matching}: players on either
    team's weekly roster (active, inactive or injured reserve) who recorded no stat in the game,
    share a last name with a player who did, and scored at least BLOCK_SHARE of his PPR points
    over this season and the previous one. The Reddit matcher never counts them; they only stop
    that last name from being matched alone. "Rodgers" with Aaron out (333 PPR in 2021) wasn't
    Amari (10). A backup nobody talks about (Kyle Allen next to Josh Allen) blocks nothing."""
    from src.text_tools import _base_name
    last = lambda n: (_base_name(n).split() or [""])[-1].lower()
    with_prev = sorted((set(seasons) | {s - 1 for s in seasons}) & set(config.SEASONS))
    ppr = nd.load_player_stats(with_prev).groupby(["player_id", "season"])["fantasy_points_ppr"].sum()
    points = lambda pid, season: ppr.get((pid, season), 0) + ppr.get((pid, season - 1), 0)
    rw = nd.load_rosters_weekly(seasons)
    rw = rw[rw["status"].isin(["ACT", "INA", "RES"]) & rw["gsis_id"].notna() & rw["full_name"].notna()]
    rw = rw.rename(columns={"gsis_id": "player_id", "full_name": "player_display_name"})
    sch = nd.load_schedules(seasons)
    sides = pd.concat([sch[["game_id", "season", "week", col]].rename(columns={col: "team"})
                       for col in ("home_team", "away_team")])
    both = sides.merge(rw[["season", "week", "team", "player_id", "player_display_name"]],
                       on=["season", "week", "team"])
    out = {}
    for g, d in both.groupby("game_id"):
        if g not in by_game:
            continue
        season, played = int(d["season"].iloc[0]), by_game[g]
        by_last = {}
        for pid, name in zip(played["player_id"], played["player_display_name"]):
            by_last.setdefault(last(name), []).append(pid)
        d = d[~d["player_id"].isin(set(played["player_id"]))].drop_duplicates("player_id")
        keep = [any(points(pid, season) >= BLOCK_SHARE * points(other, season)
                    for other in by_last.get(last(name), []))
                for pid, name in zip(d["player_id"], d["player_display_name"])]
        if any(keep):
            out[g] = d.loc[keep, ["player_id", "player_display_name", "team"]]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["wikipedia", "wikipedia-update", "reddit", "reddit-recount",
                                     "youtube-discover", "youtube-crawl", "youtube-update", "youtube-match"])
    ap.add_argument("--seasons", type=int, nargs="+", default=config.SEASONS)
    ap.add_argument("--limit", type=int, default=None,
                    help="only this many players / games / channels (to test a step quickly)")
    ap.add_argument("--research-teams", nargs="+", default=None, metavar="TEAM",
                    help="reddit only: search these teams' subreddits again for their saved games "
                         "(e.g. MIN after adding its 'Recap Thread' title) and redo those games")
    args = ap.parse_args()
    if args.step.startswith("wikipedia") and "your_email" in config.CONTACT_EMAIL:
        raise SystemExit("Put your email in CONTACT_EMAIL in config.py first (Wikimedia asks for a contact).")
    if args.step == "wikipedia-update":       # works from the saved titles; no roster download needed
        from src import collect_wikipedia
        collect_wikipedia.update(limit=args.limit)
        return
    if args.step in ("youtube-discover", "youtube-crawl", "youtube-update"):
        key = os.environ.get("YOUTUBE_API_KEY", "").strip()
        if not key:
            raise SystemExit("Set YOUTUBE_API_KEY first. PowerShell: $env:YOUTUBE_API_KEY=\"your-key\"")
        if not re.fullmatch(r"AIza[0-9A-Za-z_\-]{35}", key):
            raise SystemExit(f"YOUTUBE_API_KEY doesn't look like one API key ({len(key)} characters; a key is "
                             "39 characters starting with AIza). Was it pasted twice? Set it again: "
                             "$env:YOUTUBE_API_KEY=\"your-key\"  (and setx YOUTUBE_API_KEY \"your-key\" if you saved it)")
        os.environ["YOUTUBE_API_KEY"] = key
    ps, players, by_game = players_and_rosters(args.seasons)

    if args.step == "wikipedia":
        from src import collect_wikipedia
        collect_wikipedia.collect(players["player_id"], nd.load_rosters_weekly(args.seasons), limit=args.limit,
                                  names=dict(zip(players["player_id"], players["player_display_name"])))
    elif args.step in ("reddit", "reddit-recount"):
        from src import collect_reddit
        if args.research_teams:
            args.research_teams = [t.upper() for t in args.research_teams]
            unknown = [t for t in args.research_teams if t not in collect_reddit.TEAM_SUBS]
            if unknown:
                raise SystemExit(f"Unknown team(s) {unknown}; use nflverse abbreviations like MIN, TB, LA.")
        collect_reddit.collect(nd.load_schedules(args.seasons), by_game, seasons=args.seasons, limit=args.limit,
                               recount=args.step == "reddit-recount",
                               others_by_game=bystanders_by_game(args.seasons, by_game),
                               research_teams=args.research_teams if args.step == "reddit" else None)
    elif args.step == "youtube-discover":
        from src import collect_youtube
        print(collect_youtube.discover_channels().head(30).to_string(index=False))
    elif args.step in ("youtube-crawl", "youtube-update"):
        from src import collect_youtube
        cand = pd.read_csv(config.PERCEPTION_DIR / "youtube_channel_candidates.csv")
        keep = cand["keep"].astype(str).str.strip().str.lower().isin(["true", "1", "yes", "y", "x"])
        channels = cand.loc[keep, "channel_id"].tolist()[:args.limit]
        if args.step == "youtube-crawl":
            raw = collect_youtube.crawl_channels(channels)
        else:
            raw = collect_youtube.update_channels(channels)
        out = collect_youtube.match_players(raw, players)
        print(f"  youtube: {out['video_id'].nunique():,} of {len(raw):,} shorts name a player "
              f"({out['player_id'].nunique()} players)")
    elif args.step == "youtube-match":
        from src import collect_youtube
        raw = pd.read_parquet(config.PERCEPTION_DIR / "youtube_raw_videos.parquet")
        out = collect_youtube.match_players(raw, players)
        print(f"  youtube: {out['video_id'].nunique():,} of {len(raw):,} shorts name a player "
              f"({out['player_id'].nunique()} players)")


if __name__ == "__main__":
    main()
