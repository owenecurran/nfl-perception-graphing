"""Run the perception collectors (on your own computer: they need internet access).

  python collect_data.py wikipedia
  python collect_data.py reddit --seasons 2025 2026
  $env:YOUTUBE_API_KEY="..."   (PowerShell; bash: export YOUTUBE_API_KEY=...)
  python collect_data.py youtube-discover
  # edit data/perception/youtube_channel_candidates.csv (keep ~100 channels), then:
  python collect_data.py youtube-crawl

After editing the name matcher or tone words in src/text_tools.py (no internet needed):
  python collect_data.py reddit-recount      # redo Reddit counts from the saved comments
  python collect_data.py youtube-match       # redo YouTube player tags from the saved videos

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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["wikipedia", "reddit", "reddit-recount", "youtube-discover",
                                     "youtube-crawl", "youtube-match"])
    ap.add_argument("--seasons", type=int, nargs="+", default=config.SEASONS)
    ap.add_argument("--limit", type=int, default=None,
                    help="only this many players / games / channels (to test a step quickly)")
    args = ap.parse_args()
    if args.step == "wikipedia" and "your_email" in config.CONTACT_EMAIL:
        raise SystemExit("Put your email in CONTACT_EMAIL in config.py first (Wikimedia asks for a contact).")
    if args.step in ("youtube-discover", "youtube-crawl"):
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
        collect_reddit.collect(nd.load_schedules(args.seasons), by_game, seasons=args.seasons, limit=args.limit,
                               recount=args.step == "reddit-recount")
    elif args.step == "youtube-discover":
        from src import collect_youtube
        print(collect_youtube.discover_channels().head(30).to_string(index=False))
    elif args.step == "youtube-crawl":
        from src import collect_youtube
        cand = pd.read_csv(config.PERCEPTION_DIR / "youtube_channel_candidates.csv")
        keep = cand["keep"].astype(str).str.strip().str.lower().isin(["true", "1", "yes", "y", "x"])
        raw = collect_youtube.crawl_channels(cand.loc[keep, "channel_id"].tolist()[:args.limit])
        collect_youtube.match_players(raw, players)
    elif args.step == "youtube-match":
        from src import collect_youtube
        raw = pd.read_parquet(config.PERCEPTION_DIR / "youtube_raw_videos.parquet")
        out = collect_youtube.match_players(raw, players)
        print(f"  youtube: {out['video_id'].nunique():,} of {len(raw):,} shorts name a player "
              f"({out['player_id'].nunique()} players)")


if __name__ == "__main__":
    main()
