"""Collect player mentions and tone from Reddit post-game threads (Arctic Shift API).

For each game: find the post-game threads in r/nfl and both teams' subreddits posted within
two days of kickoff, pull every comment, and count, per player, how many comments mention him
and how many of those use critical, positive or off-field words.

Outputs:
  data/perception/reddit_mentions.parquet  player_id, game_id, subreddit, thread_id,
                                           thread_title, mentions, critical, positive, offfield
                                           (counts used for the label)
  data/perception/reddit_comments.parquet  the comments behind those counts that used critical,
                                           positive or off-field words: player_id, game_id,
                                           subreddit, thread_id, comment_id, created_utc, score,
                                           text (first 300 characters), critical, positive,
                                           offfield, url. Usernames are not kept.
Scores are whatever Arctic Shift archived, usually soon after posting, so they run low.

Arctic Shift has no fixed quota; on HTTP 429 we wait for X-RateLimit-Reset.
For very large pulls its docs recommend the monthly dumps instead.
"""
import re
import time

import pandas as pd
import requests

import config
from src.text_tools import build_matcher, tone

API = "https://arctic-shift.photon-reddit.com/api"
SESSION = requests.Session()
SESSION.headers["User-Agent"] = "CSCI4521-final-project (student research)"
POSTGAME = re.compile(r"post[\s-]?game", re.IGNORECASE)

# nflverse team abbreviation -> team subreddit (check these before a full run)
TEAM_SUBS = {
    "ARI": "AZCardinals", "ATL": "falcons", "BAL": "ravens", "BUF": "buffalobills",
    "CAR": "panthers", "CHI": "CHIBears", "CIN": "bengals", "CLE": "Browns", "DAL": "cowboys",
    "DEN": "DenverBroncos", "DET": "detroitlions", "GB": "GreenBayPackers", "HOU": "Texans",
    "IND": "Colts", "JAX": "Jaguars", "KC": "KansasCityChiefs", "LV": "raiders",
    "LAC": "Chargers", "LA": "LosAngelesRams", "MIA": "miamidolphins", "MIN": "minnesotavikings",
    "NE": "Patriots", "NO": "Saints", "NYG": "NYGiants", "NYJ": "nyjets", "PHI": "eagles",
    "PIT": "steelers", "SF": "49ers", "SEA": "Seahawks", "TB": "buccaneers",
    "TEN": "Tennesseetitans", "WAS": "Commanders",
}
# Team nicknames as they appear in r/nfl post-game thread titles
TEAM_NICK = {
    "ARI": "Cardinals", "ATL": "Falcons", "BAL": "Ravens", "BUF": "Bills", "CAR": "Panthers",
    "CHI": "Bears", "CIN": "Bengals", "CLE": "Browns", "DAL": "Cowboys", "DEN": "Broncos",
    "DET": "Lions", "GB": "Packers", "HOU": "Texans", "IND": "Colts", "JAX": "Jaguars",
    "KC": "Chiefs", "LV": "Raiders", "LAC": "Chargers", "LA": "Rams", "MIA": "Dolphins",
    "MIN": "Vikings", "NE": "Patriots", "NO": "Saints", "NYG": "Giants", "NYJ": "Jets",
    "PHI": "Eagles", "PIT": "Steelers", "SF": "49ers", "SEA": "Seahawks", "TB": "Buccaneers",
    "TEN": "Titans", "WAS": "Commanders",
}
TEAM_NICK_ALIASES = {"WAS": ["Commanders", "Football Team"]}    # Washington Football Team in 2021


def _get(endpoint, params, retries=5):
    for _ in range(retries):
        r = SESSION.get(f"{API}/{endpoint}", params=params, timeout=60)
        if r.status_code == 429:
            time.sleep(float(r.headers.get("X-RateLimit-Reset", 30)) + 1)
            continue
        if r.status_code >= 500:            # "Query timed out" and similar: retry
            time.sleep(5)
            continue
        r.raise_for_status()
        return r.json().get("data", [])
    raise RuntimeError(f"Arctic Shift request failed: {endpoint} {params}")


def _paginate(endpoint, params, max_rows=None):
    """Page through results sorted by created_utc ascending (stop after max_rows)."""
    params = {**params, "limit": 100, "sort": "asc"}
    rows = []
    while True:
        batch = _get(endpoint, params)
        rows.extend(batch)
        if len(batch) < 100 or (max_rows and len(rows) >= max_rows):
            return rows[:max_rows] if max_rows else rows
        params["after"] = int(batch[-1]["created_utc"]) + 1


def find_postgame_threads(subreddit, kickoff):
    """Post-game threads in `subreddit` created within 2 days after kickoff (pd.Timestamp, UTC)."""
    posts = _paginate("posts/search", {
        "subreddit": subreddit,
        "after": int(kickoff.timestamp()),
        "before": int((kickoff + pd.Timedelta(days=2)).timestamp()),
    })
    return [p for p in posts if POSTGAME.search(p.get("title", ""))]


def thread_comments(link_id):
    """The thread's comments, oldest first, capped at REDDIT_MAX_COMMENTS (the immediate reaction)."""
    return _paginate("comments/search", {"link_id": link_id}, max_rows=config.REDDIT_MAX_COMMENTS)


def _permalink(c):
    if c.get("permalink"):
        return "https://www.reddit.com" + c["permalink"]
    thread = str(c.get("link_id", "")).removeprefix("t3_")
    return f"https://www.reddit.com/comments/{thread}/_/{c.get('id', '')}/"


def count_mentions(comments, matcher):
    """Per player: comments mentioning him, and how many of those are critical/positive/off-field.
    Also returns the toned comments themselves, so each label can be traced back to its posts."""
    counts, items = {}, []
    for c in comments:
        body = c.get("body", "")
        ids = matcher(body)
        if not ids:
            continue
        crit, pos, off = tone(body)
        for pid in ids:
            row = counts.setdefault(pid, [0, 0, 0, 0])
            row[0] += 1
            row[1] += crit
            row[2] += pos
            row[3] += off
            if crit or pos or off:
                items.append({"player_id": pid, "comment_id": c.get("id"),
                              "created_utc": c.get("created_utc"), "score": c.get("score"),
                              "text": body[:300], "critical": crit, "positive": pos,
                              "offfield": off, "url": _permalink(c)})
    return counts, items


def kickoff_utc(game):
    """Schedules give gameday + gametime in US Eastern time."""
    local = pd.Timestamp(f"{game['gameday']} {game['gametime'] or '13:00'}")
    return local.tz_localize("America/New_York").tz_convert("UTC")


def collect(schedules, rosters_by_game, seasons=None, limit=None):
    """schedules: nflverse schedules. rosters_by_game: {game_id: DataFrame(player_id,
    player_display_name, team)} for the players who appeared in that game.
    Safe to re-run: games already in the output file are skipped."""
    out_path = config.PERCEPTION_DIR / "reddit_mentions.parquet"
    text_path = config.PERCEPTION_DIR / "reddit_comments.parquet"
    done = pd.read_parquet(out_path) if out_path.exists() else pd.DataFrame()
    done_text = pd.read_parquet(text_path) if text_path.exists() else pd.DataFrame()
    done_games = set(done["game_id"]) if len(done) else set()
    games = schedules if seasons is None else schedules[schedules["season"].isin(seasons)]
    games = games[games["home_score"].notna() & ~games["game_id"].isin(done_games)]
    if limit:
        games = games.head(limit)                   # quick test on a few games
    rows, texts = [], []

    def save():
        pd.concat([done, pd.DataFrame(rows)], ignore_index=True).to_parquet(out_path, index=False)
        pd.concat([done_text, pd.DataFrame(texts)], ignore_index=True).to_parquet(text_path, index=False)

    for n, game in enumerate(games.to_dict("records"), 1):
        roster = rosters_by_game.get(game["game_id"])
        if roster is None or roster.empty:
            continue
        kickoff = kickoff_utc(game)
        subs = {"nfl": build_matcher(roster)}               # last names unique across both teams
        for team in (game["home_team"], game["away_team"]):
            if team in TEAM_SUBS:                           # inside a team sub, use that roster
                subs[TEAM_SUBS[team]] = build_matcher(roster[roster["team"] == team])
        for sub, matcher in subs.items():
            try:
                threads = find_postgame_threads(sub, kickoff)
            except RuntimeError as err:
                print(err)
                continue
            if sub == "nfl":   # r/nfl has one thread per game: keep the one naming both teams
                names = [TEAM_NICK_ALIASES.get(tm, [TEAM_NICK.get(tm, "")])
                         for tm in (game["home_team"], game["away_team"])]
                threads = [t for t in threads
                           if all(any(n and n in t["title"] for n in opts) for opts in names)]
            for t in threads:
                counts, items = count_mentions(thread_comments(t["id"]), matcher)
                rows += [{"player_id": pid, "game_id": game["game_id"], "subreddit": sub,
                          "thread_id": t["id"], "thread_title": t.get("title", ""),
                          "mentions": c[0], "critical": c[1], "positive": c[2], "offfield": c[3]}
                         for pid, c in counts.items()]
                texts += [{**it, "game_id": game["game_id"], "subreddit": sub, "thread_id": t["id"]}
                          for it in items]
        if n % 20 == 0:                                     # checkpoint
            save()
            print(f"  reddit: {n}/{len(games)} games")
    save()
    print(f"  reddit: done, {len(games)} games this run")
    return pd.read_parquet(out_path)
