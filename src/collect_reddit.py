"""Collect player mentions and tone from Reddit post-game threads (Arctic Shift API).

For each game: find the post-game threads in r/nfl and both teams' subreddits posted within
two days of kickoff, pull every comment, and count, per player, how many comments mention him
and how many of those use critical, positive or off-field words.

Outputs:
  data/perception/reddit_mentions.parquet  player_id, game_id, subreddit, thread_id,
                                           thread_title, mentions, critical, positive, offfield
                                           (counts used for the label), and betting,
                                           betting_critical, betting_positive (comments using
                                           betting terms, text_tools.betting; analysis only)
  data/perception/reddit_comments.parquet  the comments behind those counts that used critical,
                                           positive, off-field or betting words: player_id,
                                           game_id, subreddit, thread_id, comment_id, created_utc,
                                           score, text (first 300 characters), critical, positive,
                                           offfield, betting, url. Usernames are not kept.
  data/perception/reddit_named.parquet     EVERY comment that names a player, toned or not
                                           (one row per comment and player named): player_id,
                                           game_id, subreddit, thread_id, comment_id,
                                           created_utc, score, tone_score, critical, positive.
                                           No text. For the explorer's "every time he was
                                           named" list; the label still uses reddit_mentions.
  data/perception/reddit_threads.parquet   game_id, subreddit, thread_id, thread_title,
                                           n_comments (downloaded; labels.py treats a thread
                                           with almost none as missing)
  data/perception/reddit_raw/<thread>.parquet  every downloaded comment (id, body, score,
                                           created_utc, link_id, parent_id), so the counts can be
                                           redone offline: python collect_data.py reddit-recount
Scores are whatever Arctic Shift archived, usually soon after posting, so they run low.

Arctic Shift has no fixed quota; on HTTP 429 we wait for X-RateLimit-Reset.
For very large pulls its docs recommend the monthly dumps instead.
"""
import re
import time

import pandas as pd
import requests

import config
from src.football_tone import tone_for
from src.text_tools import betting, build_matcher, tone

API = "https://arctic-shift.photon-reddit.com/api"
SESSION = requests.Session()
SESSION.headers["User-Agent"] = "CSCI4521-final-project (student research)"
POSTGAME = re.compile(r"post[\s-]?game", re.IGNORECASE)
# Team subs that name their post-game thread differently
POSTGAME_BY_SUB = {
    "minnesotavikings": re.compile(r"post[\s-]?game|recap thread", re.IGNORECASE),  # "Week 5 Recap Thread: ..."
}
THREAD_COLS = ["game_id", "subreddit", "thread_id", "thread_title", "n_comments"]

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
    """GET with retries. 429 = rate limit (wait as told). 422 / 5xx / "Timeout" = the server refused
    or timed out, which often works on a retry ("the database needs to warm up")."""
    last = ""
    for attempt in range(retries):
        time.sleep(0.2)                                   # be considerate: it's a free service
        try:
            r = SESSION.get(f"{API}/{endpoint}", params=params, timeout=60)
        except requests.RequestException as err:          # dropped connection: wait and retry
            last = str(err)
            time.sleep(5 * (attempt + 1))
            continue
        if r.status_code == 429:
            time.sleep(float(r.headers.get("X-RateLimit-Reset", 30)) + 1)
            continue
        body = {}
        try:
            body = r.json()
        except ValueError:
            pass
        if r.status_code == 422 or r.status_code >= 500 or (body.get("data") is None and body.get("error")):
            last = f"HTTP {r.status_code}: {body.get('error') or r.text[:200]}"
            time.sleep(5 * (attempt + 1))
            continue
        r.raise_for_status()
        return body.get("data") or []
    raise RuntimeError(f"Arctic Shift request failed after {retries} tries ({last}): {endpoint} {params}")


def _paginate(endpoint, params, max_rows=None, retries=5):
    """Page through results sorted by created_utc ascending (stop after max_rows).
    Several comments can share a second, so each page starts AT the last timestamp (not after it)
    and duplicates are dropped by id."""
    params = {**params, "limit": 100, "sort": "asc"}
    rows, seen = [], set()
    while True:
        batch = _get(endpoint, params, retries=retries)
        new = [b for b in batch if b.get("id") not in seen]
        seen.update(b.get("id") for b in new)
        rows.extend(new)
        if len(batch) < 100 or not new or (max_rows and len(rows) >= max_rows):
            return rows[:max_rows] if max_rows else rows
        last = int(batch[-1]["created_utc"])
        same_second = all(int(b["created_utc"]) == last for b in batch)
        params["after"] = last + 1 if same_second else last


POST_FIELDS = "id,title,created_utc,num_comments,subreddit"
COMMENT_FIELDS = "id,body,score,created_utc,link_id,parent_id"


def find_postgame_threads(subreddit, kickoff):
    """Post-game threads in `subreddit` created within 2 days after kickoff (pd.Timestamp, UTC).
    r/nfl is huge, so it uses a title keyword search (returns just the threads), falling back to
    listing. Team subreddits are small: listing their 2 days of posts is cheap and reliable,
    while keyword search there often times out on the server."""
    window = {"subreddit": subreddit, "after": int(kickoff.timestamp()),
              "before": int((kickoff + pd.Timedelta(days=2)).timestamp()), "fields": POST_FIELDS}
    pattern = POSTGAME_BY_SUB.get(subreddit, POSTGAME)
    posts = []
    if subreddit.lower() == "nfl":
        try:
            posts = _get("posts/search", {**window, "title": "post game thread", "limit": 100}, retries=2)
        except RuntimeError:
            posts = []
    if not any(pattern.search(p.get("title", "")) for p in posts):
        posts = _paginate("posts/search", window, max_rows=3000)
    unique = {p["id"]: p for p in posts}
    return [p for p in unique.values() if pattern.search(p.get("title", ""))]


def thread_comments(link_id, offline=False):
    """The thread's comments, oldest first, capped at REDDIT_MAX_COMMENTS (the immediate reaction).
    Saved to data/perception/reddit_raw/<thread id>.parquet the first time, then read from there,
    so changing the name matcher or tone words only needs `reddit-recount`, not a new download."""
    raw_dir = config.PERCEPTION_DIR / "reddit_raw"
    path = raw_dir / f"{link_id}.parquet"
    if path.exists():
        df = pd.read_parquet(path)
        df["body"] = df["body"].fillna("").astype(str)
        return df.to_dict("records")
    if offline:
        raise RuntimeError("no saved comments for this thread")
    rows = _paginate("comments/search", {"link_id": link_id, "fields": COMMENT_FIELDS},
                     max_rows=config.REDDIT_MAX_COMMENTS, retries=8)   # ~3 min of patience per page
    raw_dir.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    pd.DataFrame(rows, columns=COMMENT_FIELDS.split(",")).to_parquet(tmp, index=False)
    tmp.replace(path)                     # never leave a half-written file if stopped mid-save
    return rows


def _permalink(c):
    if c.get("permalink"):
        return "https://www.reddit.com" + c["permalink"]
    thread = str(c.get("link_id", "")).removeprefix("t3_")
    return f"https://www.reddit.com/comments/{thread}/_/{c.get('id', '')}/"


def comment_tones(comments, matcher, other_names=(), context_matcher=None, context_ids=frozenset()):
    """For every (comment, player it names): yields (comment, text, spans, player_id,
    critical, positive, offfield, tone_score). Tone is football_tone, scored on his part of
    the comment; off-field words count anywhere in it.
    other_names: the head coaches' names (a clause about them is not about the player).
    context_matcher / context_ids: inside a team sub, the game-wide matcher and the opponent's
    player ids. Opponents are never counted there; their names only end a player's part."""
    for c in comments:
        body = c.get("body", "")
        text, spans = matcher.find(body)
        if not spans:
            continue
        if context_matcher is not None:
            spans += [s for s in context_matcher.find(body)[1] if s[2] in context_ids]
        off = tone(body)[2]
        for pid in {p for _, _, p in spans if p not in context_ids}:
            crit, pos, tone_score = tone_for(text, spans, pid, other_names)
            yield c, text, spans, pid, crit, pos, off, tone_score


def count_mentions(comments, matcher, other_names=(), context_matcher=None, context_ids=frozenset()):
    """Per player: comments mentioning him, and how many of those read as critical / positive
    toward him or use off-field words (see comment_tones for the arguments); then how many use
    betting terms anywhere in the comment, and how many of those are critical / positive toward
    him. Counts: [mentions, critical, positive, offfield, betting, betting_critical,
    betting_positive]. Betting is for analysis only; the label never uses it.
    Also returns the toned comments themselves, so each label can be traced back to its posts,
    and every mention (toned or not, no text) for the explorer's full list."""
    counts, items, named, bet_cache = {}, [], [], {}
    for c, _, _, pid, crit, pos, off, tone_score in comment_tones(
            comments, matcher, other_names, context_matcher, context_ids):
        key = id(c)                          # a comment naming two players is checked once
        if key not in bet_cache:
            bet_cache[key] = betting(c.get("body", ""))
        bet = bet_cache[key]
        row = counts.setdefault(pid, [0, 0, 0, 0, 0, 0, 0])
        row[0] += 1
        row[1] += crit
        row[2] += pos
        row[3] += off
        row[4] += bet
        row[5] += bet and crit
        row[6] += bet and pos
        named.append({"player_id": pid, "comment_id": c.get("id"), "created_utc": c.get("created_utc"),
                      "score": c.get("score"), "tone_score": round(tone_score, 3),
                      "critical": crit, "positive": pos})
        if crit or pos or off or bet:
            items.append({"player_id": pid, "comment_id": c.get("id"),
                          "created_utc": c.get("created_utc"), "score": c.get("score"),
                          "text": c.get("body", "")[:300], "critical": crit, "positive": pos,
                          "offfield": off, "betting": bet, "tone_score": round(tone_score, 3),
                          "url": _permalink(c)})
    return counts, items, named


def game_matchers(game, roster, others=None):
    """The name matchers for one game's threads: ({"nfl": both teams, team sub: that team's
    players}, {team sub: the opponent's player ids}, the head coaches' names for tone).
    roster: players who appeared in the game. others: teammates who sat out but block a
    shared last name (see build_matcher)."""
    coaches = [str(game.get(k) or "").split()[-1] for k in ("home_coach", "away_coach")
               if str(game.get(k) or "").strip()]        # "Ben Johnson" is not Roschon Johnson
    coach_names = [w for k in ("home_coach", "away_coach") for w in str(game.get(k) or "").split()
                   if re.fullmatch(r"[A-Za-z][A-Za-z'\-]{2,}", w)]   # for tone: a clause about the coach
    subs = {"nfl": build_matcher(roster, exclude_last=coaches, others=others)}  # unique across both teams
    opponents = {}
    for team in (game["home_team"], game["away_team"]):
        if team in TEAM_SUBS:                           # inside a team sub, use that roster
            subs[TEAM_SUBS[team]] = build_matcher(
                roster[roster["team"] == team], exclude_last=coaches,
                others=None if others is None else others[others["team"] == team])
            opponents[TEAM_SUBS[team]] = frozenset(roster.loc[roster["team"] != team, "player_id"])
    return subs, opponents, coach_names


def kickoff_utc(game):
    """Schedules give gameday + gametime in US Eastern time."""
    local = pd.Timestamp(f"{game['gameday']} {game['gametime'] or '13:00'}")
    return local.tz_localize("America/New_York").tz_convert("UTC")


def collect(schedules, rosters_by_game, seasons=None, limit=None, recount=False,
            others_by_game=None, research_teams=None):
    """schedules: nflverse schedules. rosters_by_game: {game_id: DataFrame(player_id,
    player_display_name, team)} for the players who appeared in that game.
    others_by_game: same shape, for players on either team's weekly roster who recorded no stat
    (inactive, injured reserve). They are never counted; their names only keep a shared last
    name from being matched alone (see build_matcher).
    Safe to re-run: games already in the output file are skipped.
    recount=True: no internet. Redo the counts for every game whose threads and comments are
    saved (reddit_threads.parquet + reddit_raw/), after editing the matcher or tone words.
    research_teams (e.g. ["MIN"]): search those teams' subreddits again for their saved games,
    after changing how their post-game threads are recognized, and redo those games' counts.
    The other subreddits' threads come from reddit_threads.parquet and reddit_raw/."""
    others_by_game = others_by_game or {}
    out_path = config.PERCEPTION_DIR / "reddit_mentions.parquet"
    text_path = config.PERCEPTION_DIR / "reddit_comments.parquet"
    threads_path = config.PERCEPTION_DIR / "reddit_threads.parquet"
    named_path = config.PERCEPTION_DIR / "reddit_named.parquet"
    done = pd.read_parquet(out_path) if out_path.exists() else pd.DataFrame(columns=["game_id"])
    done_text = pd.read_parquet(text_path) if text_path.exists() else pd.DataFrame(columns=["game_id"])
    done_named = pd.read_parquet(named_path) if named_path.exists() else pd.DataFrame(columns=["game_id"])
    saved_threads = (pd.read_parquet(threads_path) if threads_path.exists()
                     else pd.DataFrame(columns=THREAD_COLS)).reindex(columns=THREAD_COLS)
    games = schedules if seasons is None else schedules[schedules["season"].isin(seasons)]
    games = games[games["home_score"].notna()]
    research_subs = {TEAM_SUBS[t] for t in research_teams or [] if t in TEAM_SUBS}
    if recount:
        games = games[games["game_id"].isin(set(saved_threads["game_id"]))]
    elif research_subs:
        games = games[(games["home_team"].isin(research_teams) | games["away_team"].isin(research_teams))
                      & games["game_id"].isin(set(done["game_id"]))]
    else:
        games = games[~games["game_id"].isin(set(done["game_id"]))]
    by_game_sub = {k: [{"id": r.thread_id, "title": r.thread_title} for r in d.itertuples()]
                   for k, d in saved_threads.groupby(["game_id", "subreddit"])}
    if limit:
        games = games.head(limit)                   # quick test on a few games
    rows, texts, found, named = [], [], [], []
    replaced = set()                                # games redone this run: their old rows go

    def save():
        pd.concat([done[~done["game_id"].isin(replaced)], pd.DataFrame(rows)],
                  ignore_index=True).to_parquet(out_path, index=False)
        pd.concat([done_text[~done_text["game_id"].isin(replaced)], pd.DataFrame(texts)],
                  ignore_index=True).to_parquet(text_path, index=False)
        pd.concat([done_named[~done_named["game_id"].isin(replaced)], pd.DataFrame(named)],
                  ignore_index=True).to_parquet(named_path, index=False)
        pd.concat([saved_threads[~saved_threads["game_id"].isin(replaced)],
                   pd.DataFrame(found, columns=THREAD_COLS)], ignore_index=True) \
          .drop_duplicates(["game_id", "subreddit", "thread_id"], keep="last") \
          .to_parquet(threads_path, index=False)

    def do_game(game, roster):
        """Rows for one game. ok=False if a thread search or download failed: then nothing is
        saved for the game, so it is retried (at the end of this run, and on any re-run)."""
        g_rows, g_texts, g_found, g_named, ok = [], [], [], [], True
        kickoff = kickoff_utc(game)
        subs, opponents, coach_names = game_matchers(game, roster, others_by_game.get(game["game_id"]))
        for sub, matcher in subs.items():
            online = not recount and (not research_subs or sub in research_subs)
            if not online:
                threads = by_game_sub.get((game["game_id"], sub), [])
            else:
                try:
                    threads = find_postgame_threads(sub, kickoff)
                except RuntimeError as err:
                    print(f"    {game['game_id']} r/{sub}: thread search failed ({err})")
                    ok = False
                    continue
                if sub == "nfl":   # r/nfl has one thread per game: keep the one naming both teams
                    names = [TEAM_NICK_ALIASES.get(tm, [TEAM_NICK.get(tm, "")])
                             for tm in (game["home_team"], game["away_team"])]
                    threads = [t for t in threads
                               if all(any(n and n in t["title"] for n in opts) for opts in names)]
            for t in threads:
                try:
                    comments = thread_comments(t["id"], offline=not online)
                except RuntimeError as err:
                    print(f"    skipped thread {t['id']} ({err})")
                    ok = False
                    continue
                g_found.append({"game_id": game["game_id"], "subreddit": sub, "thread_id": t["id"],
                                "thread_title": t.get("title", ""), "n_comments": len(comments)})
                counts, items, all_named = count_mentions(
                    comments, matcher, coach_names,
                    context_matcher=subs["nfl"] if sub in opponents else None,
                    context_ids=opponents.get(sub, frozenset()))
                g_rows += [{"player_id": pid, "game_id": game["game_id"], "subreddit": sub,
                            "thread_id": t["id"], "thread_title": t.get("title", ""),
                            "mentions": c[0], "critical": c[1], "positive": c[2], "offfield": c[3],
                            "betting": c[4], "betting_critical": c[5], "betting_positive": c[6]}
                           for pid, c in counts.items()]
                g_texts += [{**it, "game_id": game["game_id"], "subreddit": sub, "thread_id": t["id"]}
                            for it in items]
                g_named += [{**it, "game_id": game["game_id"], "subreddit": sub, "thread_id": t["id"]}
                            for it in all_named]
        return g_rows, g_texts, g_found, g_named, ok

    def keep(game, result):
        g_rows, g_texts, g_found, g_named, ok = result
        if ok:
            rows.extend(g_rows)
            texts.extend(g_texts)
            found.extend(g_found)
            named.extend(g_named)
            replaced.add(game["game_id"])
        return ok

    failed = []
    for n, game in enumerate(games.to_dict("records"), 1):
        roster = rosters_by_game.get(game["game_id"])
        if roster is None or roster.empty:
            continue
        if not keep(game, do_game(game, roster)):
            failed.append((game, roster))
            print(f"    {game['game_id']}: " + ("a saved comment file is missing; kept its old counts" if recount
                                                else "not saved yet, will retry it at the end"))
        if n % (200 if recount else 20) == 0:               # checkpoint
            save()
            print(f"  reddit: {n}/{len(games)} games{' recounted' if recount else ''}")
    if failed and not recount:                              # one more try, after a pause
        print(f"  reddit: retrying {len(failed)} game(s) that had a failed request")
        time.sleep(60)
        failed = [(game, roster) for game, roster in failed if not keep(game, do_game(game, roster))]
    save()
    what = ("recounted from saved comments" if recount else
            f"re-searched in r/{', r/'.join(sorted(research_subs))}" if research_subs else "this run")
    print(f"  reddit: done, {len(replaced)} of {len(games)} games {what}")
    if failed:
        status = "old counts kept" if recount or research_subs else "not saved"
        print(f"  reddit: {len(failed)} game(s) still incomplete ({status}): "
              f"{', '.join(g['game_id'] for g, _ in failed)}. Run the same command again later to retry "
              "them (saved comments are reused, so it's quick).")
    return pd.read_parquet(out_path)
