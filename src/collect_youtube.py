"""Collect YouTube Shorts about players by crawling ~100 NFL channels (YouTube Data API v3).

Searching costs far more quota than listing, so we search only to *discover* channels,
then list each channel's full upload history (playlistItems.list, 1 unit per 50 videos)
and pull durations/stats (videos.list, 1 unit per 50 videos).

Set the key first:  export YOUTUBE_API_KEY=...
Output: data/perception/youtube_videos.parquet with one row per (video, player mentioned):
player_id, video_id, channel_id, published_at, title, duration_s, views, likes,
critical, positive, offfield, tone_score, url. Each video is also the "evidence" shown for a
label. Tone: football_tone.title_tone on the title (his part of it if the title names him).

Notes: Shorts exist from 2021; the API has no Shorts flag, so we keep videos <= 180 s.
View counts are today's totals (and Shorts views were redefined on 2025-03-31), so the
pipeline uses upload counts and title tone, not views.
"""
import os
import re
import time

import pandas as pd
import requests

import config
from src.football_tone import title_tone
from src.text_tools import build_matcher, tone

API = "https://www.googleapis.com/youtube/v3"
MAX_SHORT_SECONDS = 180
START = pd.Timestamp("2021-07-01", tz="UTC")
DISCOVERY_QUERIES = [
    "NFL shorts", "fantasy football shorts", "NFL overrated", "NFL fraud", "NFL washed",
    "NFL highlights shorts", "NFL breakdown shorts", "NFL hot take",
]


UNITS_USED = {"search": 0, "other": 0}     # rough count for this run (see the Quotas page for exact)


def _get(endpoint, **params):
    params["key"] = os.environ["YOUTUBE_API_KEY"]
    r = None
    for attempt in range(6):
        try:
            r = requests.get(f"{API}/{endpoint}", params=params, timeout=30)
        except (requests.ConnectionError, requests.Timeout) as e:
            # Network blip (Wi-Fi drop, handshake timeout): wait 10, 20, 40, 80, 120 s and retry.
            if attempt == 5:
                raise
            print(f"    network problem ({type(e).__name__}), retrying in {min(10 * 2 ** attempt, 120)} s ...")
            time.sleep(min(10 * 2 ** attempt, 120))
            continue
        UNITS_USED["search" if endpoint == "search" else "other"] += 1
        if r.status_code in (500, 502, 503, 504):
            time.sleep(min(10 * 2 ** attempt, 120))
            continue
        if r.status_code == 403 and "quota" in r.text.lower():
            # Free quota, no billing: going over just blocks requests until the daily reset.
            raise SystemExit("YouTube daily quota is used up. Nothing is charged; finished channels are saved. "
                             "Run the same command again after midnight Pacific time (2 a.m. Central).")
        if r.status_code in (400, 401, 403):
            try:
                msg = r.json()["error"]["message"]
            except (ValueError, KeyError, TypeError):
                msg = r.text[:200]
            raise SystemExit(f"YouTube rejected the request: {msg}\nCheck YOUTUBE_API_KEY "
                             "(echo $env:YOUTUBE_API_KEY): one key, 39 characters, starting with AIza.")
        r.raise_for_status()
        return r.json()
    r.raise_for_status()


def discover_channels(queries=DISCOVERY_QUERIES, pages_per_query=2):
    """Search short videos for each query and tally the channels behind them.
    Saves data/perception/youtube_channel_candidates.csv to curate by hand (keep ~100)."""
    tally = {}
    for q in queries:
        token = None
        for _ in range(pages_per_query):
            res = _get("search", part="snippet", q=q, type="video", videoDuration="short",
                       maxResults=50, pageToken=token or "")
            for item in res.get("items", []):
                ch = item["snippet"]["channelId"]
                name = item["snippet"]["channelTitle"]
                tally[ch] = (name, tally.get(ch, (name, 0))[1] + 1)
            token = res.get("nextPageToken")
            if not token:
                break
    df = pd.DataFrame([(c, n, k) for c, (n, k) in tally.items()],
                      columns=["channel_id", "channel_title", "hits"]).sort_values("hits", ascending=False)
    df["keep"] = True    # edit this column by hand, then pass the kept IDs to crawl_channels
    df.to_csv(config.PERCEPTION_DIR / "youtube_channel_candidates.csv", index=False)
    return df


def _iso_seconds(duration):
    m = re.fullmatch(r"P(?:(\d+)D)?T?(?:(\d+)H)?(?:(\d+)M)?(?:(\d+)S)?", duration or "")
    if not m:
        return None
    d, h, mi, s = (int(x) if x else 0 for x in m.groups())
    return d * 86400 + h * 3600 + mi * 60 + s


def crawl_channel(channel_id):
    """All uploads since START that are <= 180 s long."""
    ch = _get("channels", part="contentDetails", id=channel_id)
    if not ch.get("items"):
        return pd.DataFrame()
    uploads = ch["items"][0]["contentDetails"]["relatedPlaylists"]["uploads"]
    ids, token = [], None
    while True:
        res = _get("playlistItems", part="contentDetails", playlistId=uploads,
                   maxResults=50, pageToken=token or "")
        items = res.get("items", [])
        for it in items:
            published = pd.to_datetime(it["contentDetails"].get("videoPublishedAt", "1970-01-01"), utc=True)
            if published >= START:
                ids.append(it["contentDetails"]["videoId"])
        token = res.get("nextPageToken")
        oldest = min((pd.to_datetime(it["contentDetails"].get("videoPublishedAt", "1970-01-01"), utc=True)
                      for it in items), default=START)
        if not token or oldest < START:          # uploads come newest first
            break
    rows = []
    for i in range(0, len(ids), 50):
        res = _get("videos", part="snippet,contentDetails,statistics", id=",".join(ids[i:i + 50]))
        for v in res.get("items", []):
            secs = _iso_seconds(v["contentDetails"].get("duration"))
            if secs is None or secs > MAX_SHORT_SECONDS:
                continue
            rows.append({
                "video_id": v["id"], "channel_id": channel_id,
                "published_at": pd.to_datetime(v["snippet"]["publishedAt"], utc=True),
                "title": v["snippet"]["title"], "description": v["snippet"].get("description", ""),
                "duration_s": secs,
                "views": int(v["statistics"].get("viewCount", 0)),
                "likes": int(v["statistics"].get("likeCount", 0)),
            })
    return pd.DataFrame(rows)


def crawl_channels(channel_ids):
    """Crawl every kept channel; caches raw videos so a re-run skips finished channels.
    A channel that keeps failing on network errors is skipped, retried once at the end,
    and filled in by any later re-run."""
    raw_path = config.PERCEPTION_DIR / "youtube_raw_videos.parquet"
    done_path = config.PERCEPTION_DIR / "youtube_crawled_channels.txt"   # includes channels with 0 shorts
    raw = pd.read_parquet(raw_path) if raw_path.exists() else pd.DataFrame(columns=["channel_id"])
    done = set(raw["channel_id"]) | (set(done_path.read_text().split()) if done_path.exists() else set())
    todo = [c for c in channel_ids if c not in done]
    failed, n = [], 0
    for rnd in (1, 2):
        for ch in todo:
            try:
                videos = crawl_channel(ch)
            except requests.RequestException as e:
                failed.append(ch)
                print(f"    skipped channel {ch} ({type(e).__name__}); "
                      + ("will retry it at the end" if rnd == 1 else "run the same command again later"))
                continue
            raw = pd.concat([raw, videos], ignore_index=True)
            raw.to_parquet(raw_path, index=False)
            with open(done_path, "a") as f:
                f.write(ch + "\n")
            n += 1
            print(f"  youtube: crawled {n} channels, {len(raw)} shorts so far "
                  f"(~{UNITS_USED['other']:,} of 10,000 daily units used this run)")
        if not failed or rnd == 2:
            break
        todo, failed = failed, []
        print(f"  retrying {len(todo)} skipped channel(s) in 60 s ...")
        time.sleep(60)
    if failed:
        print(f"  {len(failed)} channel(s) still not crawled: {', '.join(failed)}. "
              "Run the same command again later; finished channels are skipped.")
    return raw


def head_coach_names(seasons=config.SEASONS):
    """Every head coach's full name in these seasons ("Brian Daboll"): a title about a coach is
    not about his players (see football_tone.title_tone)."""
    from src import nflverse_data as nd
    s = nd.load_schedules(seasons)
    return tuple(sorted({str(n).strip() for k in ("home_coach", "away_coach") for n in s[k].dropna()
                         if str(n).strip()}))


def match_players(raw, players):
    """Tag each video with the players named in its title or description.
    players: DataFrame(player_id, player_display_name) for the whole league. Last names are
    not used here (no game context), only full names and nicknames."""
    matcher = build_matcher(players, allow_last_name=False)
    coaches = head_coach_names()
    rows = []
    for v in raw.to_dict("records"):
        ids = matcher(f"{v['title']} {v.get('description', '')}")
        if not ids:
            continue
        title, spans = matcher.find(v["title"])          # tone from the title only
        off = tone(v["title"])[2]
        for pid in ids:
            crit, pos, tone_score = title_tone(title, spans, pid, coaches)
            rows.append({**{k: v[k] for k in ("video_id", "channel_id", "published_at", "title",
                                               "duration_s", "views", "likes")},
                         "player_id": pid, "critical": crit, "positive": pos, "offfield": off,
                         "tone_score": round(tone_score, 3),
                         "url": f"https://www.youtube.com/shorts/{v['video_id']}"})
    out = pd.DataFrame(rows)
    out.to_parquet(config.PERCEPTION_DIR / "youtube_videos.parquet", index=False)
    return out
