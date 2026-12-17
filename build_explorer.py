"""Build an interactive player explorer: a single HTML page you open in any browser.

  python build_explorer.py            # writes outputs/<run>/player_explorer.html and opens it
  python build_explorer.py --site     # also writes docs/index.html, which GitHub Pages serves from
                                      # this repo (copied post text left out, links kept; --keep-text keeps it)

Pick a season, search for a player, drag to pan, Ctrl+scroll (or pinch, or the +/- buttons) to
zoom, hover for details, click a dot or a table row to see that player's games. Click a game
to see his lines for it (over/under, biggest swing highlighted), the spread and total, and the
posts and videos behind its reaction label, and every comment and Short that named him (toned
or not). On a phone: tap a dot, pinch with two fingers to zoom and pan (one finger scrolls the
page). Everything is embedded in the one file (no server, no internet needed), so you can also
send the file to someone, except the full lists of comments and Shorts naming each player: those
are one small file per player in named/ next to the page, loaded when a list is opened (send the
folder with it).
"""
import json
import sys
import time
import webbrowser

import pandas as pd

import config
from src import features, labels, nflverse_data as nd, prop_lines

USE_SYNTHETIC = None        # None = real labels if they exist, else the synthetic test run
EVIDENCE_PER_GAME = 5       # posts/videos shown per favorable or unfavorable game
EVIDENCE_CHARS = 180        # text kept per item (the full text is in evidence.parquet)
KEY_PLAYS_PER_GAME = 6
NAMED_DIR = "named"         # next to the page: named/<player_id>.js, every comment and Short naming him
KEY_PLAY_ORDER = ["Game-winning TD", "On the game-winning field-goal drive",
                  "Lost fumble", "Interception off his hands", "Interception thrown",
                  "Interception off his receiver's hands (not charged to him)",
                  "Dropped pass in a clutch moment", "Biggest play", "Costliest play"]


def _clean_id(x):
    if x is None or (isinstance(x, float) and pd.isna(x)):
        return None
    return str(int(x)) if isinstance(x, float) else str(x)


def _links(df):
    """Ids for outside links: PFR/ESPN game and player pages, Wikipedia titles, Reddit threads."""
    seasons = sorted(int(x) for x in df["season"].unique())
    sched = nd.load_schedules(seasons).drop_duplicates("game_id").set_index("game_id")
    ros = nd.load_rosters_weekly(seasons)[["gsis_id", "pfr_id", "espn_id"]].dropna(subset=["gsis_id"])
    ids = ros.groupby("gsis_id").last()
    wiki_path = config.PERCEPTION_DIR / "wiki_titles.csv"
    wiki = pd.read_csv(wiki_path).set_index("player_id")["title"].to_dict() if wiki_path.exists() else {}
    threads = {}
    rm_path = config.PERCEPTION_DIR / "reddit_mentions.parquet"
    if rm_path.exists():
        rm = pd.read_parquet(rm_path)
        if "thread_id" in rm.columns:
            for gid, g in rm.drop_duplicates(["game_id", "thread_id"]).groupby("game_id"):
                threads[gid] = [[s_, t, ti] for s_, t, ti in zip(g["subreddit"], g["thread_id"], g["thread_title"])]
    return sched, ids, wiki, threads


def _key_plays(df):
    path = config.PROCESSED_DIR / "key_plays.parquet"
    if path.exists():
        kp = pd.read_parquet(path)
    else:
        seasons = sorted(int(x) for x in df["season"].unique())
        kp = features._clutch(nd.load_pbp(seasons), nd.load_ftn(seasons))[1]
    kp = kp.assign(order=kp["kind"].map({k: i for i, k in enumerate(KEY_PLAY_ORDER)}))
    kp = kp.sort_values(["order", "play_id"]).drop_duplicates(["player_id", "game_id", "play_id"])  # most specific label wins
    kp = kp.groupby(["player_id", "game_id"]).head(KEY_PLAYS_PER_GAME)
    out = {}
    for (pid, gid), g in kp.sort_values("play_id").groupby(["player_id", "game_id"], sort=False):
        out[(pid, gid)] = [[k, None if pd.isna(q) else int(q), t or "", (d or "")[:240],
                            None if pd.isna(w) else round(float(w), 3)]
                           for k, q, t, d, w in zip(g["kind"], g["qtr"], g["time"], g["desc"], g["wpa"])]
    return out


def _turnover_summary(t):
    """[INTs charged to him, INTs off his hands, fumbles lost, INTs off his receivers' hands] or 0"""
    num = lambda c: 0 if pd.isna(getattr(t, c, 0)) else int(getattr(t, c, 0) or 0)
    off = num("ints_off_hands")
    out = [max(num("passing_interceptions") - off, 0), num("drop_ints"), num("fumbles_lost"), off]
    return out if any(out) else 0


def _news(t):
    """The week's news for one player-game row, as short fields for the explorer."""
    get = lambda c: getattr(t, c, None)
    has = lambda c: get(c) is not None and not (isinstance(get(c), float) and pd.isna(get(c)))
    n = {}
    if get("injury_pre") == 1 and has("injury_note"):
        n["inj"] = get("injury_note")
    elif get("injury_pre") == 1:
        n["inj"] = "On the injury report"
    if has("injury_play"):
        n["hurt"] = get("injury_play")[:240]
    if has("trade_note"):
        n["trade"] = get("trade_note")
    if get("team_changed") == 1:
        n["newteam"] = get("prev_team") if has("prev_team") else "another team"
    if get("returning") == 1:
        n["ret"] = get("missed_weeks") if has("missed_weeks") else "?"
    if get("snap_limited") == 1:
        n["snap"] = [round(float(get("offense_pct")), 2), round(float(get("snap_baseline")), 2)]
    if get("offfield_pre") == 1:
        n["offpre"] = 1
    if get("offfield_post") == 1:
        n["offpost"] = 1
    return n or 0


def _evidence(df, synthetic):
    path = config.PROCESSED_DIR / ("evidence_SYNTHETIC.parquet" if synthetic else "evidence.parquet")
    ev = pd.read_parquet(path) if path.exists() else labels.build_evidence(df, synthetic=synthetic)
    lab = df.set_index(["player_id", "game_id"])["label"]
    ev = ev.assign(label=pd.MultiIndex.from_frame(ev[["player_id", "game_id"]]).map(lab))
    ev = ev[ev["label"].isin([1, 2])]
    # items that push the same way as the label first, then the most-seen
    ev = ev.assign(agrees=((ev["label"] == 1) & (ev["push"] > 0)) | ((ev["label"] == 2) & (ev["push"] < 0)))
    ev = ev.sort_values(["agrees", "engagement"], ascending=False)
    return ev.groupby(["player_id", "game_id"]).head(EVIDENCE_PER_GAME)


def _named(df, threads, gid_index):
    """Every Reddit comment and YouTube Short that named each player in each game, toned or not
    (Reddit: data/perception/reddit_named.parquet, written by reddit-recount; YouTube: his tags
    in youtube_videos.parquet within YT_WINDOW_DAYS of game day, as in the label).
    Returns ({player_id: {game index: [[source index, tone (1 positive, -1 critical, 0 none),
    tone score x 100, comment or video id, thread index in gameMeta (Reddit) or -1, points or
    views], ...]}}, source names). Reddit comments first (most points first), then Shorts (most
    views first): points and views aren't on one scale. Ids and numbers only, no text."""
    parts = []
    path = config.PERCEPTION_DIR / "reddit_named.parquet"
    if path.exists():
        rn = pd.read_parquet(path)
        parts.append(pd.DataFrame({"player_id": rn["player_id"], "game_id": rn["game_id"],
                                   "source": "r/" + rn["subreddit"], "id": rn["comment_id"],
                                   "thread": rn["thread_id"], "eng": rn["score"],
                                   "critical": rn["critical"], "positive": rn["positive"],
                                   "tone_score": rn["tone_score"]}))
    else:
        print("  no reddit_named.parquet yet: run  python collect_data.py reddit-recount  "
              "to list every Reddit comment naming a player")
    yt_path = config.PERCEPTION_DIR / "youtube_videos.parquet"
    if yt_path.exists():
        yt = pd.read_parquet(yt_path, columns=["video_id", "published_at", "views", "player_id",
                                               "critical", "positive", "tone_score"])
        day = pd.to_datetime(yt["published_at"], utc=True).dt.tz_localize(None).dt.normalize()
        # published on day d counts for a game on d-6 ... d (the label's window), so join on those dates
        cand = pd.concat([yt.assign(game_date=(day - pd.Timedelta(days=k)).astype(df["game_date"].dtype))
                          for k in range(config.YT_WINDOW_DAYS)], ignore_index=True)
        m = cand.merge(df[["player_id", "game_id", "game_date"]], on=["player_id", "game_date"])
        parts.append(pd.DataFrame({"player_id": m["player_id"], "game_id": m["game_id"],
                                   "source": "YouTube Short", "id": m["video_id"], "thread": None,
                                   "eng": m["views"], "critical": m["critical"],
                                   "positive": m["positive"], "tone_score": m["tone_score"]}))
    if not parts:
        return {}, []
    nm = pd.concat(parts, ignore_index=True)
    nm = nm[nm["game_id"].isin(gid_index)]
    sources = sorted(nm["source"].unique().tolist())
    src_index = {s_: i for i, s_ in enumerate(sources)}
    thread_index = {(g, t[1]): i for g, ts in threads.items() for i, t in enumerate(ts)}
    nm = (nm.assign(is_yt=nm["source"] == "YouTube Short")
            .sort_values(["is_yt", "eng"], ascending=[True, False], na_position="last"))
    out = {}
    for (pid, gid), g in nm.groupby(["player_id", "game_id"], sort=False):
        out.setdefault(pid, {})[gid_index[gid]] = [
            [src_index[s_], 1 if pos else -1 if crit else 0,
             None if pd.isna(ts) else int(round(ts * 100)), i,
             -1 if t is None or pd.isna(t) else thread_index.get((gid, t), t),
             None if pd.isna(e) else int(e)]
            for s_, pos, crit, ts, i, t, e in zip(g["source"], g["positive"], g["critical"],
                                                 g["tone_score"], g["id"], g["thread"], g["eng"])]
    return out, sources


def _write_named(named, folder):
    """named/<player_id>.js for each player: NAMED("<player_id>", {game index: [...]}). A script,
    not JSON, so the page can load it from disk too (file:// pages can't fetch JSON)."""
    folder.mkdir(parents=True, exist_ok=True)
    for old in folder.glob("*.js"):
        old.unlink()
    total = 0
    for pid, by_game in named.items():
        text = f"NAMED({json.dumps(pid)},{json.dumps(by_game, separators=(',', ':'))});\n"
        (folder / f"{pid}.js").write_text(text, encoding="utf-8")
        total += len(text.encode("utf-8"))
    print(f"Wrote {len(named)} files to {folder} ({total / 1e6:.1f} MB): every comment and Short naming each player")


def build(site=False, keep_text=False):
    synthetic = USE_SYNTHETIC
    if synthetic is None:
        synthetic = not (config.PROCESSED_DIR / "labeled.parquet").exists()
    labeled = config.PROCESSED_DIR / ("labeled_SYNTHETIC.parquet" if synthetic else "labeled.parquet")
    run_dir = config.OUTPUT_DIR / "SYNTHETIC_TEST_ONLY" if synthetic else config.OUTPUT_DIR
    run_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(labeled)

    print("Building lines and over/under results ...")
    long = prop_lines.build(df)
    df = prop_lines.add_prop_summary(df, long)
    market_keys = list(prop_lines.MARKETS)
    props = {}
    for (pid, gid), g in long.groupby(["player_id", "game_id"], sort=False):
        props[(pid, gid)] = [[market_keys.index(m), float(l), float(a), int(b), int(big),
                              int(src == "sportsbook")]
                             for m, l, a, b, big, src in zip(g["market"], g["line"], g["actual"],
                                                             g["beat"], g["biggest"], g["line_source"])]
    print("Collecting the posts behind each label ...")
    ev = _evidence(df, synthetic)
    if site and not keep_text:
        # Public page: link to Reddit comments and YouTube Shorts instead of copying their text
        # (other people's posts; YouTube's API policies limit keeping and showing titles).
        ev = ev.assign(text=ev["text"].where(ev["url"].isna() | (ev["url"] == ""), ""))
    sources = sorted(ev["source"].dropna().unique().tolist())
    evidence = {}
    for (pid, gid), g in ev.groupby(["player_id", "game_id"], sort=False):
        evidence[(pid, gid)] = [[sources.index(s), (t or "")[:EVIDENCE_CHARS], u or "",
                                 None if pd.isna(e) else int(e), k == "views", int(pu)]
                                for s, t, u, e, k, pu in zip(g["source"], g["text"], g["url"],
                                                             g["engagement"], g["engagement_kind"], g["push"])]

    print("Gathering links, news and key plays ...")
    sched, ids, wiki, threads = _links(df)
    key_plays = _key_plays(df)
    players = (df.drop_duplicates("player_id").set_index("player_id")[["player_display_name", "position"]])
    pid_index = {pid: i for i, pid in enumerate(players.index)}
    player_list = [[n, p, _clean_id(ids["pfr_id"].get(pid)), _clean_id(ids["espn_id"].get(pid)), wiki.get(pid), pid]
                   for pid, n, p in zip(players.index, players["player_display_name"], players["position"])]
    game_ids = sorted(df["game_id"].unique())
    gid_index = {g: i for i, g in enumerate(game_ids)}
    print("Listing every comment and Short that named each player ...")
    named, named_sources = ({}, []) if synthetic else _named(df, threads, gid_index)
    game_list = []
    for g in game_ids:
        row = sched.loc[g] if g in sched.index else None
        game_list.append([g, None if row is None else _clean_id(row.get("pfr")),
                          None if row is None else _clean_id(row.get("espn")),
                          None if row is None else str(row.get("gameday")), threads.get(g, [])])

    def r(x, nd=2):
        return None if pd.isna(x) else round(float(x), nd)

    games = {}
    for season, g in df.sort_values(["season", "week"]).groupby("season"):
        rows = []
        for t in g.itertuples():
            label = -1 if pd.isna(t.label) else int(t.label)
            rows.append([pid_index[t.player_id], int(t.week), t.team, t.opponent_team,
                         r(t.fantasy_points_ppr, 1), r(t.expected_ppr, 1), r(t.surprise_z),
                         r(t.impact_z), label, int(getattr(t, "news_flag", 0) or 0),
                         int(getattr(t, "snap_limited", 0) or 0),
                         props.get((t.player_id, t.game_id), 0),
                         [r(t.team_spread, 1), r(t.team_margin, 0), r(t.total_line, 1), r(t.total_points, 0)],
                         [r(t.n_tone_items, 0), r(t.n_critical, 0), r(t.n_positive, 0), r(t.spike)],
                         evidence.get((t.player_id, t.game_id), 0),
                         gid_index[t.game_id], _news(t), key_plays.get((t.player_id, t.game_id), 0),
                         ([int(getattr(t, "gw_td", 0) or 0), int(getattr(t, "gw_drive", 0) or 0),
                           getattr(t, "gw_score_type", None) if isinstance(getattr(t, "gw_score_type", None), str) else None,
                           None if pd.isna(getattr(t, "clutch_drops", float("nan"))) else int(t.clutch_drops)]
                          if (getattr(t, "gw_drive", 0) or 0) or (getattr(t, "clutch_drops", 0) or 0) > 0 else 0),
                         _turnover_summary(t),
                         len(named.get(t.player_id, {}).get(gid_index[t.game_id], []))])
        games[int(season)] = rows

    payload = {"players": player_list, "games": games, "gameMeta": game_list, "synthetic": bool(synthetic),
               "markets": [[k, v[0], k in prop_lines.LOWER_IS_BETTER] for k, v in prop_lines.MARKETS.items()],
               "sources": sources, "spikeThreshold": config.SPIKE_THRESHOLD,
               "minToned": config.MIN_TONED_ITEMS, "toneMargin": config.TONE_MARGIN,
               "sportsbookLines": bool((long["line_source"] == "sportsbook").any()), "site": bool(site),
               "namedSources": named_sources, "namedDir": NAMED_DIR, "build": time.strftime("%Y%m%d%H%M%S"),
               "commentCut": config.COMMENT_TONE_CUT, "ytDays": config.YT_WINDOW_DAYS}
    data = json.dumps(payload, separators=(",", ":")).replace("</", "<\\/")
    html = TEMPLATE.replace("__DATA__", data)
    out = run_dir / "player_explorer.html"
    out.write_text(html, encoding="utf-8")
    print(f"Wrote {out} ({out.stat().st_size / 1e6:.1f} MB)")
    _write_named(named, run_dir / NAMED_DIR)
    if site:
        site_dir = config.ROOT / "docs"          # GitHub Pages: Settings -> Pages -> main branch, /docs
        site_dir.mkdir(exist_ok=True)
        (site_dir / "index.html").write_text(html, encoding="utf-8")
        _write_named(named, site_dir / NAMED_DIR)
        (site_dir / ".nojekyll").write_text("", encoding="utf-8")   # serve the file as-is, no Jekyll build
        print(f"Wrote {site_dir / 'index.html'}: commit and push it, and GitHub Pages serves it (see README).")
        if synthetic:
            print("!! This page uses SYNTHETIC perception data (fake reactions and placeholder posts about real "
                  "players). Fine for testing the upload; publish the real run before sharing it widely.")
    return out


TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Player explorer: fantasy surprise vs. winning impact</title>
<meta name="description" content="Explore how NFL players' fantasy points, efficiency, betting lines and public reaction line up, game by game, 2021-2026.">
<style>
.viz-root {
  color-scheme: light;
  --page: #f9f9f9; --surface-1: #ffffff; --text-primary: #191919; --text-secondary: #666666;
  --grid: #e7e7e7; --axis: #c2c2c2; --border: rgba(11,11,11,0.10);
  --fav: #257de0; --unfav: #ec4647; --neutral: #d4d4d4; --none: #b4b4b4; --unlabeled: #e2e2e2;
  --accent: #257de0; --warn-bg: #fdecec; --warn-ink: #a12a2b;
  --good-bg: #e3effc; --good-ink: #1757ac; --bad-bg: #fde7e7; --bad-ink: #a12a2b;
}
@media (prefers-color-scheme: dark) {
  .viz-root {
    color-scheme: dark;
    --page: #0b0b0b; --surface-1: #191919; --text-primary: #efefef; --text-secondary: #9c9c9c;
    --grid: #303030; --axis: #474747; --border: rgba(255,255,255,0.10);
    --fav: #338ced; --unfav: #eb6263; --neutral: #4a4a4a; --none: #6e6e6e; --unlabeled: #333333;
    --accent: #338ced; --warn-bg: #3a1c1c; --warn-ink: #f2a3a3;
    --good-bg: #17304f; --good-ink: #9cc8f5; --bad-bg: #3a1c1c; --bad-ink: #f2a3a3;
  }
}
* { box-sizing: border-box; }
html { -webkit-text-size-adjust: 100%; text-size-adjust: 100%; }
body { margin: 0; }
.viz-root { font-family: system-ui, -apple-system, "Segoe UI", sans-serif; background: var(--page);
  color: var(--text-primary); min-height: 100vh; padding: 20px 24px 40px; }
h1 { font-size: 20px; font-weight: 600; margin: 0 0 4px; }
.sub { color: var(--text-secondary); font-size: 13px; margin: 0 0 14px; max-width: 900px; }
.banner { background: var(--warn-bg); color: var(--warn-ink); border-radius: 8px; padding: 8px 12px;
  font-size: 13px; font-weight: 600; margin-bottom: 14px; }
.filters { display: flex; flex-wrap: wrap; gap: 14px; align-items: center; margin-bottom: 12px; font-size: 13px; }
.filters label { color: var(--text-secondary); display: inline-flex; gap: 6px; align-items: center; }
select, input[type=search], button { font: inherit; font-size: 13px; color: var(--text-primary);
  background: var(--surface-1); border: 1px solid var(--axis); border-radius: 6px; padding: 5px 8px; }
input[type=search] { width: 220px; }
button { cursor: pointer; }
button:hover { border-color: var(--text-secondary); }
.seg { display: inline-flex; border: 1px solid var(--axis); border-radius: 6px; overflow: hidden; }
.seg button { border: 0; border-radius: 0; }
.seg button[aria-pressed=true] { background: var(--accent); color: #fff; }
.pos-toggle { display: inline-flex; gap: 4px; }
.pos-toggle label { border: 1px solid var(--axis); border-radius: 6px; padding: 4px 8px; color: var(--text-primary); cursor: pointer; }
.pos-toggle input { margin: 0; }
.layout { display: grid; grid-template-columns: minmax(0, 1fr) 470px; gap: 16px; align-items: start; }
@media (max-width: 1100px) { .layout { grid-template-columns: minmax(0, 1fr); } }
.card { background: var(--surface-1); border: 1px solid var(--border); border-radius: 10px; padding: 14px; }
.chart-wrap { position: relative; }
.zoom-ctl { position: absolute; top: 6px; right: 6px; display: flex; gap: 4px; }
.zoom-ctl button { min-width: 30px; height: 30px; padding: 0 8px; font-size: 15px; line-height: 1; }
.zoom-ctl select { height: 30px; padding: 0 6px; }
/* pan-x pan-y: one finger scrolls the page past the chart; two-finger pinches are handled in script */
canvas { display: block; width: 100%; height: 620px; cursor: grab; touch-action: pan-x pan-y;
  -webkit-tap-highlight-color: transparent; }
canvas.dragging { cursor: grabbing; }
.legend { display: flex; flex-wrap: wrap; gap: 16px; align-items: center; font-size: 12px; color: var(--text-secondary); margin-top: 8px; }
.key { display: inline-flex; align-items: center; gap: 6px; }
.dot { width: 10px; height: 10px; border-radius: 50%; display: inline-block; }
.gradient { width: 120px; height: 8px; border-radius: 4px; display: inline-block; }
.hint { font-size: 12px; color: var(--text-secondary); }
.legend + .hint { margin-top: 6px; }
.tooltip { position: absolute; pointer-events: none; background: var(--surface-1); border: 1px solid var(--border);
  border-radius: 8px; padding: 8px 10px; font-size: 12px; box-shadow: 0 4px 14px rgba(0,0,0,0.12);
  display: none; min-width: 170px; max-width: min(320px, calc(100% - 8px)); z-index: 5; }
.tooltip .name { font-weight: 600; font-size: 13px; }
.tooltip .meta { color: var(--text-secondary); margin-bottom: 6px; }
.tooltip .row { display: flex; justify-content: space-between; gap: 12px; }
.tooltip .row span:first-child { color: var(--text-secondary); }
.tooltip .row span:last-child { font-weight: 600; font-variant-numeric: tabular-nums; text-align: right; }
.panel h2 { font-size: 16px; margin: 0 0 2px; }
.panel .meta { color: var(--text-secondary); font-size: 13px; margin-bottom: 10px; }
.stats { display: grid; grid-template-columns: repeat(3, 1fr); gap: 8px; margin-bottom: 12px; }
.stat { border: 1px solid var(--border); border-radius: 8px; padding: 6px 8px; }
.stat .l { font-size: 11px; color: var(--text-secondary); }
.stat .v { font-size: 16px; font-weight: 600; }
table { border-collapse: collapse; width: 100%; font-size: 12px; }
th, td { text-align: right; padding: 4px 6px; border-bottom: 1px solid var(--grid); font-variant-numeric: tabular-nums; white-space: nowrap; }
th:first-child, td:first-child, th.l, td.l { text-align: left; }
th { color: var(--text-secondary); font-weight: 600; position: sticky; top: 0; background: var(--surface-1); cursor: pointer; user-select: none; }
.scroll { max-height: 420px; overflow: auto; }
.table-card { margin-top: 16px; }
.table-card .scroll { max-height: 380px; }
tbody tr { cursor: pointer; }
tbody tr:hover, tbody tr:focus { background: var(--grid); outline: none; }
tr.selected { background: var(--grid); font-weight: 600; }
/* player column stays put while the wide table scrolls sideways (phones) */
#table th:first-child, #table td:first-child { position: sticky; left: 0; background: var(--surface-1); }
#table th { z-index: 1; }
#table th:first-child { z-index: 2; }
#table tbody tr:hover td:first-child, #table tbody tr:focus td:first-child, #table tr.selected td:first-child { background: var(--grid); }
.react { display: inline-flex; align-items: center; gap: 5px; }
.games-list tbody tr.open { background: var(--grid); }
.games-list tr.detail { cursor: default; background: transparent !important; }
.games-list tr.detail > td { white-space: normal; text-align: left; padding: 4px 4px 14px; }
.detail-box { border-left: 3px solid var(--accent); padding: 2px 0 2px 10px; overflow-wrap: anywhere; }
.sec { font-size: 12px; font-weight: 600; margin: 10px 0 4px; }
.sec:first-child { margin-top: 2px; }
.kv { display: grid; grid-template-columns: 64px 1fr auto; gap: 4px 8px; align-items: center; font-size: 12px; }
.kv .k { color: var(--text-secondary); }
.chip { display: inline-flex; align-items: center; gap: 3px; padding: 1px 8px; border-radius: 999px;
  font-size: 11px; font-weight: 600; white-space: nowrap; }
.chip.good { background: var(--good-bg); color: var(--good-ink); }
.chip.bad { background: var(--bad-bg); color: var(--bad-ink); }
.chip.flat { background: var(--grid); color: var(--text-secondary); }
.lines-table { margin-top: 2px; }
.lines-table th { position: static; cursor: default; }
.lines-table td, .lines-table th { padding: 3px 5px; }
.lines-table tr.biggest td { font-weight: 600; background: var(--good-bg); }
.lines-table tr.biggest.miss td { background: var(--bad-bg); }
.lines-table tr.biggest td:first-child { box-shadow: inset 3px 0 0 var(--text-primary); }
.tag { font-size: 10px; font-weight: 600; text-transform: uppercase; letter-spacing: 0.03em; color: var(--text-secondary); margin-left: 6px; }
.ev { border-top: 1px solid var(--grid); padding: 6px 0; font-size: 12px; }
.ev .src { color: var(--text-secondary); margin-left: 6px; }
.ev .txt { margin-top: 3px; }
.ev a { color: var(--accent); }
.named-filter { margin: 2px 0 6px; flex-wrap: wrap; }
.named-filter button { font-size: 12px; padding: 4px 8px; }
.ev.nm { display: flex; flex-wrap: wrap; align-items: center; gap: 2px 6px; padding: 4px 0; }
.ev.nm .src { margin-left: 0; }
.ev.nm a { margin-left: auto; }
.named-actions { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 6px; }
.named-actions button { font-size: 12px; padding: 4px 8px; }
.small { font-size: 11px; color: var(--text-secondary); margin-top: 6px; }
.filters2 { display: flex; flex-wrap: wrap; gap: 12px; align-items: center; margin: -4px 0 4px; font-size: 13px; }
.filters2 > span.lead { color: var(--text-secondary); font-weight: 600; }
.filters2 label { color: var(--text-secondary); display: inline-flex; gap: 6px; align-items: center; }
.filters2 select.active { border-color: var(--accent); box-shadow: inset 0 0 0 1px var(--accent); }
.filter-help { font-size: 11.5px; color: var(--text-secondary); margin: 0 0 12px; }
.filter-count { font-weight: 600; color: var(--text-primary); }
.panel-head { display: flex; align-items: flex-start; justify-content: space-between; gap: 8px; }
.close { font-size: 12px; padding: 3px 8px; white-space: nowrap; }
.credits { margin-top: 18px; font-size: 12px; color: var(--text-secondary); max-width: 1000px; line-height: 1.5; }
.credits div + div { margin-top: 4px; }
.credits b { color: var(--text-primary); font-weight: 600; }
.games-list td, .games-list th { padding: 4px 4px; }
.games-list tr.sub { cursor: pointer; }
.games-list tr.sub > td { padding: 0 4px 5px; border-bottom: 1px solid var(--grid); white-space: normal; text-align: left; }
.games-list tr.has-sub > td { border-bottom: 0; }
.flags { display: flex; flex-wrap: wrap; gap: 4px; }
.flag { font-size: 10.5px; font-weight: 600; padding: 1px 7px; border-radius: 4px; white-space: nowrap; }
.flag.news { background: var(--bad-bg); color: var(--bad-ink); }
.flag.clutch { background: var(--good-bg); color: var(--good-ink); }
.flag.clutch.miss { background: var(--bad-bg); color: var(--bad-ink); }
.wl { font-weight: 600; }
.result-head { font-size: 13px; font-weight: 600; margin: 2px 0 2px; }
.news-box { background: var(--bad-bg); color: var(--bad-ink); border-radius: 6px; padding: 6px 8px; font-size: 12px; }
.news-box div + div { margin-top: 4px; }
.news-box b { font-weight: 600; }
.play { border-top: 1px solid var(--grid); padding: 5px 0; font-size: 12px; }
.play .when { color: var(--text-secondary); margin-left: 6px; }
.play .desc { margin-top: 2px; font-family: ui-monospace, "Cascadia Mono", Consolas, monospace; font-size: 11px; }
.links { display: grid; grid-template-columns: 1fr; gap: 3px; font-size: 12px; }
.links a { color: var(--accent); }
.touch-only { display: none; }

/* ---------- touch screens: bigger tap targets, 16px inputs (stops iOS zooming in on focus) */
@media (pointer: coarse) {
  select, input[type=search] { font-size: 16px; min-height: 38px; }
  button { font-size: 14px; min-height: 38px; }
  .pos-toggle label { padding: 8px 10px; }
  .zoom-ctl button { min-width: 40px; height: 38px; }
  .close { min-height: 32px; }
}
@media (hover: none) and (pointer: coarse) {
  .touch-only { display: inline; }
  .mouse-only, #zoomSpeed { display: none; }     /* zoom speed only affects the mouse wheel */
}
/* short landscape phones: keep the whole chart on screen */
@media (max-height: 520px) and (pointer: coarse) { canvas { height: max(280px, 88vh); } }

/* ---------- phones */
@media (max-width: 700px) {
  .viz-root { padding: 14px 12px 32px; }
  h1 { font-size: 18px; }
  .card { padding: 10px; }
  .layout { gap: 12px; }
  .table-card { margin-top: 12px; }
  /* filters as a compact grid: season | min games | color by, then view, positions, search */
  .filters { display: grid; grid-template-columns: 1fr 1fr 1.6fr; gap: 10px; align-items: end; }
  .filters > label { flex-direction: column; align-items: stretch; gap: 3px; }
  .filters > label select, .filters > label input { width: 100%; min-width: 0; }
  .filters .f-season { order: 1; }
  .filters .f-min { order: 2; }
  .filters .f-color { order: 3; }
  .filters .seg { order: 4; grid-column: 1 / -1; justify-self: start; }
  .filters .pos-toggle { order: 5; grid-column: 1 / -1; }
  .filters .find { order: 6; grid-column: 1 / 3; }
  .filters #clear { order: 7; justify-self: start; }
  .filters2 { display: grid; grid-template-columns: 1fr 1fr; gap: 8px 10px; margin: 0 0 6px; }
  .filters2 > span.lead, .filters2 > .filter-count { grid-column: 1 / -1; }
  .filters2 label { flex-direction: column; align-items: stretch; gap: 3px; }
  .filters2 select { width: 100%; }
  .filters2 button { justify-self: start; }
  canvas { height: clamp(320px, 105vw, 72vh); }
  .zoom-ctl { position: static; justify-content: flex-end; margin-bottom: 6px; }
  .stats { gap: 6px; }
  .stat .v { font-size: 15px; }
  .table-x { overflow-x: auto; }
  .games-list .react-txt { position: absolute; width: 1px; height: 1px; overflow: hidden; clip: rect(0 0 0 0); white-space: nowrap; }
  .games-list td, .games-list th { padding: 4px 3px; }
  .lines-table td.l { white-space: normal; }
  .lines-table .tag { display: block; margin-left: 0; }
}
</style>
</head>
<body>
<div class="viz-root">
  <h1>Player explorer: fantasy surprise vs. winning impact</h1>
  <p class="sub">Each dot is a player's season average (or a single game). Right = more fantasy points than expected before kickoff;
    up = more winning impact from low-attention stats. Color shows how the public reacted, or how many of his lines he beat.
    Pick a player, then click any game to see his lines (over/under), the spread and total, and the posts behind the reaction.</p>
  <div id="banner" class="banner" hidden>SYNTHETIC TEST DATA: reaction colors, posts and off-field flags come from fake perception data and mean nothing. Positions, lines, injuries, trades, key plays and links are real nflverse data.</div>

  <div class="filters" role="group" aria-label="Filters">
    <label class="f-season">Season <select id="season"></select></label>
    <span class="seg" role="group" aria-label="View">
      <button id="viewSeason" aria-pressed="true">Season averages</button>
      <button id="viewGames" aria-pressed="false">Individual games</button>
    </span>
    <span class="pos-toggle" id="positions" aria-label="Positions"></span>
    <label class="f-min">Min games <select id="minGames"><option>1</option><option>3</option><option selected>6</option><option>10</option></select></label>
    <label class="find">Find a player <input id="search" type="search" list="names" placeholder="Type a name..." autocomplete="off"></label>
    <datalist id="names"></datalist>
    <button id="clear">Clear</button>
    <label class="f-color">Color by <select id="colorBy"><option value="reaction">Public reaction</option><option value="lines">Lines beaten</option></select></label>
  </div>
  <div class="filters2" role="group" aria-label="Show only">
    <span class="lead">Show only</span>
    <label>Efficiency <select data-filter="eff"><option value="">Any</option><option value="yes">Efficient</option><option value="no">Not efficient</option></select></label>
    <label>Reaction <select data-filter="fav"><option value="">Any</option><option value="yes">Favorable</option><option value="no">Not favorable</option></select></label>
    <label>Lines <select data-filter="lines"><option value="">Any</option><option value="yes">Usually beats them</option><option value="no">Usually misses</option></select></label>
    <label>Fantasy <select data-filter="fant"><option value="">Any</option><option value="yes">Above expectations</option><option value="no">Below expectations</option></select></label>
    <button id="resetFilters">Reset filters</button>
    <span id="filterCount" class="filter-count"></span>
  </div>
  <p class="filter-help" id="filterHelp"></p>

  <div class="layout">
    <div class="card">
      <div class="chart-wrap">
        <div class="zoom-ctl"><select id="zoomSpeed" aria-label="Zoom speed"><option value="0.5">Slow zoom</option><option value="1">Normal zoom</option><option value="2">Fast zoom</option></select><button id="zoomIn" aria-label="Zoom in">+</button><button id="zoomOut" aria-label="Zoom out">−</button><button id="zoomReset">Reset</button></div>
        <canvas id="chart" role="img" aria-label="Scatter plot of fantasy surprise against winning impact"></canvas>
        <div id="tip" class="tooltip" role="status"></div>
      </div>
      <div class="legend" id="legend"></div>
      <div class="hint"><span class="mouse-only">Drag to pan. Two-finger scroll, pinch, or the mouse wheel to zoom (speed setting in the corner). Double-click to reset. Click a dot to see that player's games; click empty space or press Esc to clear.</span><span class="touch-only">Tap a dot to see that player's games. Pinch with two fingers to zoom and move the chart (one finger scrolls the page), or use the + / − buttons. Tap empty space to clear.</span></div>
    </div>
    <div class="card panel" id="panel" aria-live="polite"></div>
  </div>

  <div class="card table-card">
    <div class="hint" id="tableCaption" style="margin-bottom:6px"></div>
    <div class="scroll"><table id="table"><thead></thead><tbody></tbody></table></div>
  </div>

  <footer class="credits">
    <div><b>About.</b> CSCI 4521 (machine learning) final project: how public reaction to NFL players lines up with fantasy points, betting lines and low-attention efficiency stats, 2021–2026. Not affiliated with the NFL, any team, or any sportsbook.</div>
    <div><b>Data.</b> nflverse via nflreadpy (play-by-play, schedules and closing lines, rosters, injury reports, trades, Pro Football Reference advanced stats). FTN charting data, CC-BY-SA 4.0, credit FTN Data via nflverse. Attention and tone from Wikimedia pageviews, Reddit post-game threads (via Arctic Shift) and the YouTube Data API. Player prop lines are pre-game estimates, not sportsbook lines.</div>
  </footer>
</div>

<script type="application/json" id="data">__DATA__</script>
<script>
(() => {
  const DATA = JSON.parse(document.getElementById("data").textContent);
  const PLAYERS = DATA.players;               // [name, position]
  const POSITIONS = ["QB", "RB", "WR", "TE"];
  const LABEL_NAMES = {1: "Favorable", 2: "Unfavorable", 0: "No reaction", "-1": "Not labeled"};
  const SHORT_NAMES = {1: "Favorable", 2: "Unfavorable", 0: "None", "-1": "\u2013"};
  const root = document.querySelector(".viz-root");
  const canvas = document.getElementById("chart"), ctx = canvas.getContext("2d");
  const tip = document.getElementById("tip");
  const state = { season: null, view: "season", positions: new Set(POSITIONS), minGames: 6,
                  selected: null, filter: "", sortKey: "z", sortDir: -1, points: [], domain: null,
                  colorBy: "reaction", openWeek: null, autoZoomed: false, named: null,
                  filters: { eff: "", fav: "", lines: "", fant: "" } };
  if (DATA.synthetic) document.getElementById("banner").hidden = false;

  // ---------- helpers
  const el = (tag, attrs = {}, text) => { const e = document.createElement(tag);
    for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v); if (text != null) e.textContent = text; return e; };
  const cssVar = name => getComputedStyle(root).getPropertyValue(name).trim();
  const fmt = (v, d = 2) => v == null || Number.isNaN(v) ? "-" : (v > 0 ? "+" : "") + v.toFixed(d);
  const fmtPlain = (v, d = 1) => v == null || Number.isNaN(v) ? "-" : v.toFixed(d);
  const pct = v => v == null || Number.isNaN(v) ? "-" : Math.round(v * 100) + "%";
  function hexToRgb(h) { h = h.replace("#", ""); return [0, 2, 4].map(i => parseInt(h.slice(i, i + 2), 16)); }
  function mix(a, b, t) { const A = hexToRgb(a), B = hexToRgb(b);
    return "rgb(" + A.map((x, i) => Math.round(x + (B[i] - x) * t)).join(",") + ")"; }
  function divergingColor(net, span = 0.5) {   // red (-span) -> neutral gray (0) -> blue (+span)
    if (net == null || Number.isNaN(net)) return cssVar("--unlabeled");
    const t = Math.max(-1, Math.min(1, net / span));
    return t < 0 ? mix(cssVar("--neutral"), cssVar("--unfav"), -t) : mix(cssVar("--neutral"), cssVar("--fav"), t);
  }
  const avgColor = a => state.colorBy === "lines" ? divergingColor(a.netBeat, 1.5) : divergingColor(a.net);
  const gameColor = g => state.colorBy === "lines" ? divergingColor(g.netBeat, 3) : labelColor(g.label);
  function labelColor(l) { return l === 1 ? cssVar("--fav") : l === 2 ? cssVar("--unfav") : l === 0 ? cssVar("--none") : cssVar("--unlabeled"); }

  // ---------- data shaping
  const MARKETS = DATA.markets, SOURCES = DATA.sources;      // [key, name, lowerIsBetter]
  const games = s => DATA.games[s].map(r => { const props = r[11] || null;
    const beat = props ? props.filter(p => p[3] > 0).length : null, missed = props ? props.filter(p => p[3] < 0).length : null;
    return { pid: r[0], week: r[1], team: r[2], opp: r[3], ppr: r[4], exp: r[5], z: r[6], impact: r[7], label: r[8],
      newsFlag: r[9], snap: r[10], props, gl: r[12], tone: r[13], ev: r[14] || null,
      meta: DATA.gameMeta[r[15]], gi: r[15], news: r[16] || null, keys: r[17] || null, clutch: r[18] || null, tov: r[19] || null,
      named: r[20] || 0,
      beat, nLines: props ? props.length : 0, netBeat: props ? beat - missed : null, ...score(r[12]) }; });
  function score(gl) {      // team score, opponent score and W/L from the margin and total points
    const [, margin, , pts] = gl || [];
    if (margin == null || pts == null) return { wl: null };
    return { ts: (pts + margin) / 2, os: (pts - margin) / 2, wl: margin > 0 ? "W" : margin < 0 ? "L" : "T" };
  }
  // short tags for a game's news and clutch moments
  function newsTags(g) {
    const n = g.news || {}, out = [];
    if (n.inj) out.push(["Injury report", "news"]);
    if (n.hurt) out.push(["Hurt during game", "news"]);
    if (n.trade) out.push(["Traded", "news"]);
    if (n.newteam) out.push([`New team (was ${n.newteam})`, "news"]);
    if (n.ret) out.push(["Back from absence", "news"]);
    if (n.snap) out.push([`Snap-limited ${Math.round(n.snap[0] * 100)}%`, "news"]);
    if (n.offpre || n.offpost) out.push(["Off-field news", "news"]);
    if (g.clutch) { const [td, drive, kind, drops] = g.clutch;
      if (td) out.push(["\u2605 Game-winning TD", "clutch"]);
      else if (drive) out.push([`\u2605 Game-winning ${kind === "FG" ? "FG " : ""}drive`, "clutch"]);
      if (drops) out.push([`Clutch drop${drops > 1 ? "s" : ""} (${drops})`, "clutch miss"]); }
    if (g.tov) { const [ints, offHands, fum] = g.tov;      // turnovers he was responsible for
      if (ints) out.push([ints > 1 ? `${ints} INTs` : "INT thrown", "clutch miss"]);
      if (offHands) out.push([offHands > 1 ? `${offHands} INTs off his hands` : "INT off his hands", "clutch miss"]);
      if (fum) out.push([fum > 1 ? `${fum} lost fumbles` : "Lost fumble", "clutch miss"]); }
    return out;
  }
  const cache = {};
  function seasonData(s) {
    if (cache[s]) return cache[s];
    const g = games(s), byPlayer = new Map();
    for (const row of g) { if (!byPlayer.has(row.pid)) byPlayer.set(row.pid, []); byPlayer.get(row.pid).push(row); }
    const avgs = [];
    for (const [pid, rows] of byPlayer) {
      const scored = rows.filter(r => r.z != null && r.impact != null);
      if (!scored.length) continue;
      const labeled = rows.filter(r => r.label >= 0);
      const teams = {}; rows.forEach(r => teams[r.team] = (teams[r.team] || 0) + 1);
      const mean = (arr, k) => arr.reduce((a, r) => a + r[k], 0) / arr.length;
      const fav = labeled.length ? labeled.filter(r => r.label === 1).length / labeled.length : null;
      const unf = labeled.length ? labeled.filter(r => r.label === 2).length / labeled.length : null;
      const lined = rows.filter(r => r.props), nLines = lined.reduce((t, r) => t + r.nLines, 0);
      avgs.push({ pid, name: PLAYERS[pid][0], pos: PLAYERS[pid][1],
        team: Object.entries(teams).sort((a, b) => b[1] - a[1])[0][0], games: rows.length,
        ppr: mean(rows.filter(r => r.ppr != null), "ppr"), z: mean(scored, "z"), impact: mean(scored, "impact"),
        fav, unf, net: fav == null ? null : fav - unf,
        beatShare: nLines ? lined.reduce((t, r) => t + r.beat, 0) / nLines : null,
        netBeat: lined.length ? mean(lined, "netBeat") : null, rows });
    }
    return (cache[s] = { games: g, avgs, byPid: new Map(avgs.map(a => [a.pid, a])) });
  }
  // "Show only" filters; any combination. Each is "" (any), "yes" or "no".
  // Season view tests his season averages; game view tests each game.
  const FILTER_TESTS = {
    eff:   { season: a => a.impact == null ? null : a.impact > 0,       game: g => g.impact == null ? null : g.impact > 0 },
    fav:   { season: a => a.net == null ? null : a.net > 0,             game: g => g.label < 0 ? null : g.label === 1 },
    lines: { season: a => a.beatShare == null ? null : a.beatShare > 0.5, game: g => g.netBeat == null ? null : g.netBeat > 0 },
    fant:  { season: a => a.z == null ? null : a.z > 0,                 game: g => g.z == null ? null : g.z > 0 },
  };
  function passes(item, mode) {
    for (const [k, want] of Object.entries(state.filters)) {
      if (!want) continue;
      const v = FILTER_TESTS[k][mode](item);
      if (v == null || v !== (want === "yes")) return false;     // no data -> hidden while filtering
    }
    return true;
  }
  function visibleAverages() {
    const d = seasonData(state.season);
    return d.avgs.filter(a => state.positions.has(a.pos) && a.games >= state.minGames && passes(a, "season"));
  }
  function visibleGames() {
    const d = seasonData(state.season);
    return d.games.filter(g => state.positions.has(PLAYERS[g.pid][1]) && g.z != null && g.impact != null && passes(g, "game"));
  }

  // ---------- controls
  const seasons = Object.keys(DATA.games).map(Number).sort();
  const seasonSel = document.getElementById("season");
  seasons.forEach(s => seasonSel.appendChild(el("option", { value: s }, String(s))));
  state.season = seasons[seasons.length - 1];
  seasonSel.value = state.season;
  const posBox = document.getElementById("positions");
  POSITIONS.forEach(p => { const lab = el("label"); const cb = el("input", { type: "checkbox", value: p });
    cb.checked = true; lab.appendChild(cb); lab.appendChild(document.createTextNode(" " + p)); posBox.appendChild(lab);
    cb.addEventListener("change", () => { cb.checked ? state.positions.add(p) : state.positions.delete(p); refresh(true); }); });
  seasonSel.addEventListener("change", () => { state.season = +seasonSel.value; refresh(true); });
  document.getElementById("minGames").addEventListener("change", e => { state.minGames = +e.target.value; refresh(false); });
  const vS = document.getElementById("viewSeason"), vG = document.getElementById("viewGames");
  function setView(v) { state.view = v; vS.setAttribute("aria-pressed", v === "season"); vG.setAttribute("aria-pressed", v === "games"); refresh(true); }
  vS.addEventListener("click", () => setView("season"));
  vG.addEventListener("click", () => setView("games"));
  const search = document.getElementById("search");
  search.addEventListener("input", () => { state.filter = search.value.trim().toLowerCase(); renderTable();
    const exact = seasonData(state.season).avgs.find(a => a.name.toLowerCase() === state.filter);
    if (exact) select(exact.pid, true); });
  const coarse = window.matchMedia("(pointer: coarse)");
  search.addEventListener("keydown", e => { if (e.key === "Enter") {
    const m = seasonData(state.season).avgs.filter(a => a.name.toLowerCase().includes(state.filter));
    if (m.length) select(m[0].pid, true);
    if (coarse.matches) search.blur(); } });        // close the on-screen keyboard so the chart shows
  document.getElementById("clear").addEventListener("click", () => deselect());
  const filterSels = [...document.querySelectorAll("[data-filter]")];
  function updateFilterUI() {
    for (const sel of filterSels) sel.classList.toggle("active", !!sel.value);
    const total = state.view === "season"
      ? seasonData(state.season).avgs.filter(a => state.positions.has(a.pos) && a.games >= state.minGames).length
      : seasonData(state.season).games.filter(g => state.positions.has(PLAYERS[g.pid][1]) && g.z != null && g.impact != null).length;
    const shown = state.view === "season" ? visibleAverages().length : visibleGames().length;
    const any = Object.values(state.filters).some(Boolean);
    document.getElementById("filterCount").textContent = any ? `Showing ${shown} of ${total} ${state.view === "season" ? "players" : "games"}` : "";
    document.getElementById("filterHelp").textContent = state.view === "season"
      ? "Efficient = winning impact above average for his position. Favorable = more favorable than unfavorable reactions. Usually beats them = beat over half his lines. Above expectations = averaged more fantasy points than projected. All for the selected season."
      : "Per game: efficient = winning impact above average; favorable = labeled favorable (not favorable = no reaction or unfavorable); usually beats them = beat more lines than he missed; above expectations = more fantasy points than projected.";
  }
  for (const sel of filterSels) sel.addEventListener("change", () => { state.filters[sel.dataset.filter] = sel.value; refresh(true); });
  document.getElementById("resetFilters").addEventListener("click", () => {
    for (const sel of filterSels) { sel.value = ""; state.filters[sel.dataset.filter] = ""; } refresh(true); });
  // Deselect: click empty chart space, press Esc, or use the Clear / close buttons
  function deselect() {
    if (state.selected == null && !state.filter) return;
    state.selected = null; state.openWeek = null; search.value = ""; state.filter = "";
    if (state.autoZoomed) { state.domain = null; state.autoZoomed = false; }
    refresh(false);
  }
  document.addEventListener("keydown", e => { if (e.key === "Escape") deselect(); });
  document.getElementById("colorBy").addEventListener("change", e => { state.colorBy = e.target.value; draw(); });

  // ---------- chart geometry
  const M = { l: 58, r: 18, t: 18, b: 48 };
  let W = 0, H = 0, dpr = 1, narrow = false;      // narrow = phone-width chart: tighter margins, shorter labels
  function resize() { dpr = window.devicePixelRatio || 1; const rect = canvas.getBoundingClientRect();
    W = rect.width; H = rect.height; canvas.width = W * dpr; canvas.height = H * dpr;
    narrow = W < 560; M.l = narrow ? 46 : 58; M.r = narrow ? 10 : 18; M.b = narrow ? 42 : 48; draw(); }
  function fitDomain() {
    const pts = state.view === "season" ? visibleAverages() : visibleGames();
    if (!pts.length) return { x: [-2, 2], y: [-2, 2] };
    const xs = pts.map(p => p.z), ys = pts.map(p => p.impact);
    const pad = (lo, hi) => { const r = (hi - lo) || 1; return [lo - r * 0.08, hi + r * 0.08]; };
    return { x: pad(Math.min(...xs), Math.max(...xs)), y: pad(Math.min(...ys), Math.max(...ys)) };
  }
  // Zoom limits: you can zoom out to 1.25x the full view of the data (no further), zoom in up to
  // 40x, and pan only until the data's edge (plus that same bit of room) reaches the edge of the chart.
  const MAX_ZOOM_OUT = 1.25, MAX_ZOOM_IN = 40;
  function limitBox() {          // everything that should stay reachable: the plotted points,
    const box = fitDomain();     // plus the selected player's individual games
    const a = state.selected != null ? seasonData(state.season).byPid.get(state.selected) : null;
    if (a) for (const g of a.rows) { if (g.z == null || g.impact == null) continue;
      box.x = [Math.min(box.x[0], g.z), Math.max(box.x[1], g.z)];
      box.y = [Math.min(box.y[0], g.impact), Math.max(box.y[1], g.impact)]; }
    return box;
  }
  function clampDomain(d) {
    const box = limitBox(), out = {};
    for (const k of ["x", "y"]) {
      const full = box[k][1] - box[k][0], maxW = full * MAX_ZOOM_OUT, minW = full / MAX_ZOOM_IN;
      const mid = (d[k][0] + d[k][1]) / 2, w = Math.min(Math.max(d[k][1] - d[k][0], minW), maxW);
      let lo = mid - w / 2, hi = mid + w / 2;
      const pad = (maxW - full) / 2, boxLo = box[k][0] - pad, boxHi = box[k][1] + pad;
      if (lo < boxLo) { hi += boxLo - lo; lo = boxLo; }
      if (hi > boxHi) { lo -= hi - boxHi; hi = boxHi; }
      out[k] = [lo, hi];
    }
    return out;
  }
  const plotW = () => W - M.l - M.r, plotH = () => H - M.t - M.b;
  const sx = v => M.l + (v - state.domain.x[0]) / (state.domain.x[1] - state.domain.x[0]) * plotW();
  const sy = v => M.t + plotH() - (v - state.domain.y[0]) / (state.domain.y[1] - state.domain.y[0]) * plotH();
  const ix = px => state.domain.x[0] + (px - M.l) / plotW() * (state.domain.x[1] - state.domain.x[0]);
  const iy = py => state.domain.y[0] + (M.t + plotH() - py) / plotH() * (state.domain.y[1] - state.domain.y[0]);
  function ticks(lo, hi, n = 6) { const raw = (hi - lo) / n, p = Math.pow(10, Math.floor(Math.log10(raw)));
    const step = [1, 2, 5, 10].map(m => m * p).find(s => s >= raw); const out = [];
    for (let v = Math.ceil(lo / step) * step; v <= hi + 1e-9; v += step) out.push(+v.toFixed(10)); return out; }

  function draw() {
    if (!W) return;
    if (!state.domain) state.domain = fitDomain();
    const c = ctx; c.setTransform(dpr, 0, 0, dpr, 0, 0); c.clearRect(0, 0, W, H);
    const surface = cssVar("--surface-1"), ink = cssVar("--text-primary"), ink2 = cssVar("--text-secondary");
    c.font = `${narrow ? 11 : 12}px system-ui, -apple-system, 'Segoe UI', sans-serif`;
    // grid + ticks
    c.strokeStyle = cssVar("--grid"); c.lineWidth = 1; c.fillStyle = ink2;
    c.textAlign = "center"; c.textBaseline = "top";
    for (const t of ticks(...state.domain.x, narrow ? 4 : 6)) { const x = Math.round(sx(t)) + 0.5;
      c.beginPath(); c.moveTo(x, M.t); c.lineTo(x, M.t + plotH()); c.stroke(); c.fillText(t.toFixed(1), x, M.t + plotH() + 6); }
    c.textAlign = "right"; c.textBaseline = "middle";
    for (const t of ticks(...state.domain.y)) { const y = Math.round(sy(t)) + 0.5;
      c.beginPath(); c.moveTo(M.l, y); c.lineTo(M.l + plotW(), y); c.stroke(); c.fillText(t.toFixed(1), M.l - 8, y); }
    // zero lines
    c.strokeStyle = cssVar("--axis");
    if (state.domain.x[0] < 0 && state.domain.x[1] > 0) { const x = Math.round(sx(0)) + 0.5; c.beginPath(); c.moveTo(x, M.t); c.lineTo(x, M.t + plotH()); c.stroke(); }
    if (state.domain.y[0] < 0 && state.domain.y[1] > 0) { const y = Math.round(sy(0)) + 0.5; c.beginPath(); c.moveTo(M.l, y); c.lineTo(M.l + plotW(), y); c.stroke(); }
    // axis titles + quadrant names
    c.fillStyle = ink2; c.textAlign = "center"; c.textBaseline = "bottom";
    c.fillText(narrow ? "Fantasy surprise (z): below  ←  →  above" : "Fantasy surprise (z): below expected  ←  →  above expected",
               M.l + plotW() / 2, H - 4);
    c.save(); c.translate(narrow ? 11 : 14, M.t + plotH() / 2); c.rotate(-Math.PI / 2); c.textBaseline = "middle";
    c.fillText("Winning impact (z): less  ←  →  more", 0, 0); c.restore();
    c.textAlign = "left"; c.textBaseline = "top";
    c.fillText(narrow ? "Efficient, below expected" : "Efficient, below-expected points", M.l + 8, M.t + 6);
    c.textAlign = "right"; c.textBaseline = "bottom";
    c.fillText(narrow ? "Above expected, less efficient" : "Above-expected points, less efficient", M.l + plotW() - 8, M.t + plotH() - 6);

    c.save(); c.beginPath(); c.rect(M.l, M.t, plotW(), plotH()); c.clip();
    const sel = state.selected;
    state.points = [];
    const dot = (x, y, r, fill, alpha = 1, ringColor = surface, ringW = 2) => {
      c.globalAlpha = alpha; c.beginPath(); c.arc(x, y, r, 0, 2 * Math.PI);
      c.lineWidth = ringW; c.strokeStyle = ringColor; c.stroke(); c.fillStyle = fill; c.fill(); c.globalAlpha = 1; };
    if (state.view === "season") {
      const avgs = visibleAverages();
      for (const a of avgs) { const x = sx(a.z), y = sy(a.impact);
        dot(x, y, 4.5, avgColor(a), sel != null && sel !== a.pid ? 0.25 : 1);
        state.points.push({ x, y, kind: "avg", d: a }); }
      if (sel != null) { const a = seasonData(state.season).byPid.get(sel);
        if (a) { for (const g of a.rows.filter(r => r.z != null && r.impact != null)) {
            const x = sx(g.z), y = sy(g.impact);
            const open = g.week === state.openWeek;
            if (g.newsFlag) c.setLineDash([2, 2]);      // dashed ring = news week
            c.beginPath(); c.arc(x, y, open ? 6 : 4, 0, 2 * Math.PI); c.lineWidth = open ? 3 : 2; c.strokeStyle = gameColor(g); c.stroke();
            c.setLineDash([]);
            state.points.push({ x, y, kind: "game", d: g }); }
          dot(sx(a.z), sy(a.impact), 7, avgColor(a), 1, ink, 2); } }
    } else {
      for (const g of visibleGames()) { const x = sx(g.z), y = sy(g.impact);
        const faded = sel != null && sel !== g.pid;
        dot(x, y, 3.5, gameColor(g), faded ? 0.15 : 0.9, surface, 1);
        state.points.push({ x, y, kind: "game", d: g }); }
      if (sel != null) for (const p of state.points.filter(p => p.d.pid === sel))
        dot(p.x, p.y, p.d.week === state.openWeek ? 7 : 5, gameColor(p.d), 1, ink, p.d.week === state.openWeek ? 3 : 2);
    }
    c.restore();
    // selective labels: the selected player, or the most extreme season averages
    c.fillStyle = ink; c.font = "600 12px system-ui, -apple-system, 'Segoe UI', sans-serif"; c.textBaseline = "bottom";
    const boxes = [];      // placed label rectangles, so labels never overprint each other
    const labelAt = (name, x, y, force = false) => {
      if (x < M.l || x > M.l + plotW() || y < M.t || y > M.t + plotH()) return false;
      const w = c.measureText(name).width, right = x > M.l + plotW() * 0.8 || x + 9 + w > M.l + plotW();
      const bx = right ? x - 9 - w : x + 9, by = y - 18, box = [bx - 2, by - 2, bx + w + 2, by + 16];
      if (!force && boxes.some(b => box[0] < b[2] && box[2] > b[0] && box[1] < b[3] && box[3] > b[1])) return false;
      boxes.push(box); c.textAlign = right ? "right" : "left"; c.fillText(name, x + (right ? -9 : 9), y - 4); return true; };
    if (sel != null) { const a = seasonData(state.season).byPid.get(sel);
      if (a && state.view === "season") labelAt(a.name, sx(a.z), sy(a.impact), true);
      else if (a) { const pts = state.points.filter(p => p.d.pid === sel); if (pts.length) labelAt(a.name, pts[0].x, pts[0].y, true); } }
    else if (state.view === "season") {
      const avgs = visibleAverages(), xr = (state.domain.x[1] - state.domain.x[0]), yr = (state.domain.y[1] - state.domain.y[0]);
      let placed = 0;
      for (const a of [...avgs].sort((p, q) => (Math.abs(q.z) / xr + Math.abs(q.impact) / yr) - (Math.abs(p.z) / xr + Math.abs(p.impact) / yr))) {
        if (labelAt(a.name, sx(a.z), sy(a.impact)) && ++placed >= 8) break; }
    }
    renderLegend();
  }

  function renderLegend() {
    const lg = document.getElementById("legend"); lg.replaceChildren();
    const gradient = (lo, hi) => { const k = el("span", { class: "key" }); k.appendChild(el("span", {}, lo));
      const g = el("span", { class: "gradient" });
      g.style.background = `linear-gradient(90deg, ${cssVar("--unfav")}, ${cssVar("--neutral")}, ${cssVar("--fav")})`;
      k.appendChild(g); k.appendChild(el("span", {}, hi)); lg.appendChild(k); };
    if (state.colorBy === "lines") {
      gradient("Missed most of his lines", state.view === "season" ? "Beat most  (lines beaten minus missed, per game)"
                                                             : "Beat most  (lines beaten minus missed)");
      if (state.view === "season" && state.selected != null) lg.appendChild(el("span", {}, "Rings = his individual games"));
      const k = el("span", { class: "key" }), d = el("span", { class: "dot" }); d.style.background = cssVar("--unlabeled");
      k.appendChild(d); k.appendChild(el("span", {}, "No lines")); lg.appendChild(k);
      return;
    }
    if (state.view === "season") gradient("Mostly unfavorable", "Mostly favorable  (favorable share minus unfavorable share)");
    const items = state.view === "season" && state.selected == null ? [] : [[1], [2], [0], [-1]];
    if (state.view === "season" && state.selected != null) lg.appendChild(el("span", {}, "Rings = his individual games (dashed = news week):"));
    for (const [l] of items) { const k = el("span", { class: "key" }); const d = el("span", { class: "dot" });
      d.style.background = labelColor(l); k.appendChild(d); k.appendChild(el("span", {}, LABEL_NAMES[l])); lg.appendChild(k); }
  }

  // ---------- interaction: hover, click, zoom, pan
  function nearest(px, py) { let best = null, bd = 24 * 24;     // 24px hit radius
    for (const p of state.points) { const d = (p.x - px) ** 2 + (p.y - py) ** 2; if (d < bd) { bd = d; best = p; } } return best; }
  function showTip(p, px, py) {
    tip.replaceChildren();
    const row = (k, v) => { const r = el("div", { class: "row" }); r.appendChild(el("span", {}, k)); r.appendChild(el("span", {}, v)); tip.appendChild(r); };
    if (p.kind === "avg") { const a = p.d;
      tip.appendChild(el("div", { class: "name" }, a.name)); tip.appendChild(el("div", { class: "meta" }, `${a.pos} · ${a.team} · ${a.games} games`));
      row("Avg PPR points", fmtPlain(a.ppr)); row("Fantasy surprise", fmt(a.z)); row("Winning impact", fmt(a.impact));
      row("Favorable", pct(a.fav)); row("Unfavorable", pct(a.unf)); row("Lines beaten", pct(a.beatShare));
    } else { const g = p.d;
      tip.appendChild(el("div", { class: "name" }, PLAYERS[g.pid][0]));
      tip.appendChild(el("div", { class: "meta" }, `Week ${g.week} · ${g.team} vs ${g.opp}`));
      row("PPR points", fmtPlain(g.ppr)); row("Expected", fmtPlain(g.exp)); row("Fantasy surprise", fmt(g.z));
      row("Winning impact", fmt(g.impact)); row("Reaction", LABEL_NAMES[g.label]);
      if (g.props) { row("Lines beaten", `${g.beat} of ${g.nLines}`);
        const big = g.props.find(q => q[4]); if (big) row("Biggest swing", `${MARKETS[big[0]][1]} ${big[2] > big[1] ? "over" : "under"}`); }
      if (g.wl) row("Result", `${g.wl} ${g.ts}\u2013${g.os}`);
      const tags = newsTags(g); if (tags.length) row("This week", tags.map(t => t[0]).join(", ")); }
    tip.style.left = "0px"; tip.style.display = "block";     // measure at full width, then place it
    const tw = tip.offsetWidth, th = tip.offsetHeight;
    const left = Math.max(4, Math.min(px + 14, W - tw - 4));
    const top = py - th - 10 >= 4 ? py - th - 10 : Math.max(4, Math.min(py + 16, H - th - 4));   // above, else below
    // offsets: on phones the zoom buttons sit above the canvas, inside the same box as the tooltip
    tip.style.left = canvas.offsetLeft + left + "px"; tip.style.top = canvas.offsetTop + top + "px";
  }
  // Mouse and pen: drag to pan, hover for details. Touch is handled separately below, so one finger
  // can still scroll the page past the chart.
  let drag = null;
  canvas.addEventListener("pointerdown", e => { if (e.pointerType === "touch") return;
    drag = { x: e.offsetX, y: e.offsetY, d: JSON.parse(JSON.stringify(state.domain)), moved: false };
    canvas.setPointerCapture(e.pointerId); });
  canvas.addEventListener("pointermove", e => {
    if (e.pointerType === "touch") return;
    if (drag) { const dx = e.offsetX - drag.x, dy = e.offsetY - drag.y;
      if (Math.abs(dx) + Math.abs(dy) > 3) { drag.moved = true; canvas.classList.add("dragging"); tip.style.display = "none";
        const ux = (drag.d.x[1] - drag.d.x[0]) / plotW(), uy = (drag.d.y[1] - drag.d.y[0]) / plotH();
        state.domain = clampDomain({ x: drag.d.x.map(v => v - dx * ux), y: drag.d.y.map(v => v + dy * uy) }); state.autoZoomed = false; draw(); }
      return; }
    const p = nearest(e.offsetX, e.offsetY); p ? showTip(p, e.offsetX, e.offsetY) : (tip.style.display = "none");
  });
  canvas.addEventListener("pointerup", e => { if (e.pointerType === "touch") return;
    const wasDrag = drag && drag.moved; drag = null; canvas.classList.remove("dragging");
    if (!wasDrag) { const p = nearest(e.offsetX, e.offsetY);
      if (p) select(p.d.pid, false, p.kind === "game" ? p.d.week : null);
      else deselect(); } });        // clicking empty space clears the selection
  canvas.addEventListener("pointerleave", e => { if (e.pointerType !== "touch") tip.style.display = "none"; });

  // Touch: tap a dot to select it (and see its details), tap empty space to clear. One finger
  // scrolls the page as usual; two fingers pinch to zoom and drag to pan.
  let touch = null;
  const tpos = t => { const r = canvas.getBoundingClientRect(); return { x: t.clientX - r.left, y: t.clientY - r.top }; };
  const stop = e => { if (e.cancelable) e.preventDefault(); };
  function pinchStart(e) { const a = tpos(e.touches[0]), b = tpos(e.touches[1]);
    touch = { pinch: true, mid: { x: (a.x + b.x) / 2, y: (a.y + b.y) / 2 }, dist: Math.hypot(a.x - b.x, a.y - b.y) || 1,
              d: JSON.parse(JSON.stringify(state.domain)) }; }
  canvas.addEventListener("touchstart", e => {
    tip.style.display = "none";
    if (e.touches.length === 1 && !(touch && touch.pinch)) { const p = tpos(e.touches[0]); touch = { tap: true, x: p.x, y: p.y }; }
    else if (e.touches.length === 2) { stop(e); pinchStart(e); }
  }, { passive: false });
  canvas.addEventListener("touchmove", e => {
    if (!touch) return;
    if (touch.pinch) { stop(e);
      if (e.touches.length !== 2) return;
      const a = tpos(e.touches[0]), b = tpos(e.touches[1]), d0 = touch.d;
      const mid = { x: (a.x + b.x) / 2, y: (a.y + b.y) / 2 }, f = touch.dist / (Math.hypot(a.x - b.x, a.y - b.y) || 1);
      const w = (d0.x[1] - d0.x[0]) * f, h = (d0.y[1] - d0.y[0]) * f;
      // the spot that started between the fingers stays between them as they move and spread
      const cx = d0.x[0] + (touch.mid.x - M.l) / plotW() * (d0.x[1] - d0.x[0]);
      const cy = d0.y[0] + (M.t + plotH() - touch.mid.y) / plotH() * (d0.y[1] - d0.y[0]);
      const x0 = cx - (mid.x - M.l) / plotW() * w, y0 = cy - (M.t + plotH() - mid.y) / plotH() * h;
      state.domain = clampDomain({ x: [x0, x0 + w], y: [y0, y0 + h] }); state.autoZoomed = false; draw();
    } else if (touch.tap) { const p = tpos(e.touches[0]);
      if (Math.hypot(p.x - touch.x, p.y - touch.y) > 10) touch.tap = false; }    // a scroll, not a tap
  }, { passive: false });
  canvas.addEventListener("touchend", e => {
    if (!touch || e.touches.length) return;
    if (touch.tap) { const p = nearest(touch.x, touch.y);
      if (p) { select(p.d.pid, false, p.kind === "game" ? p.d.week : null); showTip(p, p.x, p.y); }
      else deselect(); }
    touch = null;
  });
  canvas.addEventListener("touchcancel", () => { touch = null; });
  canvas.addEventListener("dblclick", () => { state.domain = null; draw(); });
  function zoomAt(px, py, f) { const cx = ix(px), cy = iy(py); state.autoZoomed = false;
    state.domain = clampDomain({ x: state.domain.x.map(v => cx + (v - cx) * f), y: state.domain.y.map(v => cy + (v - cy) * f) }); draw(); }
  // Two-finger scroll / mouse wheel and trackpad pinch both zoom. Each step is capped, so fast
  // trackpad gestures don't jump; a pinch sends small steps (with ctrlKey) so it gets more per step.
  let zoomSpeed = 1;
  try { zoomSpeed = +localStorage.getItem("explorerZoomSpeed") || 1; } catch (err) {}
  const speedSel = document.getElementById("zoomSpeed"); speedSel.value = String(zoomSpeed);
  speedSel.addEventListener("change", () => { zoomSpeed = +speedSel.value;
    try { localStorage.setItem("explorerZoomSpeed", speedSel.value); } catch (err) {} });
  canvas.addEventListener("wheel", e => {
    e.preventDefault();
    const unit = e.deltaMode === 1 ? 33 : e.deltaMode === 2 ? H : 1;
    const dy = Math.max(-50, Math.min(50, e.deltaY * unit));
    const k = (e.ctrlKey ? 0.01 : 0.002) * zoomSpeed;
    zoomAt(e.offsetX, e.offsetY, Math.exp(dy * k)); }, { passive: false });
  const centerZoom = f => zoomAt(M.l + plotW() / 2, M.t + plotH() / 2, f);
  document.getElementById("zoomIn").addEventListener("click", () => centerZoom(1 / 1.3));
  document.getElementById("zoomOut").addEventListener("click", () => centerZoom(1.3));
  document.getElementById("zoomReset").addEventListener("click", () => { state.domain = null; draw(); });

  function select(pid, center, week = null) {
    const a = seasonData(state.season).byPid.get(pid);
    if (pid !== state.selected || week != null) {    // open the clicked game, else his latest game
      state.openWeek = week != null ? week : (a && a.rows.length ? a.rows[a.rows.length - 1].week : null); }
    state.selected = pid;
    if (center && a) {       // zoom so the season average and every one of his games are in view
      const full = fitDomain(), pts = a.rows.filter(r => r.z != null && r.impact != null);
      const xs = [a.z, ...pts.map(r => r.z)], ys = [a.impact, ...pts.map(r => r.impact)];
      const span = (lo, hi, fl) => { const minW = (fl[1] - fl[0]) * 0.35, mid = (lo + hi) / 2, w = Math.max((hi - lo) * 1.25, minW);
        return [mid - w / 2, mid + w / 2]; };
      state.domain = { x: span(Math.min(...xs), Math.max(...xs), full.x), y: span(Math.min(...ys), Math.max(...ys), full.y) };
      state.autoZoomed = true; }
    draw(); renderPanel(); renderTable();
  }

  // ---------- side panel: the selected player's games, each with an expandable detail
  const chip = (text, cls) => el("span", { class: "chip " + cls }, text);
  const compact = n => { if (n == null) return ""; const a = Math.abs(n);
    return a >= 1e6 ? (n / 1e6).toFixed(1).replace(/\.0$/, "") + "M" : a >= 1e3 ? (n / 1e3).toFixed(1).replace(/\.0$/, "") + "K" : String(n); };
  const lineTxt = v => Number.isInteger(v) ? String(v) : v.toFixed(1);
  const sec = (box, text) => box.appendChild(el("div", { class: "sec" }, text));

  // ---------- every comment and Short that named a player (named/<player_id>.js, loaded on first use)
  const NAMED_SOURCES = DATA.namedSources || [], NAMED_PAGE = 100;
  const namedData = new Map(), namedWaiting = new Map();
  window.NAMED = (pid, d) => { namedData.set(pid, d); const w = namedWaiting.get(pid) || []; namedWaiting.delete(pid); w.forEach(f => f(d)); };
  function loadNamed(pid, done) {
    if (namedData.has(pid)) return done(namedData.get(pid));
    if (namedWaiting.has(pid)) { namedWaiting.get(pid).push(done); return; }
    namedWaiting.set(pid, [done]);
    const s = el("script", { src: `${DATA.namedDir}/${encodeURIComponent(pid)}.js?v=${DATA.build}` });
    s.onerror = () => { const w = namedWaiting.get(pid) || []; namedWaiting.delete(pid); s.remove(); w.forEach(f => f(null)); };
    document.head.appendChild(s);
  }
  const TONE_FILTERS = [["all", "All"], ["1", "\u25b2 Positive"], ["-1", "\u25bc Critical"], ["0", "No clear tone"]];
  function namedList(g, wrap, st) {
    wrap.replaceChildren(el("div", { class: "small" }, "Loading the list\u2026"));
    loadNamed(PLAYERS[g.pid][5], d => {
      wrap.replaceChildren();
      const items = d && d[g.gi];
      if (!items) {
        wrap.appendChild(el("div", { class: "small" }, `Couldn't load the list (${DATA.namedDir}/${PLAYERS[g.pid][5]}.js). ` +
          "Opened from your disk? Keep the named folder next to the page."));
        return;
      }
      const counts = { all: items.length, "1": 0, "-1": 0, "0": 0 };
      items.forEach(it => counts[String(it[1])]++);
      const seg = el("div", { class: "seg named-filter", role: "group", "aria-label": "Show by tone" });
      for (const [k, label] of TONE_FILTERS) {
        const b = el("button", { type: "button", "aria-pressed": String(st.filter === k) }, `${label} (${counts[k]})`);
        b.addEventListener("click", e => { e.stopPropagation(); st.filter = k; st.shown = NAMED_PAGE; namedList(g, wrap, st); });
        seg.appendChild(b);
      }
      wrap.appendChild(seg);
      const threads = (g.meta && g.meta[4]) || [];
      const list = st.filter === "all" ? items : items.filter(it => String(it[1]) === st.filter);
      for (const [si, tone, ts, id, ti, eng] of list.slice(0, st.shown)) {
        const src = NAMED_SOURCES[si] || "", yt = src.startsWith("YouTube");
        const it = el("div", { class: "ev nm" });
        it.appendChild(chip(tone > 0 ? "\u25b2 Positive" : tone < 0 ? "\u25bc Critical" : "No clear tone", tone > 0 ? "good" : tone < 0 ? "bad" : "flat"));
        it.appendChild(el("span", { class: "src" }, [src, eng != null ? compact(eng) + (yt ? " views" : " points") : "",
          ts != null ? "tone " + fmt(ts / 100) : ""].filter(Boolean).join(" \u00b7 ")));
        const tid = typeof ti === "string" ? ti : (threads[ti] || [])[1];
        const url = yt ? `https://www.youtube.com/shorts/${id}`
                       : tid ? `https://www.reddit.com/r/${src.slice(2)}/comments/${tid}/_/${id}/` : null;
        if (url) it.appendChild(el("a", { href: url, target: "_blank", rel: "noopener noreferrer" }, yt ? "Open the Short" : "Open the comment"));
        wrap.appendChild(it);
      }
      const actions = el("div", { class: "named-actions" });
      if (list.length > st.shown) {
        const more = el("button", { type: "button" }, `Show ${Math.min(NAMED_PAGE, list.length - st.shown)} more (${list.length - st.shown} left)`);
        more.addEventListener("click", e => { e.stopPropagation(); st.shown += NAMED_PAGE; namedList(g, wrap, st); });
        actions.appendChild(more);
      }
      const hide = el("button", { type: "button" }, "Hide the list");
      hide.addEventListener("click", e => { e.stopPropagation(); state.named = null; renderPanel(); });
      actions.appendChild(hide);
      wrap.appendChild(actions);
      const counted = g.tone ? g.tone[0] : null;
      wrap.appendChild(el("div", { class: "small" },
        `Every Reddit post-game comment and YouTube Short (within ${DATA.ytDays} days) that named him: Reddit first, most points first, then Shorts, most views first. ` +
        "Tone is the comment's or title's score toward him, from \u22121 to +1; " +
        `\u00b1${DATA.commentCut} or beyond counts as positive or critical, anything in between has no clear tone. ` +
        (counted != null && counted !== items.length
          ? `The label counted ${counted} of these ${items.length}: a game's Reddit comments are left out of its label when one of its post-game threads was missing or nearly empty.`
          : "")));
    });
  }

  function gameDetail(g) {
    const box = el("div", { class: "detail-box" });
    const P = PLAYERS[g.pid];
    box.appendChild(el("div", { class: "result-head" }, g.wl
      ? `Week ${g.week}: ${g.team} ${g.ts}, ${g.opp} ${g.os} \u2014 ${g.wl === "W" ? "won" : g.wl === "L" ? "lost" : "tied"}`
      : `Week ${g.week}: ${g.team} vs ${g.opp}`));
    // 1. news that week, highlighted
    if (g.news) {
      sec(box, "News this week");
      const nb = el("div", { class: "news-box" }), n = g.news;
      const line = (label, text) => { const d = el("div"); d.appendChild(el("b", {}, label + ": ")); d.appendChild(document.createTextNode(text)); nb.appendChild(d); };
      if (n.inj) line("Injury report", n.inj);
      if (n.hurt) line("Hurt during the game", n.hurt);
      if (n.trade) line("Trade", n.trade);
      if (n.newteam) line("New team", `first games with ${g.team} after playing for ${n.newteam} this season`);
      if (n.ret) line("Returning", `missed week ${n.ret}`);
      if (n.snap) line("Snap limit", `played ${Math.round(n.snap[0] * 100)}% of snaps vs his usual ${Math.round(n.snap[1] * 100)}%`);
      if (n.offpre) line("Off-field", "his Wikipedia views jumped in the days before the game (possible off-field story)");
      if (n.offpost) line("Off-field", "over a quarter of posts about him used off-field words (contract, arrest, holdout, ...)");
      box.appendChild(nb);
      box.appendChild(el("div", { class: "small" }, "News weeks are left out of the Q4 spike test, since the news, not the game, may explain the reaction."));
    }
    // 2. clutch and key plays, with the play-by-play description
    if (g.keys) {
      sec(box, "Key plays");
      for (const [kind, q, time, desc, wpa] of g.keys) {
        const it = el("div", { class: "play" });
        const gw = kind.startsWith("Game-winning") || kind.startsWith("On the game-winning");
        const cls = gw || kind === "Biggest play" ? "good" : kind.includes("not charged") ? "flat" : "bad";
        it.appendChild(chip((gw ? "\u2605 " : "") + kind, cls));
        it.appendChild(el("span", { class: "when" }, `${q === 5 ? "OT" : q ? "Q" + q : ""} ${time}${wpa != null ? " \u00b7 win prob " + (wpa > 0 ? "+" : "") + Math.round(wpa * 100) + " pts" : ""}`));
        it.appendChild(el("div", { class: "desc" }, desc));
        box.appendChild(it);
      }
      box.appendChild(el("div", { class: "small" }, "Clutch = last 5 minutes of the 4th quarter or overtime, one-score game. The impact model gets game-winning TDs, game-winning drives and clutch drops as their own inputs, so it learns how much extra they're worth."));
    }
    // 3. game lines: spread and total (real closing lines from nflverse)
    sec(box, "Game lines");
    const [spread, margin, total, points] = g.gl || [];
    const kv = el("div", { class: "kv" });
    const kvRow = (k, v, c) => { kv.appendChild(el("span", { class: "k" }, k)); kv.appendChild(el("span", {}, v)); kv.appendChild(c || el("span")); };
    if (spread != null && margin != null) {
      const sp = spread > 0 ? `${g.team} −${lineTxt(spread)}` : spread < 0 ? `${g.team} +${lineTxt(-spread)}` : `${g.team} pick'em`;
      const res = margin > 0 ? `won by ${margin}` : margin < 0 ? `lost by ${-margin}` : "tied";
      const ats = margin - spread;
      kvRow("Spread", `${sp} · ${res}`, chip(ats > 0 ? "Covered" : ats < 0 ? "Didn't cover" : "Push", ats > 0 ? "good" : ats < 0 ? "bad" : "flat"));
    }
    if (total != null && points != null)
      kvRow("Total", `O/U ${lineTxt(total)} · ${points} points scored`,
            chip(points > total ? "▲ Over" : points < total ? "▼ Under" : "Push", "flat"));
    if (!kv.children.length) kvRow("", "No closing lines for this game.");
    box.appendChild(kv);

    // 2. his player lines, biggest swing highlighted
    sec(box, "His lines");
    if (!g.props) {
      box.appendChild(el("div", { class: "small" }, "No lines: fewer than 3 earlier games, or too little volume for a book to post one."));
    } else {
      const t = el("table", { class: "lines-table" }), hr = el("tr");
      [["Stat", "l"], ["Line"], ["Actual"], ["Result", "l"]].forEach(([h, c]) => hr.appendChild(el("th", c ? { class: c } : {}, h)));
      const th = el("thead"); th.appendChild(hr); t.appendChild(th);
      const tb = el("tbody");
      for (const [mi, line, actual, beat, big, book] of g.props) {
        const [key, name, lower] = MARKETS[mi], tr = el("tr");
        if (big) tr.className = "biggest" + (beat < 0 ? " miss" : "");
        const stat = el("td", { class: "l" }, name + (book ? " †" : ""));
        if (big) stat.appendChild(el("span", { class: "tag" }, "Biggest swing"));
        tr.appendChild(stat);
        let res;
        if (key === "anytime_td") {
          tr.appendChild(el("td", {}, "Yes/No")); tr.appendChild(el("td", {}, actual > 0 ? "Yes" : "No"));
          res = chip(actual > 0 ? "▲ Scored" : "▼ No TD", actual > 0 ? "good" : "bad");
        } else {
          tr.appendChild(el("td", {}, lineTxt(line))); tr.appendChild(el("td", {}, lineTxt(actual)));
          const word = actual > line ? "▲ Over" : actual < line ? "▼ Under" : "Push";
          res = chip(word + (lower && actual !== line ? (actual > line ? " (bad)" : " (good)") : ""), beat > 0 ? "good" : beat < 0 ? "bad" : "flat");
        }
        const rc = el("td", { class: "l" }); rc.appendChild(res); tr.appendChild(rc); tb.appendChild(tr);
      }
      t.appendChild(tb); box.appendChild(t);
      box.appendChild(el("div", { class: "small" }, (DATA.sportsbookLines ? "† = sportsbook line; the rest are " : "Lines are ") +
        "pre-game estimates from his previous 6 games (rounded to .5), not sportsbook lines. " +
        `He beat ${g.beat} of ${g.nLines}. Biggest swing = furthest from its line, in that stat's usual spread. ` +
        (P[1] === "QB" ? "Turnovers count the other way (under is good); an interception that bounced off a receiver's hands goes on the receiver, not him."
                       : "Turnovers (fumbles lost, interceptions off his hands) only show up as a line in games where he had one, so they count against him without padding his record.")));
    }

    // 3. why the reaction label came out the way it did
    const [items, crit, pos, spike] = g.tone || [];
    const toned = (crit || 0) + (pos || 0), m = DATA.toneMargin;
    const thr = Math.exp(DATA.spikeThreshold), mult = spike == null ? null : Math.exp(spike);
    sec(box, `Reaction: ${LABEL_NAMES[g.label]}`);
    const facts = [];
    if (mult != null) facts.push(`Attention was ${mult.toFixed(1)}× his previous games (a reaction needs ${thr.toFixed(1)}×).`);
    if (items) facts.push(`${items} posts and Shorts named him: ${crit || 0} read as critical of him, ${pos || 0} as positive.`);
    if (g.label === -1) facts.push(mult == null ? "No attention data for this game." : mult < thr ? "" :
      toned < DATA.minToned ? `Too few posts with a clear tone (under ${DATA.minToned}) to judge the tone.`
                            : `Tone was mixed (net between −${m} and +${m}), so no label.`);
    if (g.label === 1 || g.label === 2) facts.push(`Net tone ${fmt((pos - crit) / toned)} (positive minus critical, out of the ${toned} with a clear tone) → ${LABEL_NAMES[g.label].toLowerCase()}.`);
    for (const f of facts.filter(Boolean)) box.appendChild(el("div", { style: "font-size:12px;margin:2px 0" }, f));
    if (g.ev) {
      sec(box, "Posts and videos behind it");
      for (const [si, text, url, eng, isViews, push] of g.ev) {
        const it = el("div", { class: "ev" });
        it.appendChild(chip(push > 0 ? "▲ Positive" : push < 0 ? "▼ Critical" : "Off-field", push > 0 ? "good" : push < 0 ? "bad" : "flat"));
        it.appendChild(el("span", { class: "src" }, `${SOURCES[si]}${eng != null ? " · " + compact(eng) + (isViews ? " views" : " points") : ""}`));
        const tx = el("div", { class: "txt" });
        const linkText = text || (SOURCES[si].startsWith("YouTube") ? "Open the Short on YouTube" : "Open the comment on Reddit");
        if (url) { const a = el("a", { href: url, target: "_blank", rel: "noopener noreferrer" }, linkText); tx.appendChild(a); }
        else tx.textContent = text;
        it.appendChild(tx); box.appendChild(it);
      }
      box.appendChild(el("div", { class: "small" }, "Top 5: items pushing the same way as the label first, then the most seen." +
        (DATA.site ? "" : " Every item is in data/processed/evidence.parquet.")));
    } else if (g.label === 1 || g.label === 2) {
      box.appendChild(el("div", { class: "small" }, "No posts saved for this game yet. They appear here after the Reddit and YouTube collectors run."));
    }
    if (DATA.synthetic && g.ev) box.appendChild(el("div", { class: "small" }, "These are placeholders: the synthetic run has no real posts, so there are no links yet."));

    // 5. every comment and Short that named him, toned or not
    if (g.named) {
      sec(box, `Every time he was named (${g.named})`);
      const wrap = el("div"), key = `${g.pid}|${state.season}|${g.week}`;
      if (state.named && state.named.key === key) namedList(g, wrap, state.named);
      else {
        const b = el("button", { type: "button" }, `Show all ${g.named} comments and Shorts`);
        b.addEventListener("click", e => { e.stopPropagation(); state.named = { key, filter: "all", shown: NAMED_PAGE }; namedList(g, wrap, state.named); });
        wrap.appendChild(b);
        wrap.appendChild(el("div", { class: "small" }, "Toned or not, each marked positive, critical or no clear tone toward him."));
      }
      box.appendChild(wrap);
    }

    // 6. sources: links to the real data behind this game
    sec(box, "Sources");
    const links = el("div", { class: "links" });
    const link = (text, url) => links.appendChild(el("a", { href: url, target: "_blank", rel: "noopener noreferrer" }, text));
    const [gid, pfrGame, espnGame, gameday, threads] = g.meta || [];
    if (pfrGame) link("Box score (Pro Football Reference)", `https://www.pro-football-reference.com/boxscores/${pfrGame}.htm`);
    if (espnGame) { link("Game recap (ESPN)", `https://www.espn.com/nfl/game/_/gameId/${espnGame}`);
                    link("Play-by-play (ESPN)", `https://www.espn.com/nfl/playbyplay/_/gameId/${espnGame}`); }
    if (P[2]) link(`${P[0]} game log ${state.season} (Pro Football Reference)`, `https://www.pro-football-reference.com/players/${P[2][0].toUpperCase()}/${P[2]}/gamelog/${state.season}/`);
    if (P[3]) link(`${P[0]} player page (ESPN)`, `https://www.espn.com/nfl/player/_/id/${P[3]}`);
    if (P[4] && gameday) {
      const d0 = new Date(gameday + "T12:00:00Z"), iso = d => d.toISOString().slice(0, 10);
      const start = new Date(d0.getTime() - 14 * 864e5), end = new Date(d0.getTime() + 7 * 864e5);
      link("Wikipedia pageviews around the game", `https://pageviews.wmcloud.org/?project=en.wikipedia.org&platform=all-access&agent=user&redirects=0&start=${iso(start)}&end=${iso(end)}&pages=${encodeURIComponent(P[4].replace(/ /g, "_"))}`);
    }
    for (const [sub, tid, title] of threads || [])
      link(`r/${sub}: ${title || "post-game thread"}`, `https://www.reddit.com/r/${sub}/comments/${tid}/`);
    box.appendChild(links);
    const missing = [];
    if (!P[4]) missing.push("Wikipedia pageviews");
    if (!(threads && threads.length)) missing.push("Reddit thread");
    if (missing.length) box.appendChild(el("div", { class: "small" }, `${missing.join(" and ")} links appear after those collectors run.`));
    return box;
  }

  function renderPanel() {
    const panel = document.getElementById("panel"); panel.replaceChildren();
    const a = state.selected != null ? seasonData(state.season).byPid.get(state.selected) : null;
    if (!a) { panel.appendChild(el("h2", {}, "Pick a player"));
      panel.appendChild(el("p", { class: "meta" }, "Search above, click a dot, or click a row in the table below. Then click any of his games to see his lines (over/under), the spread and total, and the posts behind the reaction. Click empty space on the chart or press Esc to clear."));
      return; }
    const phead = el("div", { class: "panel-head" }), who = el("div");
    who.appendChild(el("h2", {}, a.name)); who.appendChild(el("div", { class: "meta" }, `${a.pos} · ${a.team} · ${state.season} · ${a.games} games`));
    const close = el("button", { class: "close", "aria-label": "Clear selection" }, "✕ Clear");
    close.addEventListener("click", deselect);
    phead.appendChild(who); phead.appendChild(close); panel.appendChild(phead);
    const stats = el("div", { class: "stats" });
    for (const [l, v] of [["Avg PPR", fmtPlain(a.ppr)], ["Fantasy surprise", fmt(a.z)], ["Winning impact", fmt(a.impact)],
                          ["Favorable", pct(a.fav)], ["Unfavorable", pct(a.unf)], ["Lines beaten", pct(a.beatShare)]]) {
      const s = el("div", { class: "stat" }); s.appendChild(el("div", { class: "l" }, l)); s.appendChild(el("div", { class: "v" }, v)); stats.appendChild(s); }
    panel.appendChild(stats);
    panel.appendChild(el("div", { class: "small", style: "margin:0 0 6px" }, "Click a game to open it."));
    const t = el("table", { class: "games-list" }), head = el("tr");
    const GCOLS = [["Wk"], ["Opp", "l"], ["Result", "l"], ["PPR"], ["Surp."], ["Impact"], ["Lines"], ["Reaction", "l"]];
    GCOLS.forEach(([h, c]) => head.appendChild(el("th", c ? { class: c } : {}, h)));
    const thead = el("thead"); thead.appendChild(head); t.appendChild(thead);
    const tb = el("tbody");
    for (const g of a.rows) {
      const open = g.week === state.openWeek;
      const tr = el("tr", { tabindex: "0", "aria-expanded": String(open) }); if (open) tr.className = "open";
      tr.appendChild(el("td", {}, String(g.week))); tr.appendChild(el("td", { class: "l" }, g.opp));
      const res = el("td", { class: "l" });
      if (g.wl) { res.appendChild(el("span", { class: "wl" }, g.wl + " ")); res.appendChild(document.createTextNode(`${g.ts}\u2013${g.os}`)); }
      else res.textContent = "\u2013";
      tr.appendChild(res);
      [fmtPlain(g.ppr), fmt(g.z), fmt(g.impact), g.props ? `${g.beat}/${g.nLines}` : "\u2013"]
        .forEach(v => tr.appendChild(el("td", {}, v)));
      const td = el("td", { class: "l" }), r = el("span", { class: "react" }), d = el("span", { class: "dot" });
      d.style.background = labelColor(g.label); r.appendChild(d);
      r.appendChild(el("span", { class: "react-txt" }, SHORT_NAMES[g.label]));     // phones show just the dot
      if (g.snap || g.newsFlag) r.appendChild(el("span", {}, "*"));
      td.appendChild(r); tr.appendChild(td);
      const toggle = () => { state.openWeek = open ? null : g.week; renderPanel(); draw(); };
      tr.addEventListener("click", toggle);
      tr.addEventListener("keydown", e => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); toggle(); } });
      tb.appendChild(tr);
      const tags = newsTags(g);
      if (tags.length) {       // highlighted line under the game: injuries, trades, news, clutch moments
        tr.classList.add("has-sub");
        const sr = el("tr", { class: "sub" }), sc = el("td", { colspan: String(GCOLS.length) }), fl = el("div", { class: "flags" });
        for (const [text, cls] of tags) fl.appendChild(el("span", { class: "flag " + cls }, text));
        sc.appendChild(fl); sr.appendChild(sc); sr.addEventListener("click", toggle); tb.appendChild(sr);
      }
      if (open) { const dr = el("tr", { class: "detail" }), dc = el("td", { colspan: String(GCOLS.length) });
        dc.appendChild(gameDetail(g)); dr.appendChild(dc); tb.appendChild(dr); }
    }
    t.appendChild(tb);
    const tx = el("div", { class: "table-x" }); tx.appendChild(t); panel.appendChild(tx);   // scrolls sideways on tiny screens
    const weeks = f => a.rows.filter(f).map(r => r.week).join(", ");
    const notes = ["Lines = lines beaten / lines posted. Red tags = news that week; blue = clutch moments. Reaction \u2013 = not labeled (too few posts or mixed tone)."];
    if (a.rows.some(r => r.snap)) notes.push("* Snap-limited: week " + weeks(r => r.snap));
    if (a.rows.some(r => r.newsFlag)) notes.push("* News week (trade, injury or off-field; left out of Q4): week " + weeks(r => r.newsFlag));
    for (const n of notes) panel.appendChild(el("p", { class: "hint", style: "margin:6px 0 0" }, n));
  }

  // ---------- table view (also the scrollable player list)
  const COLS = [["name", "Player", "l"], ["pos", "Pos", "l"], ["team", "Team", "l"], ["games", "Games"], ["ppr", "Avg PPR"],
                ["z", "Fantasy surprise"], ["impact", "Winning impact"], ["fav", "Favorable"], ["unf", "Unfavorable"],
                ["beatShare", "Lines beaten"]];
  function renderTable() {
    const table = document.getElementById("table"), thead = table.tHead, tbody = table.tBodies[0];
    thead.replaceChildren(); tbody.replaceChildren();
    const head = el("tr");
    for (const [k, label, cls] of COLS) { const th = el("th", cls ? { class: cls } : {}, label + (state.sortKey === k ? (state.sortDir > 0 ? " ↑" : " ↓") : ""));
      th.addEventListener("click", () => { state.sortDir = state.sortKey === k ? -state.sortDir : -1; state.sortKey = k; renderTable(); }); head.appendChild(th); }
    thead.appendChild(head);
    let rows = visibleAverages();
    if (state.filter) rows = seasonData(state.season).avgs.filter(a => a.name.toLowerCase().includes(state.filter));
    rows = [...rows].sort((p, q) => { const a = p[state.sortKey], b = q[state.sortKey];
      if (typeof a === "string") return state.sortDir * a.localeCompare(b); return state.sortDir * ((a ?? -Infinity) - (b ?? -Infinity)); });
    document.getElementById("tableCaption").textContent = `${rows.length} player${rows.length === 1 ? "" : "s"} in ${state.season}` + (state.filter ? ` matching "${search.value}"` : "") + ". Click a column to sort, a row to select.";
    const fmts = { name: v => v, pos: v => v, team: v => v, games: v => String(v), ppr: v => fmtPlain(v), z: v => fmt(v), impact: v => fmt(v), fav: pct, unf: pct, beatShare: pct };
    for (const a of rows.slice(0, 1000)) { const tr = el("tr", { tabindex: "0" });
      if (a.pid === state.selected) tr.className = "selected";
      for (const [k, , cls] of COLS) tr.appendChild(el("td", cls ? { class: cls } : {}, fmts[k](a[k])));
      tr.addEventListener("click", () => { select(a.pid, true); showChart(); });
      tr.addEventListener("keydown", e => { if (e.key === "Enter") { select(a.pid, true); showChart(); } });
      tbody.appendChild(tr); }
  }
  // One-column layout (phones, narrow windows): the chart and his games are above the table, so
  // scroll up to them after picking a row, or the click looks like it did nothing.
  const oneColumn = window.matchMedia("(max-width: 1100px)");
  function showChart() { if (oneColumn.matches) document.querySelector(".layout").scrollIntoView({ behavior: "smooth", block: "start" }); }

  function refresh(refit) {
    const names = document.getElementById("names"); names.replaceChildren();
    seasonData(state.season).avgs.map(a => a.name).sort().forEach(n => names.appendChild(el("option", { value: n })));
    if (state.selected != null && !seasonData(state.season).byPid.has(state.selected)) state.selected = null;
    if (refit) { state.domain = null; state.autoZoomed = false; }
    updateFilterUI(); draw(); renderPanel(); renderTable();
  }
  window.addEventListener("resize", resize);
  if (window.ResizeObserver) new ResizeObserver(() => resize()).observe(canvas);   // rotation, scrollbars, layout changes
  window.matchMedia("(prefers-color-scheme: dark)").addEventListener("change", draw);
  refresh(true); resize();
})();
</script>
</body>
</html>
"""

if __name__ == "__main__":
    path = build(site="--site" in sys.argv, keep_text="--keep-text" in sys.argv)
    if "--no-open" not in sys.argv:
        webbrowser.open(path.resolve().as_uri())
