"""Attention spikes, tone and the three-class perception label.

Inputs (written by the collectors into data/perception/):
  wiki_daily.parquet       player_id, date, views (plus wiki_redirect_daily.parquet if present:
                           views of pages that redirect to his article, see wiki_views)
  reddit_mentions.parquet  player_id, game_id, subreddit, mentions, critical, positive, offfield
  youtube_videos.parquet   player_id, video_id, published_at, critical, positive, offfield, ...

Per player-game we compute
  wiki_spike      log((mean daily views, 3 days from game day + 1) / (same, mean over his previous 4 games + 1))
  reddit_spike    log((post-game mentions + 1) / (mean over his previous 4 games + 1)); missing
                  when the r/nfl thread or his team's thread is missing or nearly empty
  yt_spike        log((Shorts naming him, 7 days from game day + 1) / (mean over previous 4 games + 1))
                  (wiki_spike and yt_spike are missing when their window wasn't over yet when the
                  data were collected, e.g. the last week before the cutoff: a half-counted window
                  would look like a quiet game)
  spike           mean of the available spikes
  net_tone        (positive - critical) / (positive + critical), over the Reddit comments and
                  YouTube titles about him with a clear tone toward him (src/football_tone.py:
                  VADER + football rules, scored on his part of the comment, cut at +/-0.3)
  own_sub_* / rnfl_*  the Reddit counts and spike split by audience (his team's subreddit vs.
                  r/nfl), for analysis.audience_split; the label itself uses the totals
  n_betting*, betting_share  comments + titles naming him that use betting terms (and how many
                  of those are critical / positive toward him), for analysis.betting_talk only
and the label: 0 none (spike below 1.5x), 1 favorable (net tone > +0.2),
2 unfavorable (net tone < -0.2). Fewer than 3 toned items, or mixed tone -> no label (dropped).
Every spike compares a game with his own previous games, so a normal game day is not a spike
(the first version compared with the 14 days before, which flagged 72% of games).
Performance stats never enter the label.

`synthetic_perception` fabricates these columns so the pipeline can be tested before any data is
collected. Its numbers mean nothing; never report results from it.
"""
import numpy as np
import pandas as pd

import config


def _load(name):
    path = config.PERCEPTION_DIR / f"{name}.parquet"
    return pd.read_parquet(path) if path.exists() else None


def wiki_views():
    """Daily views per player: his article plus every page that redirects to it (old titles of
    renamed articles, nicknames), once `collect_data.py wikipedia-update` has saved
    wiki_redirect_daily.parquet. The pageviews API counts each exact title separately, so
    without this a renamed article (James Cook, Nyheim Hines, ...) loses its views before the
    rename. Redirect days after his article's last saved day are dropped, so a half-finished
    update can't leave days with only redirect traffic."""
    wiki, red = _load("wiki_daily"), _load("wiki_redirect_daily")
    if wiki is None or red is None or not len(red):
        return wiki
    wiki = wiki.assign(date=pd.to_datetime(wiki["date"]))
    red = red.assign(date=pd.to_datetime(red["date"]))
    last = wiki.groupby("player_id")["date"].max()
    red = red[red["date"] <= red["player_id"].map(last)]
    both = pd.concat([wiki[["player_id", "date", "views"]], red[["player_id", "date", "views"]]])
    return both.groupby(["player_id", "date"], as_index=False)["views"].sum()


def _wiki_features(pg, wiki):
    """pg must be sorted by player and date (add_perception does this). A game whose 3-day
    window runs past the last saved day gets no Wikipedia spike."""
    out = pd.DataFrame(index=pg.index, columns=["wiki_spike", "wiki_pregame_spike",
                                                "log_baseline_views"], dtype=float)
    window = pd.Series(np.nan, index=pg.index)
    wiki = wiki.assign(date=pd.to_datetime(wiki["date"]))
    last, cut = wiki["date"].max(), 0
    series = {pid: g.set_index("date")["views"].sort_index() for pid, g in wiki.groupby("player_id")}
    for idx, pid, day in zip(pg.index, pg["player_id"], pg["game_date"]):
        s = series.get(pid)
        if s is None or pd.isna(day):
            continue
        win = s[day: day + pd.Timedelta(days=config.WIKI_WINDOW_DAYS - 1)]
        base = s[day - pd.Timedelta(days=config.WIKI_BASELINE_DAYS): day - pd.Timedelta(days=1)]
        pre = s[day - pd.Timedelta(days=3): day - pd.Timedelta(days=1)]
        pre_base = s[day - pd.Timedelta(days=17): day - pd.Timedelta(days=4)]
        if day + pd.Timedelta(days=config.WIKI_WINDOW_DAYS - 1) > last:
            cut += 1                        # window not over when the views were collected
        elif len(win):
            window[idx] = win.mean()
        if len(base):
            out.loc[idx, "log_baseline_views"] = np.log1p(base.median())
        if len(pre) and len(pre_base):
            out.loc[idx, "wiki_pregame_spike"] = np.log((pre.mean() + 1) / (pre_base.median() + 1))
    # every game day gets a bump, so compare with the same window after his previous games
    base = _prev_mean(pg[["player_id"]].assign(w=window), "w")
    out["wiki_spike"] = np.log((window + 1) / (base + 1))
    if cut:
        print(f"  labels: Wikipedia views end {last:%Y-%m-%d}; {cut} player-games whose "
              f"{config.WIKI_WINDOW_DAYS} days aren't all collected get no Wikipedia spike")
    return out


BET_COLS = ("betting", "betting_critical", "betting_positive")


def _prev_mean(pg, col):
    return pg.groupby("player_id")[col].transform(
        lambda s: s.shift(1).rolling(config.BASELINE_GAMES, min_periods=1).mean())


def _reddit_coverage(pg, reddit, threads):
    """True where a player-game's Reddit count can be trusted: the game's r/nfl thread AND his own
    team's post-game thread were there, each with at least REDDIT_MIN_THREAD_COMMENTS comments.
    Otherwise his count is missing, not a quiet game. Examples: r/nfl bot threads posted hours
    early with no comments (2022 week 4), r/buccaneers posting no post-game threads in 2021-22."""
    if threads is None or "n_comments" not in threads or threads["n_comments"].isna().any():
        print("  labels: reddit_threads.parquet has no comment counts yet (run "
              "`python collect_data.py reddit-recount`); counting every collected game")
        return pg["game_id"].isin(set(reddit["game_id"]))
    from src.collect_reddit import TEAM_SUBS
    size = threads.groupby(["game_id", "subreddit"])["n_comments"].sum()
    real = set(size[size >= config.REDDIT_MIN_THREAD_COMMENTS].index)
    ok = [(g, "nfl") in real and (g, TEAM_SUBS.get(t)) in real for g, t in zip(pg["game_id"], pg["team"])]
    return pd.Series(ok, index=pg.index)


def _reddit_features(pg, reddit, threads=None):
    agg = reddit.groupby(["player_id", "game_id"])[["mentions", "critical", "positive",
                                                    "offfield"]].sum().reset_index()
    df = pg[["player_id", "game_id"]].merge(agg, on=["player_id", "game_id"], how="left")
    df.index = pg.index
    in_data = _reddit_coverage(pg, reddit, threads)
    for c in ("mentions", "critical", "positive", "offfield"):
        df[c] = df[c].fillna(0).where(in_data)    # 0 if covered and never named; missing if not covered
    tmp = pg[["player_id"]].assign(m=df["mentions"])
    base = _prev_mean(tmp, "m")
    out = pd.DataFrame({"reddit_mentions": df["mentions"], "reddit_critical": df["critical"],
                        "reddit_positive": df["positive"], "reddit_offfield": df["offfield"],
                        "reddit_spike": np.log((df["mentions"] + 1) / (base + 1))}, index=pg.index)

    # Betting talk (analysis.betting_talk only): comments naming him that use betting terms.
    # Saved since the betting flag was added; older files lack it until `reddit-recount`.
    if "betting" in reddit:
        bet = reddit.groupby(["player_id", "game_id"])[list(BET_COLS)].sum()
        bet = pg[["player_id", "game_id"]].join(bet, on=["player_id", "game_id"])
        for c in BET_COLS:
            out[f"reddit_{c}"] = bet[c].fillna(0).where(in_data)
    else:
        print("  labels: reddit_mentions.parquet has no betting column yet "
              "(run `python collect_data.py reddit-recount`)")

    # The same counts split by audience (for analysis.audience_split; the label uses the totals):
    # own_sub = his own team's subreddit (a team sub only counts its own players, see
    # collect_reddit.game_matchers), rnfl = r/nfl (both teams' fans and neutral fans).
    # Same coverage rule as above, so both audiences cover the same games.
    for aud, rows in (("own_sub", reddit[reddit["subreddit"] != "nfl"]),
                      ("rnfl", reddit[reddit["subreddit"] == "nfl"])):
        cols = ["mentions", "critical", "positive"] + (["betting"] if "betting" in reddit else [])
        a = rows.groupby(["player_id", "game_id"])[cols].sum()
        a = pg[["player_id", "game_id"]].join(a, on=["player_id", "game_id"])
        for c in cols:
            out[f"{aud}_{c}"] = a[c].fillna(0).where(in_data)
        base = _prev_mean(pg[["player_id"]].assign(m=out[f"{aud}_mentions"]), "m")
        out[f"{aud}_spike"] = np.log((out[f"{aud}_mentions"] + 1) / (base + 1))
    return out


def youtube_through(yt):
    """When the YouTube data end: the oldest crawl time in youtube_crawl_log.csv (written by
    `collect_data.py youtube-update`). A channel not in the log counts as ending at its newest
    saved Short (about when it was first crawled, Nov 30 - Dec 4); without a log, the newest
    saved Short overall."""
    published = pd.to_datetime(yt["published_at"], utc=True)
    path = config.PERCEPTION_DIR / "youtube_crawl_log.csv"
    if not path.exists():
        return published.max()
    log = pd.read_csv(path)
    through = pd.to_datetime(log["crawled_at"], utc=True).min()
    unlogged = ~yt["channel_id"].isin(set(log["channel_id"]))
    if unlogged.any():
        print(f"  labels: {yt.loc[unlogged, 'channel_id'].nunique()} YouTube channel(s) never updated; "
              "run `python collect_data.py youtube-update` to finish")
        through = min(through, published[unlogged].max())
    return through


def _youtube_features(pg, yt):
    through = youtube_through(yt).tz_convert(None)       # naive UTC, like `day` below
    yt = yt.assign(day=pd.to_datetime(yt["published_at"], utc=True).dt.tz_localize(None).dt.normalize())
    by_player = {pid: g.sort_values("day") for pid, g in yt.groupby("player_id")}
    cols = ["yt_count", "yt_critical", "yt_positive", "yt_offfield"]
    has_bet = "betting" in yt                    # since the betting flag (`youtube-match`)
    if has_bet:
        cols += ["yt_betting", "yt_betting_critical", "yt_betting_positive"]
    else:
        print("  labels: youtube_videos.parquet has no betting column yet "
              "(run `python collect_data.py youtube-match`)")
    out = pd.DataFrame(0.0, index=pg.index, columns=cols)
    for idx, pid, day in zip(pg.index, pg["player_id"], pg["game_date"]):
        g = by_player.get(pid)
        if g is None or pd.isna(day):
            continue
        w = g[(g["day"] >= day) & (g["day"] < day + pd.Timedelta(days=config.YT_WINDOW_DAYS))]
        vals = [len(w), w["critical"].sum(), w["positive"].sum(), w["offfield"].sum()]
        if has_bet:
            b = w["betting"].astype(bool)
            vals += [b.sum(), (b & w["critical"].astype(bool)).sum(),
                     (b & w["positive"].astype(bool)).sum()]
        out.loc[idx] = vals
    # A window not over when the channels were crawled gets no spike (its titles still count
    # toward tone: a share of critical vs. positive titles isn't biased by a shorter window).
    complete = pg["game_date"] + pd.Timedelta(days=config.YT_WINDOW_DAYS) <= through
    count = out["yt_count"].where(complete)
    base = _prev_mean(pg[["player_id"]].assign(c=count), "c")
    out["yt_spike"] = np.log((count + 1) / (base + 1))
    if not complete.all():
        print(f"  labels: YouTube data end {through:%Y-%m-%d %H:%M} UTC; {(~complete).sum()} player-games "
              f"whose {config.YT_WINDOW_DAYS} days aren't all collected get no YouTube spike")
    return out


def add_perception(pg, synthetic=False, seed=config.RANDOM_SEED):
    """Attach spike/tone columns from collected data (or synthetic test data)."""
    pg = pg.sort_values(["player_id", "season", "week"]).copy()
    if synthetic:
        perc = synthetic_perception(pg, seed)
    else:
        parts = []
        wiki, reddit, yt = wiki_views(), _load("reddit_mentions"), _load("youtube_videos")
        if wiki is None and reddit is None and yt is None:
            raise FileNotFoundError("No perception data in data/perception/. Run the collectors, "
                                    "or use --synthetic to test the pipeline.")
        if wiki is not None:
            parts.append(_wiki_features(pg, wiki))
        if reddit is not None:
            parts.append(_reddit_features(pg, reddit, _load("reddit_threads")))
        if yt is not None:
            parts.append(_youtube_features(pg, yt))
        perc = pd.concat(parts, axis=1)
        # named columns, not a pattern: the per-audience Reddit columns must not be counted twice
        crit = perc.reindex(columns=["reddit_critical", "yt_critical"]).sum(axis=1)
        pos = perc.reindex(columns=["reddit_positive", "yt_positive"]).sum(axis=1)
        off = perc.reindex(columns=["reddit_offfield", "yt_offfield"]).sum(axis=1)
        items = perc.reindex(columns=["reddit_mentions", "yt_count"]).sum(axis=1)
        perc["n_tone_items"] = items                      # comments + titles naming him
        perc["n_critical"], perc["n_positive"] = crit, pos
        perc["n_toned"] = crit + pos                      # ...that use tone words
        perc["net_tone"] = (pos - crit) / perc["n_toned"].replace(0, np.nan)
        perc["critical_share"] = crit / items.replace(0, np.nan)
        perc["positive_share"] = pos / items.replace(0, np.nan)
        perc["offfield_share"] = off / items.replace(0, np.nan)
        # betting talk (analysis only, never the label): comments + titles naming him with
        # betting terms, and how many of those are critical / positive toward him
        if {"reddit_betting", "yt_betting"} & set(perc.columns):
            for c in BET_COLS:
                perc[f"n_{c}"] = perc.reindex(columns=[f"reddit_{c}", f"yt_{c}"]).sum(axis=1, min_count=1)
            perc["betting_share"] = perc["n_betting"] / items.replace(0, np.nan)
    spikes = perc.reindex(columns=["wiki_spike", "reddit_spike", "yt_spike"])
    perc["spike"] = spikes.mean(axis=1, skipna=True)
    return pd.concat([pg, perc], axis=1)


def add_labels(pg):
    pg = pg.copy()
    spike, tone, items = pg["spike"], pg["net_tone"], pg["n_tone_items"]
    label = pd.Series(np.nan, index=pg.index)
    label[spike < config.SPIKE_THRESHOLD] = 0
    reacted = spike >= config.SPIKE_THRESHOLD
    judged = reacted & (pg["n_toned"] >= config.MIN_TONED_ITEMS)
    label[judged & (tone > config.TONE_MARGIN)] = 1
    label[judged & (tone < -config.TONE_MARGIN)] = 2
    if config.MIXED_POLICY == "none":
        label[judged & tone.between(-config.TONE_MARGIN, config.TONE_MARGIN)] = 0
    pg["label"] = label

    # off-field news flags need perception data, so they live here
    pg["offfield_pre"] = (pg.get("wiki_pregame_spike", pd.Series(np.nan, index=pg.index))
                          > config.WIKI_PREGAME_SPIKE).astype(int)
    pg["offfield_post"] = ((pg["offfield_share"] > config.OFFFIELD_SHARE)
                           & (items >= config.MIN_TONE_ITEMS)).astype(int)
    pg["news_flag"] = pg[["news_flag_nfl", "offfield_pre", "offfield_post"]].max(axis=1)
    return pg


def synthetic_perception(pg, seed):
    """FAKE perception data for testing the code path only. Do not interpret results."""
    rng = np.random.default_rng(seed)
    n = len(pg)
    z = pg["surprise_z"].fillna(0).to_numpy()
    imp = pg["impact_z"].fillna(0).to_numpy() if "impact_z" in pg else np.zeros(n)
    star = np.log1p(pg.groupby("player_id")["fantasy_points_ppr"].transform("mean").fillna(0).clip(lower=0)).to_numpy()
    spike = 0.25 * np.abs(z) + 0.1 * (z < 0) * np.abs(z) + rng.normal(0, 0.35, n)
    tone = np.tanh(0.5 * z + 0.15 * imp + rng.normal(0, 0.5, n))
    items = rng.poisson(np.exp(1.5 + 0.6 * star))
    toned = rng.binomial(items, 0.3)
    n_pos = rng.binomial(toned, (1 + tone) / 2)
    n_crit = toned - n_pos
    own_m, own_c, own_p = (rng.binomial(k, 0.68) for k in (items, n_crit, n_pos))   # own team's sub
    bet = rng.binomial(items, 0.04)                                  # betting talk
    bet_c = rng.binomial(bet, 0.35)
    bet_p = rng.binomial(bet - bet_c, 0.3)
    own_b = rng.binomial(bet, 0.4)
    with np.errstate(invalid="ignore", divide="ignore"):
        return pd.DataFrame({
            "own_sub_betting": own_b, "rnfl_betting": bet - own_b,
            "n_betting": bet, "n_betting_critical": bet_c, "n_betting_positive": bet_p,
            "betting_share": np.where(items > 0, bet / np.maximum(items, 1), np.nan),
            "own_sub_mentions": own_m, "own_sub_critical": own_c, "own_sub_positive": own_p,
            "own_sub_spike": spike + rng.normal(0, 0.25, n),
            "rnfl_mentions": items - own_m, "rnfl_critical": n_crit - own_c,
            "rnfl_positive": n_pos - own_p, "rnfl_spike": spike + rng.normal(0, 0.25, n),
            "wiki_spike": spike + rng.normal(0, 0.1, n),
            "reddit_spike": spike + rng.normal(0, 0.2, n),
            "yt_spike": spike + rng.normal(0, 0.3, n),
            "wiki_pregame_spike": rng.normal(0, 0.3, n),
            "log_baseline_views": 6 + star + rng.normal(0, 0.5, n),
            "n_tone_items": items, "n_critical": n_crit, "n_positive": n_pos, "n_toned": toned,
            "net_tone": np.where(toned > 0, (n_pos - n_crit) / np.maximum(toned, 1), np.nan),
            "critical_share": np.where(items > 0, n_crit / np.maximum(items, 1), np.nan),
            "positive_share": np.where(items > 0, n_pos / np.maximum(items, 1), np.nan),
            "offfield_share": rng.beta(1, 12, n),
        }, index=pg.index)


# ------------------------------------------------------------------ evidence behind each label
EVIDENCE_COLS = ["player_id", "game_id", "season", "week", "source", "text", "url", "engagement",
                 "engagement_kind", "critical", "positive", "offfield", "push", "published"]


def build_evidence(pg, synthetic=False, save=True):
    """Every toned YouTube Short and Reddit comment counted toward a player-game's tone.

    One row per (item, player-game). push = positive - critical: +1 pushes toward favorable,
    -1 toward unfavorable, 0 = both or only off-field words. Same windows as the label
    (YouTube: 7 days from game day; Reddit: that game's post-game threads).
    Saves data/processed/evidence.parquet (evidence_SYNTHETIC.parquet for the test run)."""
    if synthetic:
        ev = synthetic_evidence(pg)
    else:
        parts = []
        keys = pg[["player_id", "game_id", "season", "week", "game_date"]]
        yt = _load("youtube_videos")
        if yt is not None and len(yt):
            yt = yt[yt[["critical", "positive", "offfield"]].any(axis=1)].copy()
            yt["published"] = pd.to_datetime(yt["published_at"], utc=True).dt.tz_localize(None)
            m = yt.merge(keys, on="player_id")
            day = m["published"].dt.normalize()
            m = m[(day >= m["game_date"]) & (day < m["game_date"] + pd.Timedelta(days=config.YT_WINDOW_DAYS))]
            parts.append(pd.DataFrame({
                **{k: m[k] for k in ("player_id", "game_id", "season", "week")},
                "source": "YouTube Short", "text": m["title"],
                "url": m.get("url", "https://www.youtube.com/shorts/" + m["video_id"]),
                "engagement": m["views"], "engagement_kind": "views",
                "critical": m["critical"], "positive": m["positive"], "offfield": m["offfield"],
                "published": m["published"]}))
        rc = _load("reddit_comments")
        if rc is not None and len(rc):
            rc = rc[rc[["critical", "positive", "offfield"]].any(axis=1)]   # not betting-only ones
            m = rc.merge(keys.drop(columns="game_date"), on=["player_id", "game_id"])
            parts.append(pd.DataFrame({
                **{k: m[k] for k in ("player_id", "game_id", "season", "week")},
                "source": "r/" + m["subreddit"], "text": m["text"], "url": m["url"],
                "engagement": m["score"], "engagement_kind": "points",
                "critical": m["critical"], "positive": m["positive"], "offfield": m["offfield"],
                "published": pd.to_datetime(m["created_utc"], unit="s")}))
        ev = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=EVIDENCE_COLS)
    if len(ev):
        ev["push"] = ev["positive"].astype(int) - ev["critical"].astype(int)
    ev = ev.reindex(columns=EVIDENCE_COLS)
    if save:
        name = "evidence_SYNTHETIC.parquet" if synthetic else "evidence.parquet"
        ev.to_parquet(config.PROCESSED_DIR / name, index=False)
    return ev


def synthetic_evidence(pg, seed=config.RANDOM_SEED, per_game=5):
    """FAKE placeholder items so the explorer's evidence panel can be tested. No real posts."""
    rng = np.random.default_rng(seed + 1)
    d = pg[pg["n_toned"].fillna(0) > 0]
    crit = (d["n_critical"] / d["n_toned"]).clip(0, 1).to_numpy() * 0.9   # 10% left for off-field
    pos = (d["n_positive"] / d["n_toned"]).clip(0, 1).to_numpy() * 0.9
    n = np.minimum(d["n_toned"].to_numpy().astype(int), per_game)
    rows = np.repeat(np.arange(len(d)), n)
    u = rng.random(len(rows))
    is_crit = u < crit[rows]
    is_pos = ~is_crit & (u < crit[rows] + pos[rows])
    yt = rng.random(len(rows)) < 0.4
    kind = np.where(is_crit, "critical", np.where(is_pos, "positive", "off-field"))
    names = d["player_display_name"].to_numpy()[rows]
    src = np.where(yt, "YouTube Short", "r/nfl")
    return pd.DataFrame({
        "player_id": d["player_id"].to_numpy()[rows], "game_id": d["game_id"].to_numpy()[rows],
        "season": d["season"].to_numpy()[rows], "week": d["week"].to_numpy()[rows],
        "source": src,
        "text": [f"[SYNTHETIC placeholder] {k} {'video title' if y else 'comment'} about {nm}"
                 for k, y, nm in zip(kind, yt, names)],
        "url": None,
        "engagement": np.where(yt, rng.lognormal(10, 1.5, len(rows)), rng.lognormal(2, 1.2, len(rows))).round(),
        "engagement_kind": np.where(yt, "views", "points"),
        "critical": is_crit, "positive": is_pos, "offfield": ~is_crit & ~is_pos,
        "published": pd.NaT})
