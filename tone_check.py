"""Check the comment tone method against your own labels: an accuracy number for the report,
and a list of misreads that shows which rules to fix.

  python tone_check.py make     # picks the 300 rows (and writes them as data/perception/tone_check.xlsx)
  python tone_check.py label    # labeling page in your browser: keys p / c / n / x, saves as you go
  python tone_check.py label --items 34,65,193   # re-check only these rows
  python tone_check.py score    # compares your labels with both tone methods

Labels come from the page (tone_check_labels.csv) or, for anyone with a spreadsheet program, from
the yellow column of the .xlsx; where both have one, the page's wins.

make: a random sample of (Reddit comment, player it names) pairs from 300 random saved threads,
and of (YouTube Short, player) pairs, with equal numbers that the current method calls positive,
critical and neither, so each gets enough rows. score weights the rows back to how common each
group really is. make never overwrites a sheet that exists (--force starts over).

The sheet doesn't show what either method said, so it can't sway the labels. Rows are split into
two random halves: change rules by looking only at half A's misreads (tone_check_misses.csv);
half B stays untouched and gives the honest number for the report. score re-scores every row
with the current src/football_tone.py, so a rule change shows up on the next score (the data
files still need reddit-recount and youtube-match as usual).
"""
import argparse
import json
import math
import re

import numpy as np
import pandas as pd

import config
from collect_data import bystanders_by_game, players_and_rosters
from src import nflverse_data as nd
from src.collect_reddit import comment_tones, game_matchers, thread_comments
from src.collect_youtube import head_coach_names
from src.football_tone import title_tone, tone_for
from src.text_tools import build_matcher, tone

SHEET = config.PERCEPTION_DIR / "tone_check.xlsx"
ITEMS = config.PERCEPTION_DIR / "tone_check_items.parquet"     # the data behind each row
LABELS_CSV = config.PERCEPTION_DIR / "tone_check_labels.csv"   # written by the labeling page
MISSES = config.PERCEPTION_DIR / "tone_check_misses.csv"
RESULTS = config.PERCEPTION_DIR / "tone_check_results.txt"
PER_CLASS = {"reddit": 80, "youtube": 20}     # rows per call of the current method
N_THREADS = 300
SEED = 2026
CLASSES = ["p", "c", "n"]                     # positive, critical, neither (x = not him)
LABEL_SHEET = "Label these"


def _call(critical, positive):
    """p / c / n. A text with both critical and positive keywords counts as neither."""
    return "p" if positive and not critical else "c" if critical and not positive else "n"


# ------------------------------------------------------------------ make
def _reddit_pool(by_game):
    """Every (comment, player) pair in N_THREADS random saved threads, found exactly as
    reddit-recount finds them. Checked against the saved counts in reddit_mentions.parquet."""
    others = bystanders_by_game(config.SEASONS, by_game)
    games = {g["game_id"]: g for g in nd.load_schedules(config.SEASONS).to_dict("records")}
    raw_dir = config.PERCEPTION_DIR / "reddit_raw"
    th = pd.read_parquet(config.PERCEPTION_DIR / "reddit_threads.parquet")
    th = th[th["game_id"].isin(by_game) & th["thread_id"].map(lambda t: (raw_dir / f"{t}.parquet").exists())]
    th = th.sample(N_THREADS, random_state=SEED)
    rows = []
    for gid, d in th.groupby("game_id"):
        subs, opponents, coach_names = game_matchers(games[gid], by_game[gid], others.get(gid))
        for t in d.itertuples():
            if t.subreddit not in subs:
                continue
            found = comment_tones(thread_comments(t.thread_id, offline=True), subs[t.subreddit], coach_names,
                                  context_matcher=subs["nfl"] if t.subreddit in opponents else None,
                                  context_ids=opponents.get(t.subreddit, frozenset()))
            for c, text, spans, pid, crit, pos, _, _ in found:
                rows.append({"source": "reddit", "game_id": gid, "subreddit": t.subreddit,
                             "thread_id": t.thread_id, "comment_id": c.get("id"), "player_id": pid,
                             "body": c["body"], "text": text, "spans": json.dumps([list(s) for s in spans]),
                             "others": json.dumps(coach_names), "critical": bool(crit), "positive": bool(pos)})
    pool = pd.DataFrame(rows)
    saved = pd.read_parquet(config.PERCEPTION_DIR / "reddit_mentions.parquet")
    cols = ["mentions", "critical", "positive"]
    saved = saved[saved["thread_id"].isin(th["thread_id"])].set_index(["thread_id", "player_id"])[cols]
    mine = pool.groupby(["thread_id", "player_id"]).agg(
        mentions=("text", "size"), critical=("critical", "sum"), positive=("positive", "sum"))
    both = saved.merge(mine, how="outer", left_index=True, right_index=True, suffixes=("", "_now")).fillna(0)
    same = (both[cols].to_numpy() == both[[c + "_now" for c in cols]].to_numpy()).all(axis=1)
    print(f"  reddit: {len(th)} threads, {len(pool):,} (comment, player) pairs; {same.mean():.1%} of their "
          "per-player counts match reddit_mentions.parquet")
    return pool


def _sample(pool, n):
    """n random rows per current call, split into halves A and B within each call."""
    out = pd.concat([pool[pool["stratum"] == k].sample(n, random_state=SEED) for k in CLASSES])
    out["half"] = np.where(out.groupby("stratum").cumcount() % 2 == 0, "A", "B")
    return out


def make(force=False):
    if (SHEET.exists() or ITEMS.exists()) and not force:
        raise SystemExit(f"{SHEET} already exists (it may hold your labels). Use --force to start over.")
    if LABELS_CSV.exists():                  # labels for the old rows: kept aside, never deleted
        LABELS_CSV.replace(LABELS_CSV.with_name("tone_check_labels_old.csv"))
    ps, players, by_game = players_and_rosters(config.SEASONS)
    info = ps.sort_values(["season", "week"]).groupby("player_id").last()
    sch = nd.load_schedules(config.SEASONS).set_index("game_id")

    pool = _reddit_pool(by_game)
    pool["stratum"] = [_call(c, p) for c, p in zip(pool["critical"], pool["positive"])]
    rm = pd.read_parquet(config.PERCEPTION_DIR / "reddit_mentions.parquet")
    n_reddit = {"c": rm["critical"].sum(), "p": rm["positive"].sum()}
    n_reddit["n"] = rm["mentions"].sum() - n_reddit["c"] - n_reddit["p"]
    red = _sample(pool, PER_CLASS["reddit"])
    red["N"] = red["stratum"].map(n_reddit)
    team = {(g, p): t for g, d in by_game.items() for p, t in zip(d["player_id"], d["team"])}
    red["player"] = [f"{info.at[p, 'player_display_name']} ({info.at[p, 'position']}, {team[(g, p)]})"
                     for g, p in zip(red["game_id"], red["player_id"])]
    red["where"] = [f"r/{s}" + ("" if s == "nfl" else " (his team's fans)") for s in red["subreddit"]]
    red["context"] = [(lambda g: f"{g.season} week {g.week}: {g.away_team} {int(g.away_score)} @ "
                                 f"{g.home_team} {int(g.home_score)}")(sch.loc[gid]) for gid in red["game_id"]]

    yt = pd.read_parquet(config.PERCEPTION_DIR / "youtube_videos.parquet")
    yt["stratum"] = [_call(c, p) for c, p in zip(yt["critical"], yt["positive"])]
    n_yt = yt["stratum"].value_counts().to_dict()
    yt = _sample(yt, PER_CLASS["youtube"])
    yt["N"] = yt["stratum"].map(n_yt)
    matcher = build_matcher(players, allow_last_name=False)
    found = [matcher.find(t) for t in yt["title"]]
    yt["text"] = [t for t, _ in found]
    yt["spans"] = [json.dumps([list(s) for s in sp]) for _, sp in found]
    yt["others"] = "[]"
    yt["body"] = yt["title"]
    yt["source"] = "youtube"
    channels = pd.read_csv(config.PERCEPTION_DIR / "youtube_channel_candidates.csv").set_index("channel_id")["channel_title"]
    yt["player"] = [f"{info.at[p, 'player_display_name']} ({info.at[p, 'position']})" for p in yt["player_id"]]
    yt["where"] = ["YouTube: " + str(channels.get(c, c)) for c in yt["channel_id"]]
    yt["context"] = [f"Short, {d:%Y-%m-%d}" + ("" if any(s[2] == p for s in sp)
                                                else "; he's named in the description, not the title")
                     for d, p, (_, sp) in zip(yt["published_at"], yt["player_id"], found)]

    keep = ["source", "stratum", "N", "half", "player_id", "player", "where", "context", "body", "text",
            "spans", "others", "game_id", "thread_id", "comment_id", "video_id"]
    items = pd.concat([red, yt], ignore_index=True).reindex(columns=keep)
    items = items.sample(frac=1, random_state=SEED).reset_index(drop=True)
    items.insert(0, "item", range(1, len(items) + 1))
    items.to_parquet(ITEMS, index=False)
    _write_sheet(items)
    print(f"Picked {len(items)} rows (also written as {SHEET.name}). Start labeling:  python tone_check.py label")


def _name_parts(it):
    """The row's comment or title as [(piece, is_his_name)], so his name can be shown in red."""
    body = str(it.body).replace("’", "'").replace("‘", "'").strip()
    names = {it.text[s:e] for s, e, p in json.loads(it.spans) if p == it.player_id}
    if not names:
        return [(body, False)]
    pat = re.compile(r"(?<!\w)(" + "|".join(re.escape(n) for n in sorted(names, key=len, reverse=True)) + r")(?!\w)")
    parts, last = [], 0
    for m in pat.finditer(body):
        if m.start() > last:
            parts.append((body[last:m.start()], False))
        parts.append((m.group(0), True))
        last = m.end()
    if last < len(body):
        parts.append((body[last:], False))
    return parts


# ------------------------------------------------------------------ the spreadsheet


def _height(text, chars_per_line):
    lines = sum(max(1, math.ceil(len(par) / chars_per_line)) for par in str(text).split("\n"))
    return min(409, 13.5 * lines + 4)


HOW_TO = [
    ("title", "Hand-label check of the comment tone method"),
    ("text", "On the 'Label these' sheet, read each comment or title and type one letter in the yellow "
             "column: how does it talk about the player named in that row? His name is in red."),
    ("text", "p = positive about him: praises his play or skill, hypes him, or defends him against critics."),
    ("text", "c = critical of him: blames or mocks him, calls him bad, overrated or washed, or wants him "
             "benched. Sarcasm counts as what it means (\"great job Goff, three picks\" = c)."),
    ("text", "n = neither: no clear tone toward him. Plain facts and stats, questions, injury news and "
             "get-well wishes, comments mostly about someone else that only mention him, and comments that "
             "praise and criticize him about equally."),
    ("text", "x = not him: the name doesn't refer to this player (an everyday word like \"Love all you "
             "guys\", another person with the same name, a coach)."),
    ("text", "Judge only what the text says about him, not whether you agree and not the game result. "
             "Go with your first read; most rows take a few seconds."),
    ("text", "Where: r/nfl is fans of every team; a team subreddit is his own team's fans. YouTube rows: "
             "only the title counts."),
    ("text", "You can stop partway and score what you have: python tone_check.py score. Rows are in random "
             "order, so the first N rows are a fair sample. All 300 take about an hour."),
    ("text", "Don't sort or delete rows: the # column links each row to its data. Save the file (as .xlsx) "
             "before scoring. The Notes column is optional (\"sarcasm\", \"wish\", ...)."),
    ("text", "If you can't tell, use n. A few comments are long: if one is cut off, click its cell to read "
             "it all in the bar at the top."),
    ("blank", ""),
    ("head", ("Label", "Example", "Player", "Why")),
    ("ex", ("c", "Goff isn't elite or even above average. He panics under pressure.", "Jared Goff", "criticizes his play")),
    ("ex", ("p", "He can't be tackled.", "a running back", "praise, even though it says \"can't\"")),
    ("ex", ("p", "...a majority of people thought were washed up (Chris Olave, and Chase Young). Glad to see "
                 "both those guys healthy and impactful.", "Chris Olave", "proves the doubters wrong")),
    ("ex", ("c", "Bench him, he's washed.", "any player", "wants him benched")),
    ("ex", ("n", "Lost for the season with a torn ACL. Brutal.", "any player", "injury news, no judgment of his play")),
    ("ex", ("n", "Is Love actually good or is it the scheme?", "Jordan Love", "a question")),
    ("ex", ("x", "Love all you guys, see you next week", "Jordan Love", "the word isn't about him")),
]


def _write_sheet(items):
    from openpyxl import Workbook
    from openpyxl.cell.cell import ILLEGAL_CHARACTERS_RE
    from openpyxl.cell.rich_text import CellRichText, TextBlock
    from openpyxl.cell.text import InlineFont
    from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
    from openpyxl.worksheet.datavalidation import DataValidation

    base, bold = Font(name="Arial", size=10), Font(name="Arial", size=10, bold=True)
    inline = InlineFont(rFont="Arial", sz=10)
    red = InlineFont(rFont="Arial", sz=10, b=True, color="C00000")
    head_fill, input_fill = PatternFill("solid", fgColor="D9E1F2"), PatternFill("solid", fgColor="FFF2CC")
    wrap_top = Alignment(wrap_text=True, vertical="top")
    line = Border(bottom=Side(style="hair", color="BFBFBF"))

    wb = Workbook()
    how = wb.active
    how.title = "How to label"
    for col, w in zip("ABCD", (8, 70, 22, 38)):
        how.column_dimensions[col].width = w
    r = 1
    for kind, val in HOW_TO:
        if kind in ("title", "text", "blank"):
            how.merge_cells(start_row=r, start_column=1, end_row=r, end_column=4)
            c = how.cell(r, 1, val)
            c.font = Font(name="Arial", size=13, bold=True) if kind == "title" else base
            c.alignment = wrap_top
            how.row_dimensions[r].height = 20 if kind == "title" else _height(val, 125)
        else:
            for j, v in enumerate(val, 1):
                c = how.cell(r, j, v)
                c.font = bold if kind == "head" else base
                c.alignment = wrap_top
                c.border = line
                if kind == "head":
                    c.fill = head_fill
            how.row_dimensions[r].height = _height(val[1], 75)
        r += 1

    ws = wb.create_sheet(LABEL_SHEET)
    headers = ["#", "Where", "Player", "Game / video", "Comment or title (his name in red)",
               "Your label: p / c / n / x", "Notes (optional)"]
    for col, w in zip("ABCDEFG", (5, 26, 26, 26, 90, 12, 24)):
        ws.column_dimensions[col].width = w
    for j, h in enumerate(headers, 1):
        c = ws.cell(1, j, h)
        c.font, c.fill, c.alignment = bold, head_fill, Alignment(wrap_text=True, vertical="center")
    ws.row_dimensions[1].height = 28
    ws.freeze_panes = "A2"
    for i, it in enumerate(items.itertuples(), 2):
        parts = [(ILLEGAL_CHARACTERS_RE.sub("", s), is_name) for s, is_name in _name_parts(it)]
        body = "".join(s for s, _ in parts)
        rich = CellRichText(*(TextBlock(red if is_name else inline, s) for s, is_name in parts if s))
        values = [it.item, it.where, it.player, it.context, rich, None, None]
        for j, v in enumerate(values, 1):
            c = ws.cell(i, j, v)
            c.font, c.alignment, c.border = base, wrap_top, line
        ws.cell(i, 6).fill = input_fill
        ws.cell(i, 6).alignment = Alignment(horizontal="center", vertical="top")
        ws.row_dimensions[i].height = max(_height(body, 95), _height(it.player, 24), _height(it.context, 24))
    dv = DataValidation(type="list", formula1='"p,c,n,x"', allow_blank=True, showErrorMessage=True,
                        errorTitle="Use p, c, n or x", error="p = positive, c = critical, n = neither, x = not him",
                        showInputMessage=True, promptTitle="Label", prompt="p positive, c critical, n neither, x not him")
    ws.add_data_validation(dv)
    dv.add(f"F2:F{len(items) + 1}")
    wb.active = 0
    wb.save(SHEET)


# ------------------------------------------------------------------ the labeling page
def _read_labels():
    """{item: {"label", "notes"}} saved by the labeling page."""
    if not LABELS_CSV.exists():
        return {}
    d = pd.read_csv(LABELS_CSV, keep_default_na=False, dtype=str)
    return {int(r.item): {"label": r.label, "notes": r.notes} for r in d.itertuples()}


def _write_labels(labels):
    tmp = LABELS_CSV.with_suffix(".tmp")
    pd.DataFrame([{"item": k, **v} for k, v in sorted(labels.items())], columns=["item", "label", "notes"]) \
      .to_csv(tmp, index=False, encoding="utf-8")
    tmp.replace(LABELS_CSV)                  # never a half-written file


def label(port=8765, only=None):
    """Serve the labeling page on this computer only (127.0.0.1) and open it in the browser.
    Each label is written to tone_check_labels.csv the moment it's given.
    only: item numbers to show (re-checking a few rows); the other labels are kept as they are."""
    import http.server
    import webbrowser
    if not ITEMS.exists():
        raise SystemExit("Run  python tone_check.py make  first.")
    items = pd.read_parquet(ITEMS)
    if only:
        items = items[items["item"].isin(only)]
    rows = [{"item": int(it.item), "where": it.where, "player": it.player, "context": it.context,
             "parts": _name_parts(it)} for it in items.itertuples()]
    labels = _read_labels()

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            data = json.dumps({"items": rows, "labels": labels}).replace("</", "<\\/")
            page = LABEL_PAGE.replace("__DATA__", data).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(page)))
            self.end_headers()
            self.wfile.write(page)

        def do_POST(self):
            try:
                msg = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
                item, lab = int(msg["item"]), str(msg.get("label", ""))
                if lab not in ("", "p", "c", "n", "x"):
                    raise ValueError(lab)
                labels[item] = {"label": lab, "notes": str(msg.get("notes", ""))[:500]}
                _write_labels(labels)
                self.send_response(204)
            except (ValueError, KeyError, TypeError, OSError):
                self.send_response(400)
            self.end_headers()

        def log_message(self, *args):         # keep the terminal quiet
            pass

    try:
        server = http.server.HTTPServer(("127.0.0.1", port), Handler)
    except OSError:                           # port taken: any free one
        server = http.server.HTTPServer(("127.0.0.1", 0), Handler)
    url = f"http://127.0.0.1:{server.server_address[1]}/"
    done = sum(1 for r in rows if labels.get(r["item"], {}).get("label"))
    print(f"Labeling page: {url}  ({done} of {len(rows)} labeled so far)\n"
          f"Labels save as you go to {LABELS_CSV.name}. Press Ctrl+C here when you're done.")
    webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        done = sum(1 for r in rows if labels.get(r["item"], {}).get("label"))
        print(f"\nStopped. {done} of {len(rows)} labeled. Score them with:  python tone_check.py score")


LABEL_PAGE = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>Tone check</title>
<style>
  body { font: 16px/1.5 "Segoe UI", system-ui, Arial, sans-serif; margin: 0; background: #f5f6f8; color: #1d2330; }
  main { max-width: 860px; margin: 0 auto; padding: 24px 20px 48px; }
  header { display: flex; justify-content: space-between; align-items: baseline; }
  h1 { font-size: 20px; margin: 0; }
  #count { color: #5b6472; font-size: 14px; }
  .bar { height: 6px; background: #e2e5e9; border-radius: 3px; overflow: hidden; margin: 10px 0 18px; }
  .bar div { height: 100%; background: #257de0; width: 0; }
  .card { background: #fff; border: 1px solid #e2e5e9; border-radius: 10px; padding: 20px 24px; }
  .meta { color: #5b6472; font-size: 14px; }
  .player { font-weight: 600; font-size: 18px; margin-top: 2px; }
  .text { white-space: pre-wrap; overflow-wrap: anywhere; font-size: 17px; margin: 14px 0 6px;
          max-height: 50vh; overflow-y: auto; }
  .name { color: #c00000; font-weight: 700; }
  .keys { display: flex; gap: 10px; flex-wrap: wrap; margin-top: 16px; }
  button { font: inherit; font-size: 15px; border: 1px solid #cfd4da; background: #fff; color: #1d2330;
           border-radius: 8px; padding: 7px 14px; cursor: pointer; }
  button:hover:not(:disabled) { border-color: #257de0; }
  button.on { background: #257de0; border-color: #257de0; color: #fff; }
  button.on kbd { background: #fff; color: #257de0; border-color: #fff; }
  button:disabled { opacity: .4; cursor: default; }
  kbd { font: 12px ui-monospace, Consolas, monospace; border: 1px solid #cfd4da; border-radius: 4px;
        padding: 0 5px; margin-right: 7px; background: #f5f6f8; }
  input { font: inherit; font-size: 15px; width: 100%; box-sizing: border-box; margin-top: 14px;
          padding: 7px 10px; border: 1px solid #cfd4da; border-radius: 8px; }
  .nav { display: flex; justify-content: space-between; align-items: center; margin-top: 14px; }
  #status { font-size: 14px; color: #5b6472; }
  #status.ok { color: #2a8a4a; } #status.err { color: #ec4647; font-weight: 600; }
  details { margin-top: 22px; font-size: 14.5px; color: #333b48; background: #fff; border: 1px solid #e2e5e9;
            border-radius: 10px; padding: 12px 20px; }
  summary { cursor: pointer; font-weight: 600; }
  details li { margin: 4px 0; }
  .ex { color: #5b6472; }
</style></head>
<body><main>
  <header><h1>Tone check</h1><span id="count"></span></header>
  <div class="bar"><div id="fill"></div></div>
  <div class="card">
    <div class="meta"><span id="num"></span> &middot; <span id="where"></span> &middot; <span id="context"></span></div>
    <div class="player" id="player"></div>
    <div class="text" id="text"></div>
    <div class="keys" id="keys"></div>
    <input id="notes" placeholder="Notes (optional): sarcasm, wish, ...  Press Enter when done.">
  </div>
  <div class="nav">
    <button id="prev"><kbd>&larr;</kbd>Back</button>
    <span id="status"></span>
    <button id="next">Next<kbd style="margin:0 0 0 7px">&rarr;</kbd></button>
  </div>
  <details open><summary>How to label: how does the text talk about the player named in red?</summary>
    <ul>
      <li><b>p</b> positive about him: praises his play or skill, hypes him, defends him against critics.
          <span class="ex">"He can't be tackled." "...people thought were washed up (Chris Olave). Glad to see him impactful."</span></li>
      <li><b>c</b> critical of him: blames or mocks him, calls him bad, overrated or washed, wants him benched.
          Sarcasm counts as what it means. <span class="ex">"Goff isn't elite or even above average. He panics." "great job Goff, three picks"</span></li>
      <li><b>n</b> neither: facts and stats, questions, injury news and get-well wishes, comments mostly about
          someone else, or praise and criticism about equal. If you can't tell, use n.
          <span class="ex">"Lost for the season with a torn ACL." "Is Love actually good or is it the scheme?"</span></li>
      <li><b>x</b> not him: the name refers to something or someone else. <span class="ex">"Love all you guys" (Jordan Love)</span></li>
      <li>Judge only what it says about him, not whether you agree and not the game result. r/nfl is fans of
          every team; a team subreddit is his own team's fans; YouTube rows are the video title only.</li>
      <li>Keys <b>p c n x</b> label the row and move on; <b>&larr; &rarr;</b> go back and forward. Every label saves
          right away: close the tab any time and run <code>python tone_check.py label</code> again to continue.</li>
    </ul>
  </details>
</main>
<script>
const D = __DATA__;
const items = D.items, labels = D.labels;
const KEYS = [["p", "positive"], ["c", "critical"], ["n", "neither"], ["x", "not him"]];
const $ = id => document.getElementById(id);
const has = it => labels[it.item] && labels[it.item].label;
let i = Math.max(0, items.findIndex(it => !has(it)));

function show() {
  const it = items[i], lab = labels[it.item] || {};
  $("num").textContent = "#" + it.item;
  $("where").textContent = it.where;
  $("context").textContent = it.context;
  $("player").textContent = it.player;
  $("text").replaceChildren(...it.parts.map(([s, isName]) => {
    if (!isName) return document.createTextNode(s);
    const e = document.createElement("span"); e.className = "name"; e.textContent = s; return e;
  }));
  $("text").scrollTop = 0;
  $("keys").replaceChildren(...KEYS.map(([k, word]) => {
    const b = document.createElement("button");
    const kb = document.createElement("kbd"); kb.textContent = k;
    b.append(kb, word);
    if (lab.label === k) b.className = "on";
    b.onclick = () => set(k);
    return b;
  }));
  $("notes").value = lab.notes || "";
  const n = items.filter(has).length;
  $("count").textContent = n + " of " + items.length + " labeled";
  $("fill").style.width = (100 * n / items.length) + "%";
  $("prev").disabled = i === 0;
  $("next").disabled = i === items.length - 1;
}

async function save(item, rec) {
  $("status").className = ""; $("status").textContent = "saving...";
  try {
    const r = await fetch("/label", { method: "POST", headers: { "Content-Type": "application/json" },
                                      body: JSON.stringify({ item, ...rec }) });
    if (!r.ok) throw new Error(r.status);
    $("status").className = "ok"; $("status").textContent = "saved #" + item;
  } catch (e) {
    $("status").className = "err";
    $("status").textContent = "#" + item + " NOT saved: is python tone_check.py label still running?";
  }
}

function set(k) {
  const it = items[i];
  labels[it.item] = { label: k, notes: $("notes").value.trim() };
  save(it.item, labels[it.item]);
  if (i < items.length - 1) i++;
  show();
}

function saveNotes() {
  const it = items[i], lab = labels[it.item] || { label: "", notes: "" };
  const notes = $("notes").value.trim();
  if ((lab.notes || "") === notes) return;
  labels[it.item] = { label: lab.label || "", notes };
  save(it.item, labels[it.item]);
}

function go(step) { saveNotes(); i = Math.min(items.length - 1, Math.max(0, i + step)); show(); }

$("notes").addEventListener("change", saveNotes);
$("notes").addEventListener("keydown", e => {
  if (e.key === "Enter" || e.key === "Escape") e.target.blur();
  e.stopPropagation();
});
$("prev").onclick = () => go(-1);
$("next").onclick = () => go(1);
document.addEventListener("keydown", e => {
  if (e.target.tagName === "INPUT" || e.ctrlKey || e.metaKey || e.altKey) return;
  const k = e.key.toLowerCase();
  if (k.length === 1 && "pcnx".includes(k)) set(k);
  else if (e.key === "ArrowLeft") go(-1);
  else if (e.key === "ArrowRight") go(1);
});
show();
</script>
</body></html>
"""


# ------------------------------------------------------------------ score
def _metrics(d, pred):
    """Weighted to all mentions of the source. d: its labeled rows, x rows included (each row
    stands for N / labeled rows of its current-call group; x rows are then left out)."""
    w = d["N"] / d.groupby("stratum")["item"].transform("size")
    keep = d["label"] != "x"
    w, y, p = w[keep], d.loc[keep, "label"], d.loc[keep, pred]
    out = {"accuracy": (w * (y == p)).sum() / w.sum()}
    f1 = []
    for k in CLASSES:
        tp = (w * ((p == k) & (y == k))).sum()
        prec = tp / (w * (p == k)).sum() if (p == k).any() else np.nan
        rec = tp / (w * (y == k)).sum() if (y == k).any() else np.nan
        out[f"prec_{k}"], out[f"rec_{k}"] = prec, rec
        out[f"called_{k}"] = (w * (p == k)).sum() / w.sum()
        out[f"true_{k}"] = (w * (y == k)).sum() / w.sum()
        f1.append(2 * prec * rec / (prec + rec) if prec + rec > 0 else 0.0)
    out["macro_f1"] = float(np.mean(f1))
    return out


def _interval(d, pred, key, reps=1000):
    """95% bootstrap interval, resampling rows within each current-call group."""
    rng = np.random.default_rng(SEED)
    groups = [g.index.to_numpy() for _, g in d.groupby("stratum")]
    vals = [_metrics(d.loc[np.concatenate([rng.choice(g, len(g)) for g in groups])], pred)[key]
            for _ in range(reps)]
    return np.nanpercentile(vals, [2.5, 97.5])


def _calls(df, pos_cut, crit_cut):
    return np.where(df["new_score"] >= pos_cut, "p", np.where(df["new_score"] <= -crit_cut, "c", "n"))


def score():
    if not ITEMS.exists():
        raise SystemExit("Run  python tone_check.py make  first.")
    items = pd.read_parquet(ITEMS)
    frames = []
    if SHEET.exists():
        sheet = pd.read_excel(SHEET, sheet_name=LABEL_SHEET, usecols="A,F,G")
        sheet.columns = ["item", "label", "notes"]
        frames.append(sheet)
    frames.append(pd.DataFrame([{"item": k, **v} for k, v in _read_labels().items()],
                               columns=["item", "label", "notes"]))      # the page's labels win
    lab = pd.concat(frames, ignore_index=True)
    lab["label"] = lab["label"].fillna("").astype(str).str.strip().str.lower().str[:1]
    lab = lab[lab["label"].isin(CLASSES + ["x"])].astype({"item": int}).drop_duplicates("item", keep="last")
    if lab.empty:
        raise SystemExit("No labels yet. Label some rows with  python tone_check.py label  and run again.")
    df = items.merge(lab, on="item")
    coaches = head_coach_names()               # as youtube-match uses them
    scores = []
    for r in df.itertuples():
        spans = [tuple(s) for s in json.loads(r.spans)]
        scores.append(tone_for(r.text, spans, r.player_id, json.loads(r.others))[2] if r.source == "reddit"
                      else title_tone(r.text, spans, r.player_id, coaches)[2])
    df["new_score"] = scores
    cut = config.COMMENT_TONE_CUT
    df["new"] = _calls(df, cut, cut)
    df["keywords"] = [_call(*tone(b)[:2]) for b in df["body"]]

    out = []
    say = out.append
    n_src = items["source"].value_counts()
    say(f"Hand labels: {len(df)} of {len(items)} rows (Reddit {(df.source == 'reddit').sum()} of {n_src.get('reddit', 0)}, "
        f"YouTube {(df.source == 'youtube').sum()} of {n_src.get('youtube', 0)}).")
    for src, d in df.groupby("source"):
        x = (d["label"] == "x").sum()
        say(f"  {src}: {x} marked x (the name isn't him) = {x / len(d):.0%}: name-matcher slips, left out below.")
    say("Numbers are weighted to all mentions (the sample has equal thirds by the method's call). "
        "Keywords: a text with both kinds of words counts as neither.")
    pct = lambda v: "  -  " if pd.isna(v) else f"{v:.0%}"
    for src, d in df.groupby("source"):
        if (d["label"] != "x").sum() < 10:
            continue
        m = {k: _metrics(d, k) for k in ("keywords", "new")}
        ci = {k: _interval(d, k, "accuracy") for k in m}
        row = lambda name, a, b: say(f"  {name:<36}{a:>10}{b:>12}")
        say(f"\n{src.upper()} ({(d['label'] != 'x').sum()} rows)")
        row("", "keywords", "new")
        row("accuracy (p / c / n)", pct(m["keywords"]["accuracy"]), pct(m["new"]["accuracy"]))
        row("  95% interval", *(f"{pct(ci[k][0])}-{pct(ci[k][1])}" for k in ("keywords", "new")))
        row("macro-F1", *(f"{m[k]['macro_f1']:.2f}" for k in ("keywords", "new")))
        for k, name in (("p", "positive"), ("c", "critical")):
            row(f"{name}: right when it says so", *(pct(m[j][f"prec_{k}"]) for j in ("keywords", "new")))
            row(f"{name}: real ones it finds", *(pct(m[j][f"rec_{k}"]) for j in ("keywords", "new")))
        t = m["new"]
        say(f"  Your labels: {pct(t['true_p'])} positive, {pct(t['true_c'])} critical, {pct(t['true_n'])} neither.")
        ratio = lambda a, b: f"{a / b:.1f}" if b else "-"
        say(f"  Positive per critical: your labels {ratio(t['true_p'], t['true_c'])}, new method "
            f"{ratio(t['called_p'], t['called_c'])}, keywords {ratio(m['keywords']['called_p'], m['keywords']['called_c'])}")
        conf = pd.crosstab(d.loc[d.label != "x", "label"], d.loc[d.label != "x", "new"]).reindex(
            index=CLASSES, columns=CLASSES, fill_value=0)
        conf.index = [f"you: {k}" for k in conf.index]
        conf.columns = [f"new: {k}" for k in conf.columns]
        say("  Rows (not weighted), your label vs the new method:\n    " + conf.to_string().replace("\n", "\n    "))
        b = d[d["half"] == "B"]
        if (b["label"] != "x").sum() >= 10:
            mb = _metrics(b, "new")
            say(f"  Half B only (untouched by rule changes; the number for the report once rules are tuned "
                f"on half A): accuracy {pct(mb['accuracy'])}, macro-F1 {mb['macro_f1']:.2f}")
        if src == "reddit":
            say("  Cutoffs (now +/-%.1f): a higher cut makes fewer, surer calls." % cut)
            say("    cut  | positive cut: right / found / macro-F1 | critical cut: right / found / macro-F1")
            for c2 in (0.3, 0.4, 0.5, 0.6, 0.7):
                dp = d.assign(alt=_calls(d, c2, cut))
                dc = d.assign(alt=_calls(d, cut, c2))
                mp, mc = _metrics(dp, "alt"), _metrics(dc, "alt")
                say(f"    {c2:.1f}  |      {pct(mp['prec_p']):>4} / {pct(mp['rec_p']):>4} / {mp['macro_f1']:.2f}"
                    f"            |      {pct(mc['prec_c']):>4} / {pct(mc['rec_c']):>4} / {mc['macro_f1']:.2f}")

    miss = df[(df["half"] == "A") & (df["label"] != "x") & (df["label"] != df["new"])].copy()
    miss = miss.reindex(miss["new_score"].abs().sort_values(ascending=False).index)
    miss[["item", "source", "label", "new", "new_score", "keywords", "player", "where", "body", "notes"]] \
        .to_csv(MISSES, index=False, encoding="utf-8-sig")
    say(f"\n{len(miss)} misreads in half A (most confident first) saved to {MISSES}")
    text = "\n".join(out)
    print(text)
    RESULTS.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["make", "label", "score"])
    ap.add_argument("--force", action="store_true",
                    help="make: start over with new rows (the sheet is replaced; page labels are kept aside "
                         "as tone_check_labels_old.csv)")
    ap.add_argument("--items", help="label: show only these rows, e.g. --items 34,65,193")
    a = ap.parse_args()
    only = [int(x) for x in a.items.split(",") if x.strip()] if a.items else None
    {"make": lambda: make(a.force), "label": lambda: label(only=only), "score": score}[a.step]()
