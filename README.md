# NFL public perception vs. fantasy and efficiency (CSCI 4521 final project)

First working version of the pipeline from the proposal. It classifies how the public reacted to a
player after each game (**none / favorable / unfavorable**) from his stats. Two models are compared
on that task: a **PyTorch MLP** and **multinomial logistic regression**. Separate tests answer Q3-Q6.

## Setup

```bash
pip install -r requirements.txt
```

## Run order

1. **Test the code on fake perception data** (needs internet for nflverse only):
   ```bash
   python run_pipeline.py --synthetic --quick
   ```
   Outputs go to `outputs/SYNTHETIC_TEST_ONLY/`. The perception numbers are made up, so those
   results only show the code runs. Don't report them.
2. **Collect perception data** on your own computer. Each step is resumable: re-run it to continue.
   Add `--limit 3` to any step to try it on a few players, games or channels first.
   ```powershell
   # once: put your email in CONTACT_EMAIL in config.py
   python collect_data.py wikipedia                          # ~15-30 min
   python collect_data.py reddit --seasons 2025 2026         # slow: run overnight, then 2021-2024
   $env:YOUTUBE_API_KEY="your-key"                           # bash: export YOUTUBE_API_KEY=...
   python collect_data.py youtube-discover                   # then set keep = FALSE on channels to drop
   python collect_data.py youtube-crawl                      # ~10,000 quota units/day; re-run next day
   ```
   Reddit and at least one other source are needed. Tone comes only from Reddit comments and
   YouTube titles, so with Wikipedia alone no game can be labeled favorable or unfavorable.
   Reddit reads up to `REDDIT_MAX_COMMENTS` (2,000) per thread, oldest first; set it to `None` in
   `config.py` for every comment (slower).
3. **Real run**: `python run_pipeline.py` (20 tuning trials per model and feature group).
4. **Charts and the player explorer** (after either run):
   ```bash
   python make_charts.py       # 8 report figures -> outputs/<run>/figures/*.png
   python build_explorer.py    # interactive page -> outputs/<run>/player_explorer.html (opens in your browser)
   ```
   Both scripts use the real outputs if they exist and fall back to `SYNTHETIC_TEST_ONLY`
   otherwise. To force one, set `USE_SYNTHETIC = True` or `False` near the top of the script.

## Viewing charts in VS Code

1. Install the **Python** and **Jupyter** extensions, and pick the interpreter you installed the
   requirements into (Ctrl+Shift+P, then "Python: Select Interpreter").
2. Open `make_charts.py`. Each chart is a cell that starts with `# %%`. Click **Run Cell** above a
   cell (or press Shift+Enter) and the chart appears in the Interactive window beside the code.
   Run the "Setup" cell first. Every chart is also saved as a PNG.
3. Run `python build_explorer.py` in the VS Code terminal. It writes one HTML file and opens it in
   your browser. You can also right-click the file in VS Code and choose "Reveal in File Explorer",
   then double-click it. The file needs no server or internet, so you can send it to your group.

In the explorer: pick a season, type a player's name (autocomplete), drag to pan, and zoom with
a two-finger scroll, a pinch, the mouse wheel, or the + / − buttons. The zoom speed setting is in
the chart's corner, and your browser remembers it. Hover for numbers, and click a dot or table row
to see that player's games. Each game shows W/L and the score. Weeks with news get red tags:
injury report, hurt during the game, traded, new team, back from absence, snap-limited, or
off-field news. Clutch moments get blue tags: game-winning TD, game-winning drive, or a clutch drop.
Click any game (in the list or on the chart) to open it:
- **Result and news:** the final score, plus the week's news in full (injury status and body part,
  the play he was hurt on, trade teams and date, weeks missed).
- **Key plays:** the game-winning TD or field-goal drive, clutch drops, and his biggest and
  costliest plays, with the play-by-play text and how much each moved win probability.
- **Sources:** links to the Pro Football Reference box score, the ESPN recap and play-by-play,
  his PFR game log and ESPN page. Wikipedia pageviews and the Reddit post-game threads appear
  once those collectors have run.
- **Game lines:** the closing spread and total, and whether his team covered / the game went over.
- **His lines:** each prop line, his actual number, and over or under. The stat furthest from its
  line is highlighted as the biggest swing. Turnovers count the other way (under is good).
- **Reaction:** the attention spike, the tone counts, and the top posts and Shorts behind the label
  (with links once real data is collected).

"Color by: Lines beaten" recolors the plot by lines beaten minus lines missed. "Individual games"
shows every player-game instead of season averages.

## Put the explorer online

The explorer is one self-contained HTML file, so GitHub Pages can serve it straight from this repo,
next to the code. Build the public version with
```bash
python build_explorer.py --site
```
This writes `docs/index.html`. It's the same page, except Reddit comments and YouTube titles show as
links instead of copied text (they're other people's posts, and YouTube's API policies limit keeping
titles). Add `--keep-text` if you want the text anyway. The page credits nflverse and FTN (FTN's
CC-BY-SA license requires the credit). `data/` and `outputs/` are in `.gitignore`, so only the code
and the page go to GitHub.

**First time:**
1. On github.com, create an empty repository, e.g. `nfl-perception` (no README, so it doesn't clash).
2. In this folder:
   ```bash
   git add .
   git commit -m "NFL perception project and player explorer"
   git branch -M main
   git remote add origin https://github.com/<your-username>/nfl-perception.git
   git push -u origin main
   ```
3. On GitHub, go to Settings → Pages → Build and deployment: "Deploy from a branch", branch `main`,
   folder `/docs`, and Save.
4. After a minute or two the page is at `https://<your-username>.github.io/nfl-perception/`.
   Put that link at the top of this README so it shows on the repo page.

**To update:** rebuild with `--site`, then `git add docs`, `git commit`, `git push`. Pages
redeploys by itself.

The repo has to be public for Pages on a free account; Pages on a private repo needs GitHub Pro,
which students get free through the GitHub Student Developer Pack. Check your course's policy on
posting project code publicly before making it public.

Publish from the real run. The synthetic build shows made-up reactions and placeholder posts next to
real players' names; it's fine for testing, not for sharing.

**itch.io instead:** create a project, set "Kind of project" to HTML, upload `docs/index.html`, tick
"This file will be played in the browser", and set the embed to about 1400 × 1000 with fullscreen
and scrollbars on.

## Clutch moments

`src/features.py` (`_clutch`) marks moments from the game clock and score:
- **Clutch play:** the last 5 minutes of the 4th quarter or overtime, in a one-score game
  (`CLUTCH_SECONDS`, `CLUTCH_MARGIN` in `config.py`).
- **Game-winning score:** the last time the eventual winner took the lead, if it came in that window.
- **`gw_td`:** he scored or threw the game-winning TD.
- **`gw_drive`:** he touched the ball on the game-winning drive. This includes field-goal drives,
  so the QB and receivers get credit for a game-winning kick.
- **`clutch_drops`:** drops on clutch plays (FTN charting, 2022+).
- **`clutch_epa`:** his EPA on clutch plays (used in the perception models only).

These are separate inputs to the impact model and the perception models. Each model learns how
much more they're worth than an ordinary play, instead of using a weight picked by hand. On the
real 2021-23 data, the impact model values a game-winning TD at about +0.21 win probability, about
13 first downs. A game-winning drive is worth +0.07, and a clutch drop −0.07. The learned weights
are saved to `outputs/impact_weights.csv`. Every key play, with its play-by-play text, is in
`data/processed/key_plays.parquet`.

The first run after this update re-downloads play-by-play once, because it needs the clock and
score columns. Veteran rest days ("Not injury related") no longer count as injury-report weeks.

## Betting lines (over/under)

`src/prop_lines.py` gives every player-game a set of prop lines and grades them.
- **Free historical prop lines don't exist for 2021-2026.** The APIs that have them charge for
  history: The Odds API has NFL props from May 2023 on paid plans, and SportsDataIO sells older seasons.
  So by default each line is a **pre-game estimate**: his average over the previous 6 games,
  shifted so lines went over about half the time in 2021-23 (books aim for 50/50), rounded to the
  nearest .5. It only uses earlier games, so it never peeks at the result.
- **Only realistic markets get a line.** QB: passing yards, TDs, turnovers, completions,
  attempts, rushing yards. RB: rushing yards, carries, receptions, receiving yards, anytime TD.
  WR/TE: receptions, receiving yards, anytime TD. A market is skipped when he has too little volume.
- **Turnovers go to whoever was responsible.** That means interceptions thrown, fumbles lost (charged
  to the player who fumbled), and interceptions that bounced off a receiver's hands (FTN marks the
  target as a drop). Those go on the receiver, not the QB.
  - FTN starts in 2022, so in 2021 every interception stays on the QB.
  - QBs get a normal turnover line.
  - For RB/WR/TE, a turnover line appears only in games where they turned it over, so it counts
    against them. Fumbles are rare enough that a two-sided line would almost always go under and
    pad their "lines beaten".
  - `drop_ints` (interceptions off his hands) is also an input to the impact model. On real data,
    each one costs about 10 points of win probability.
- **Real lines plug in.** Save them as `data/perception/prop_lines.csv` with columns
  `season, week, player_id, market, line` (market = a key in `MARKETS`). They replace the estimates
  and show with a † in the explorer.
- **Spread and total are real** closing lines from nflverse schedules.

## Evidence behind each label

- The Reddit collector now also saves every comment that used tone words to
  `data/perception/reddit_comments.parquet` (text, score and link; no usernames).
- YouTube rows already keep the title and link.
- `labels.build_evidence` matches these items to player-games with the same windows the label uses,
  and writes `data/processed/evidence.parquet`. That file has one row per item, with `push` = +1
  (toward favorable), −1 (toward unfavorable) or 0.
- The synthetic test run uses placeholder items with no links.

## What each file does

| File | Role |
|---|---|
| `config.py` | Seasons and splits (train 2021-23, tune 2024, test 2025-26), all thresholds, paths |
| `src/nflverse_data.py` | Downloads and caches nflverse tables (player stats, play-by-play, schedules, snaps, injuries, rosters, FTN, PFR, trades) |
| `src/features.py` | Player-game table and the feature groups: FANTASY, TRADITIONAL, EFFICIENCY, CONTEXT |
| `src/expected.py` | Pre-game expected fantasy points, surprise z-score (Q3, Q4) |
| `src/flags.py` | News flags (injury report, in-game injury, trades, mid-season team change) and planned snap limits (Q5) |
| `src/impact.py` | Ridge impact model (out-of-fold `impact_score`) and Q6 same-game vs. next-game R² |
| `src/collect_*.py` | Wikipedia pageviews, Reddit post-game threads (Arctic Shift), YouTube Shorts crawl |
| `src/text_tools.py` | Keyword tone lists and player-name matching (no pre-trained models) |
| `src/labels.py` | Attention spikes, tone, the 3-class label, off-field flags; synthetic test data |
| `src/models.py` | The MLP (embeddings, ReLU layers, dropout, class-weighted cross-entropy) and logistic regression |
| `src/train.py` | Random search on 2024, refit on 2021-24, test on 2025-26, for each feature group (Q1-Q2) |
| `src/evaluate.py` | Macro-F1, per-class precision/recall, confusion matrices, player-clustered bootstrap CIs |
| `src/analysis.py` | Q3 disagreement games, Q4 beat-vs-miss regression, Q5 snap-limit comparisons |
| `src/prop_lines.py` | Prop lines (estimated or sportsbook), over/under, biggest swing, spread and total results |
| `make_charts.py` | Report figures (Q1-Q6) as PNGs; runs cell by cell in VS Code |
| `build_explorer.py` | Searchable, zoomable player explorer (one self-contained HTML file) |

## Outputs (`outputs/`)

`metrics_test.csv`, `bootstrap_macro_f1.csv`, `confusion_<run>.csv`, `test_predictions.csv`,
`mlp_history_<group>.csv` (loss curves), `logreg_coefficients_all.csv`, `best_settings.json`,
`q1_lines_vs_reaction.csv`, `q1_biggest_swing.csv`, `q3_disagreement.csv`, `q4_asymmetry.csv`,
`q4_response_curve.csv`, `q5_*.csv`, `q6_outcome_r2.csv`. In `data/processed/`: `prop_lines.parquet`
(every line and result), `evidence.parquet` (every post/video behind a label) and `key_plays.parquet`.
`impact_weights.csv` has what the impact model learned per unit of each stat.
These are the inputs for the report figures. `figures/` holds the PNGs from `make_charts.py`, and
`player_explorer.html` is the interactive page.

| Figure | Question | Shows |
|---|---|---|
| `fig1_macro_f1` | Q1, Q2 | Test macro-F1 for each model and feature group, with 95% bootstrap intervals |
| `fig2_confusion_all` | Q1 | Which reactions each model confuses |
| `fig3_mlp_training` | Method | MLP training loss and validation macro-F1 by epoch |
| `fig4_logreg_coefficients` | Q1, Q2 | The stats that push hardest toward favorable / unfavorable |
| `fig5_q4_response_curve` | Q4 | Reaction direction and attention size by fantasy surprise (news weeks removed) |
| `fig6_q6_outcome_r2` | Q6 | Efficiency vs. fantasy stats predicting win probability added |
| `fig7_q3_quadrant` | Q3 | Player-season averages: fantasy surprise vs. winning impact |
| `fig8_q5_snap_limits` | Q5 | Snap-limited games vs. the same players' full games |
| `fig9_q1_lines` | Q1 | Reaction by lines beaten, and by which stat had the biggest swing |

## Known gaps in this first version

- **The keyword lists are a first guess.** Check them against ~300 hand-labeled titles/comments.
- **Names are matched with simple rules.** Full names everywhere, last names only when unique
  within the game's rosters, plus a short nickname list. Common names will need checking.
- **The Reddit and YouTube collectors haven't run yet** (the sandbox they were written in can't
  reach those sites). Test each on one game or one channel first.
- **"Played" (for the returning-from-absence flag) means any snap.** A player missing from the
  snap data counts as absent.

Data credits: nflverse (nflreadpy); FTN charting data is CC-BY-SA 4.0, credit FTN Data via nflverse.
