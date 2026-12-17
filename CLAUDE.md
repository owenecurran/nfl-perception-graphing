# CLAUDE.md: NFL public perception project (CSCI 4521 final project)

Owen's machine learning final project, due **Dec 20, 2026** (poster and report). Windows, PowerShell,
Python 3.13/3.14, VS Code. Repo: github.com/owenecurran/nfl-perception-graphing. GitHub Pages
serves `docs/index.html`.

## What the project does
It classifies how the public reacted to an NFL player after each game: **0 none / 1 favorable /
2 unfavorable**. The label comes from attention spikes (Wikipedia pageviews, Reddit post-game
thread mentions, YouTube Shorts uploads, each compared with his previous 4 games) plus tone
(keyword lists on Reddit comments and YouTube titles). Performance stats never enter the label.
Regular season only; playoffs are excluded everywhere.

Two models are compared on that task, as the course requires (at least one PyTorch NN, no
pre-trained modules):
- **MLP** (PyTorch: embeddings for position and team, ReLU, dropout, class-weighted cross-entropy,
  early stopping on validation macro-F1)
- **Multinomial logistic regression** (scikit-learn)

Each is run on three feature groups (fantasy, efficiency, all), each plus the same shared
context (game situation, usual pageviews, and since Dec 12 recent output, news flags and
pay/draft). Splits: train 2021-23, tune 2024, test 2025-26.

Research questions:
- **Q1** How do fantasy and bettable stats change attention and perception?
- **Q2** Does fantasy outweigh efficiency?
  - **Q2 by audience** (added Dec 12, `analysis.audience_split`): own team's subreddit vs. r/nfl.
    Does each audience's attention and tone follow fantasy, efficiency, or the result?
- **Q3** Lucky games (inefficient but above expected) vs. unlucky games (efficient but below expected)
  - **Q3 luck** (added Dec 12, `analysis.q3_luck`): fantasy points split into what his chances
    should have produced, TDs above expected ("TD luck") and yards/catches above expected. Is a
    point of each kind rewarded the same?
- **Q4** Are spikes bigger after unexpectedly high or low games? News weeks are excluded.
- **Q5** Snap-count limits vs. criticism
- **Q6** Do low-attention stats predict win probability added better than fantasy stats?
- **Betting talk (added Dec 15, `analysis.betting_talk`):** how much of the talk about a player
  is about betting, does it follow his lines (beaten / missed) beyond his fantasy surprise, and
  is it harsher than the rest? Analysis only: never in the label or the model inputs.
- **Judged harsher (added Dec 15, `analysis.judged_harsher`, Figures 14-15):** which players,
  and which teams' players (by own fans and by r/nfl), get a harsher or kinder tone than games
  like theirs? Results under "Label definition" below.
- **Extras added Dec 12** (Owen decides what goes in the report): pay and pedigree
  (`analysis.pay_and_pedigree`: are highly paid / first-round players judged differently for the
  same game?), and two label checks (`source_agreement`, `reaction_duration`).

## Class notebook (`notebook/nfl_perception.ipynb`, started Dec 12)
The course deliverable "a notebook containing your code". **Owen decided (Dec 12): the
notebook is the source of the report's model results** (macro-F1, confusion matrices, ROC/AUC,
loss curves, architecture figure). The pipeline still builds the data and labels, the other
analyses (Q1, Q3-Q6, audience, luck, pay, label checks) and the explorer. `make_charts.py`
Figures 1-4 (the pipeline's model results) are then not used in the report.
- **Course style** (Owen's CSCI 4521 homework style guide): `NumpyDataset`, `train`, `test`,
  `logResults`, `graphLoss`, `trainAndGraph`, `#Training parameters`, `Classifier_3Layers`,
  2-space indentation in functions (4 in classes), seaborn plots with `plt.show()`, seeds
  `torch.manual_seed(0)` / `np.random.seed(0)` once in the first cell, one cell per step.
  The real class notebooks (4.3/4.5) weren't available, so the helpers follow the guide's names.
- **Simpler than the pipeline (Owen's choice):** `Classifier_3Layers` (Linear-ReLU-Linear-ReLU-
  Linear, dropout) on one-hot position/team (no embeddings); one-hot labels with class-weighted
  `nn.CrossEntropyLoss`; Adam, batch 200, 30 epochs, best epoch by validation macro-F1; grid
  hidden {64, 128} x dropout {0, 0.3, 0.5} x lr {1e-3, 3e-4}. Logistic regression: L2, C in
  {0.001 ... 10}. No refit on train+val: models trained on 2021-23 are scored on 2025-26. Same
  feature groups and shared context as the pipeline. Its numbers therefore differ from
  `run_pipeline.py`'s `metrics_test.csv`.
- **Class weights = (n / (3 n_class))^power, power picked on validation in the notebook (Dec 12
  finding).** Full balancing (power 1, what the pipeline uses) made both models over-predict
  the rare classes. The MLP's validation loss rose from epoch 3 while macro-F1 kept creeping up
  only because overconfidence pushed predictions back toward "none". Validation 2024 (trained
  2021-23), logistic regression, all features: power 0 0.502, 0.25 0.544, **0.5 0.555**, 0.75
  0.527, 1 0.434; fantasy 0.428 -> 0.554, efficiency 0.403 -> 0.515 with power 0.5. MLP (all,
  2 seeds) about 0.50 -> 0.55-0.57, and its best epoch now sits at the validation-loss minimum
  (epochs 2-14). With square-root weights the MLP and logistic regression are about level on
  validation. **The pipeline (`src/models.py`) still uses full balancing**; switching it would
  likely raise its scores the same way (not done: its model results aren't used in the report).
- **Data:** `notebook/model_table.parquet` (ids, every model input, the label parts; 79 columns
  since Dec 16, when `n_tone_items` = comments + titles naming him was added for the verdict
  label), written by `run_pipeline.py` on real runs only (`export_notebook_table`; scratch trials
  and synthetic runs don't write it). It holds the final Dec 15 data (re-exported Dec 16 from
  `labeled.parquet`; the other 78 columns checked identical).
- Also in it: the label rebuilt from its parts (matches 100%), class balance, a correlation
  heatmap, a player-clustered bootstrap for the key differences, and a node diagram of the net.
- **Two labels since Dec 15 (Owen's choice: "add tone-only label", not replace).** Every
  modelling cell loops over `tasks = {"reaction": "label", "verdict": "verdict"}`; results are
  keyed `(task, group)` / `(task, model, group)`; the reaction label runs first, so its numbers
  are what a reaction-only run gives. **Verdict label** = built in the notebook from
  `n_tone_items`/`n_toned`/`net_tone` (not in `labels.py` or the pipeline): 1 favorable / 2
  unfavorable when 3+ toned items lean past ±0.2, spike or not; 0 none otherwise; **left out
  when he was named fewer than 3 times in total** (Dec 16, Owen's choice: 16,763 of the 24,533
  old "none" games were players almost nobody talked about, mostly backups, median 1.5 PPR, so
  "none" mostly meant "no talk"). Final data: 6,115 favorable, 3,080 unfavorable, 7,770 none,
  16,763 left out (train 8,647 / val 2,993 / test 5,325; test 45% none). Reaction label:
  1,880 / 763 / 27,589, 3,496 dropped.
  - **Notebook test results with that verdict (Dec 16, scratch run of the whole notebook):**
    macro-F1 reaction MLP all 0.582 / fantasy 0.574 / efficiency 0.543, LR 0.571 / 0.559 /
    0.529 (baseline 0.316); verdict MLP 0.542 / 0.541 / 0.539, LR 0.533 / 0.532 / 0.520
    (baseline 0.207). Bootstrap: reaction fantasy > efficiency for both models (+0.03); verdict
    fantasy vs efficiency not significant; MLP > LR significant only for reaction fantasy and
    efficiency and verdict efficiency.
  - **Checked Dec 16: a lower per-comment tone cut doesn't shrink "none".** Scratch re-score of
    every saved comment-player pair (matched the saved counts 100% at 0.3): at a 0.1 cut 60% of
    mentions get a tone instead of 51%, but the verdict stays 72% none (was 73%) and the
    reaction label 91%, because the extra weak calls point both ways (more mixed games). Hand
    labels: no gain on half A. `COMMENT_TONE_CUT` stays 0.3. Why: 6,260 reaction-"none" games already have a clear tone, so the spike rule, not
  missing data, makes most games "none". Caveat: no "vs. his own usual attention", so famous
  players reach 3 toned items more easily. The pipeline's figures (Q1 lines, reaction duration,
  explorer colors) still use the reaction label.
- No report yet (Owen, Dec 12: "just the notebook").

## Commands
```powershell
python run_pipeline.py --synthetic --quick   # test on FAKE perception data (outputs/SYNTHETIC_TEST_ONLY)
python run_pipeline.py                       # real run (needs data/perception from the collectors)
python make_charts.py                        # 15 figures -> outputs/<run>/figures (# %% cells for VS Code)
python build_explorer.py --site              # interactive page -> outputs/<run>/player_explorer.html + docs/index.html
python collect_data.py wikipedia|reddit|youtube-discover|youtube-crawl [--seasons ...] [--limit N]
python collect_data.py youtube-update                 # new Shorts since each channel's last crawl (needs the key)
python collect_data.py wikipedia-update               # redirect views (renamed articles) + refresh to today
python collect_data.py reddit-recount|youtube-match   # offline: redo counts/tags after editing src/text_tools.py or src/football_tone.py
python collect_data.py reddit --research-teams MIN    # re-search one team's sub (after editing POSTGAME_BY_SUB)
python tone_check.py make|label|score                 # hand-label check of comment tone (label = page in the browser)
```
`make_charts.py` and `build_explorer.py` use the real outputs when `labeled.parquet` and
`metrics_test.csv` exist, and fall back to synthetic otherwise.

## Layout
- **`config.py`** — seasons and splits, the data cutoff (`LAST_WEEK = {2026: 13}` since Dec 15, applied in
  `nflverse_data._regular_season`, so no loader returns later weeks), label thresholds (`SPIKE_THRESHOLD`, `TONE_MARGIN`,
  `MIN_TONED_ITEMS`), clutch settings, `CONTACT_EMAIL`, `REDDIT_MAX_COMMENTS`.
- **`src/nflverse_data.py`** — cached nflverse loaders.
  - `_cached(..., required=[...])` re-downloads a cache only when a required column is missing. It
    never refreshes by date (see "nflverse caches" below).
  - Seasons are cast to `int`, because nflreadpy rejects numpy ints.
  - Added Dec 12: `load_ff_opportunity` (ffopportunity expected points; season/week come as
    text and are cast; team-level rows dropped) and `load_contracts` (one file, cached once).
- **`src/features.py`** — the player-game table.
  - Feature groups: `FANTASY` (uses `turnovers`), `TRADITIONAL`, `EFFICIENCY_CORE`/`EFFICIENCY`, `CONTEXT`.
  - `_clutch`: game-winning TD, game-winning drive (including FG drives), clutch drops, clutch EPA, key plays.
  - `_turnovers`: an INT off a receiver's hands goes on the receiver (FTN `is_drop`, 2022+); lost fumbles go to the fumbler.
  - `add_pay_and_draft` (Dec 12): `cap_pct` (contract in force that season), `pay_z` (within
    position), `draft_pick`, `first_round`. Used by the pay/pedigree analysis and, since
    Dec 12, as model inputs (shared context, `models.PAY_DRAFT`).
- **`src/expected.py`** — pre-game expected PPR and `surprise_z` (the x-axis).
  - `add_opportunity` (Dec 12): `chances_ppr`, `td_over_ppr`, `yards_over_ppr` from
    ffopportunity (in-game, so analysis only). 89% of player-games match; the rest had no
    targets, carries or passes. Its scoring matches player_stats PPR (checked).
- **`src/flags.py`** — news flags with detail text. Rest days are not counted as injuries.
- **`src/impact.py`** — ridge model: efficiency stats → total WPA, giving `impact_z` (the y-axis).
  Saves `impact_weights.csv`. Q6 is here too.
- **`src/prop_lines.py`** — estimated prop lines (previous-6-game mean, shifted to about 50% overs
  on 2021-23, rounded to .5).
  - Over/under, a `beat` flag, and the biggest swing per game.
  - RB/WR/TE turnover lines are one-sided: they appear only when the player had a turnover.
  - Optional real lines: `data/perception/prop_lines.csv`. Spread and total come from schedules.
- **`src/labels.py`** — spikes, tone, labels, off-field flags (rules in "Label definition" below).
  - Also saves the Reddit counts and spike split by audience (`own_sub_*` = his team's
    subreddit, `rnfl_*` = r/nfl). The label uses only the totals; tone totals are summed from
    named columns, so the audience columns are never counted twice.
  - `build_evidence` saves the posts/videos behind each label.
  - `synthetic_perception` and `synthetic_evidence` are FAKE data for testing only.
- **`src/text_tools.py`** — `build_matcher` (player names in text; `.find` gives each name's
  position), the off-field word list, and the old critical/positive keyword lists (kept only for
  comparison). Shared by the Reddit and YouTube collectors.
- **Betting terms (`text_tools.betting` / `betting_terms`, Dec 15):** `BETTING_WORDS` (parlay,
  SGP, anytime TD, ATS, moneyline, sportsbook names, "my ticket", ...) plus context rules for
  three ambiguous words. "Leg" counts in parlay phrases ("6 leg parlay", "leg of my SGP", "my
  last leg", "one leg away"), or as "the last/final leg" next to a betting verb (hit, cashed,
  busted, cost me) in the same clause, never in a clause about a body or schedule (injury words,
  "to the leg", "legs", "leg drive", "last leg of the season"). "Props" counts only in betting
  phrases ("receiving props", "prop bet", "props hit"), not "props to him". "The over/under"
  not before a hyphen ("over-the-shoulder"). Left out on purpose: "bet", "lock", "cover",
  "spread", "line", "odds", "Vegas", "units". Checked only on 34 made-up sentences: read a
  sample of flagged real comments before reporting numbers.
  - Reddit: whole comment, per player named (`betting`, `betting_critical`, `betting_positive`
    in `reddit_mentions.parquet`; betting-only comments are saved in `reddit_comments.parquet`
    but kept out of the explorer's evidence). YouTube: the title only (descriptions carry
    sportsbook promo codes). Needs `reddit-recount` + `youtube-match` to fill the columns;
    `labels.py` prints a note and skips them on older files.
- **`src/football_tone.py`** — the tone of one comment or title toward one player (rules in
  "Label definition" below). Needs `pip install vaderSentiment`.
- **`src/models.py`, `src/train.py`, `src/evaluate.py`** — MLP and logistic regression, random
  search, refit, macro-F1, player-clustered bootstrap.
  - `PERCEPTION_CONTEXT` (shared by every feature group) = `CONTEXT` + `log_baseline_views` +
    `RECENT_OUTPUT` + `NEWS_FLAGS` + `PAY_DRAFT` (the last three added Dec 12; 23 inputs).
- **`src/analysis.py`** — Q1 lines vs. reaction, Q3, Q4, Q5, and Q2 by audience
  (`audience_split` → `audience_summary.csv`, `audience_agreement.csv`, `audience_effects.csv`;
  Figure 10), Q3 luck (`q3_luck.csv`, Figure 12), pay and pedigree (`pay_pedigree.csv`,
  Figure 13), label checks (`source_agreement.csv`; `reaction_duration*.csv`, Figure 11),
  betting talk (`betting_summary.csv`, `betting_effects.csv`; no figure yet), judged harsher
  (`harsher_players.csv`, `harsher_teams.csv`, `harsher_summary.csv`; Figures 14-15; reads
  `reddit_comments.parquet` itself, about 2 min, skipped on synthetic runs).
- **`collect_data.py`** — runs the collectors and the two offline steps; checks the YouTube key format.
- **`src/collect_*.py`** — collectors; see "Data collection" below. In `collect_reddit.py`,
  `game_matchers` (one game's name matchers) and `comment_tones` (each comment-player pair) are
  shared with `tone_check.py`, so the check samples exactly what the pipeline counts.
- **`tone_check.py`** — the hand-label sheet (`make`) and its accuracy report (`score`); see Next step 2.
- **`make_charts.py`** — matplotlib figures in the house style: blue #257de0, orange #f47230,
  favorable blue / unfavorable red #ec4647, hairline grid, rounded bar ends, no dual axes.
  Figure 1's reference line is the "always none" macro-F1 (about 0.32; fixed Dec 12: it used to
  sit at 1/3 labeled "random guessing", which is wrong for macro-F1 with rare classes).
- **`build_explorer.py`** — builds one self-contained HTML page from the `TEMPLATE` string inside
  this file.
  - **Never edit `docs/index.html` by hand.** It is regenerated on every build.

## Explorer features (all in build_explorer.py TEMPLATE)
- **Chart:** canvas scatter of fantasy surprise (x) vs. winning impact (y).
  - Season-average or per-game view, position toggles, search, color by reaction or by lines beaten.
  - "Show only" filters for efficiency, reaction, lines and fantasy, combinable.
  - Zoom: two-finger scroll or pinch, capped per step, with a speed setting. Zoom-out is capped
    at 1.25× and panning is clamped.
  - Deselect by clicking empty space, pressing Esc, or the ✕ Clear button.
- **Game list:** shows W/L and score. Red tags mark news (injury report, hurt in game, traded,
  new team, back from absence, snap-limited, off-field); blue tags mark clutch moments; turnover tags too.
- **Game detail panel:**
  - news box
  - key plays with play-by-play text
  - spread and total
  - his lines with over/under and the biggest swing highlighted
  - reaction explanation: attention vs. his previous games, how many posts named him, how many
    read as critical or positive toward him, and the net tone; then the top 5 posts/videos
  - **every time he was named (Dec 16):** a button opens every Reddit post-game comment and
    YouTube Short (7-day window) naming him, toned or not, each with a positive / critical / no
    clear tone chip, its tone score, points or views and a link. Filter by tone, 100 at a time,
    Reddit first (most points), then Shorts (most views). Data: one file per player,
    `named/<player_id>.js` next to the page (`docs/named/` on Pages, 1,119 files, 12.8 MB),
    loaded by a script tag on first use (works from disk too). Ids and numbers only, no text,
    in both builds. Counts match `reddit_mentions` / `yt_count` exactly; in 317 games whose
    Reddit wasn't counted for the label (missing thread) the list says so.
  - source links: PFR box score, ESPN recap and play-by-play, PFR game log, ESPN player page,
    Wikipedia pageviews, Reddit threads
- **`--site` build:** leaves out copied Reddit/YouTube text and keeps the links (YouTube API policy).

## Data collection (status Dec 5)
Everything runs on Owen's desktop
(`C:\Users\odogu\.vscode\nfl-perception-graphing\nfl-perception-graphing`). The data lives in
`data/` (gitignored). Collectors save progress and skip finished work, so re-running is safe.

### nflverse caches (`data/raw/`)
- These files never refresh by date. The 2026 files were downloaded Dec 1-2, so they include games
  through **Nov 30 (2026 week 12, 179 games)**.
- To include later games, delete the `*_2026.parquet` files. Then re-run Reddit for 2026 (only new
  games get collected), refresh Wikipedia and update YouTube (full steps: Next step 3).
- **Cutoff: 2026 week 13** (last game Mon Dec 7; moved from week 14 on Dec 15, see Next step 3).
  `config.LAST_WEEK` drops later weeks from every nflverse loader, so a late download can't add them.
- The first real-data trial (Dec 2) downloaded play-by-play, snaps, injuries, FTN, PFR and trades.
  The final run reuses those files.
- Dec 12: `ff_opportunity_<season>.parquet` (2026 through week 14) and `contracts.parquet` were
  added. Deleting `*_2026.parquet` refreshes ff_opportunity too; contracts needs its own delete.

### Wikipedia — done Dec 1
- **Files:** `wiki_titles.csv` and `wiki_daily.parquet` (2,047,335 rows, 2021-07-01 to 2026-12-01).
- **First lookup (doesn't work):** Wikidata by PFR id (P3561, self-checked with Tom Brady)
  returned 0 matches on Owen's machine, cause unknown. Every player goes through name search on
  the en.wikipedia API instead.
- **Name search:**
  - It tries several versions of the name: the display name from player_stats (roster
    `football_name` holds legal names), the full name, first + last, and spaced initials
    ("A. J. Brown").
  - It also looks up `Name`, `Name (American football)` and `Name (position)` directly, following
    redirects. Renamed articles like Nyheim Miller-Hines are found this way.
- **Birth-year check:**
  - Every match must fit the player's birth year: the article's "YYYY births" category, ±1 year.
    A title like "(wide receiver, born 1984)" must agree too.
  - Saved matches are re-checked on every run. A wrong one is dropped together with its
    pageviews, then searched again. The first pass had 10 wrong people (the 1979 Adrian
    Peterson, the 1978 Antonio Brown, the 1984 Mike Williams, ...).
  - A `--limit` run can't shrink `wiki_titles.csv`.
- **Result:** 1,237 of 1,239 players matched, and no two players share an article. Unmatched:
  Rod Williams and Jarquez Hunter.
- **Known gap (fix written Dec 12, not run yet):** the pageviews API counts each exact title
  separately, so 16 renamed or late-created articles miss earlier views.
  - That's 292 of 34,772 player-games (0.8%).
  - Worst cases: James Cook (63 games), Brandon Powell, Nyheim Hines, Robbie Chosen, DeMario
    Douglas, Gabe Davis.
  - **Fix + refresh (written Dec 12): `python collect_data.py wikipedia-update`** (Owen runs it;
    about 1-2 h, resumable). Steps: (1) every page redirecting to each article (old titles,
    nicknames; a saved title that has since been renamed is followed to the new article) →
    `wiki_redirects.csv`; (2) their daily views → `wiki_redirect_daily.parquet` (redirects with
    no views at all go to `wiki_redirects_empty.csv` so they aren't asked again); (3) refresh of
    both files from 2 days before each series' last day up to today. `labels.wiki_views` adds
    the redirect views to the article's; redirect days past the article's last saved day are
    dropped. A redirect listed for two players is skipped.
  - Checked live (generic User-Agent, 2 requests): the old titles show up as redirects
    ("James Cook (running back)", "Nyheim Hines", "Robby Anderson", "Gabriel Davis"). Brandon
    Powell has no redirects, so his gap stays. Tested offline with a fake API.
  - `collect` (the `wikipedia` step) still skips players who already have pageviews; use
    `wikipedia-update` for new days.
- **Throttling:** Wikimedia sends HTTP 429 to fast clients. `_get` honors Retry-After, and there
  is 1 s between searches.
- **User-Agent:** it includes `CONTACT_EMAIL`, because Wikimedia asks for contact info.

### Reddit (Arctic Shift API) — done Dec 4
- **Finding threads:** r/nfl threads come from a title search ("post game thread"), keeping the
  one that names both teams. Team subreddits list their 2 days of posts directly, because keyword
  search there times out.
  - Titles must match "post game". r/minnesotavikings calls its thread "Week N Recap Thread: ..."
    instead, so it has its own pattern (`POSTGAME_BY_SUB`, added Dec 4).
  - `reddit --research-teams MIN` searches only that team's sub again for its saved games and
    redoes those games. The other subs' threads come from the saved list, offline.
- **Comments:** `comments/search?link_id=` with `fields=`, oldest first, paged from the last
  timestamp with dedupe by id. Capped at `REDDIT_MAX_COMMENTS` = 2,000 per thread.
  - Don't change the cap mid-collection: counts must be comparable across games.
- **Files in `data/perception/`:**
  - `reddit_raw/<thread>.parquet`: every downloaded comment, about 50 KB per thread, roughly
    350 MB in total.
  - `reddit_threads.parquet`: the thread list, with `n_comments` (filled by any run or recount
    since Dec 4; `labels.py` needs it to spot empty threads).
  - `reddit_mentions.parquet`: counts per player, game and thread.
  - `reddit_comments.parquet`: the toned comments, used as evidence.
  - `reddit_named.parquet` (Dec 16): every comment-player mention, toned or not (447,799 rows,
    ids, points, tone score and flags, no text), written by any run or recount. Used only by the
    explorer's "every time he was named" list; its counts equal `reddit_mentions` exactly.
  - Because the raw comments are saved, matcher or tone-word edits only need `reddit-recount`
    (offline, minutes).
- **Failures:**
  - A comment page gets 8 tries (about 3 minutes). The r/nfl title search gets 2 tries, then
    falls back to listing posts.
  - A game with any failed request is **not saved**. It is retried once at the end of the run,
    after 60 s.
  - Games that still fail are printed by name. Running the same command again fills them in,
    reusing the comments already saved.
  - An occasional "skipped thread ... 422 Timeout" just means Arctic Shift was busy.
- **Saved games:** a game counts as saved once it has a mention row. The rare game with zero
  mentions is searched again on every run.
- **History:**
  - The first 2025-26 pass (Dec 1-2, all 451 games) used the buggy name matcher and saved no raw
    comments.
  - Its files were renamed `reddit_mentions_old.parquet` / `reddit_comments_old.parquet`. They
    are a backup only; don't use them.
- **Collection finished Dec 4, 5:28 p.m.** All 1,538 regular-season games are saved (2021-25:
  every game; 2026 through week 12, 179 games). The files are 38,047 mention rows, 97,040 toned
  comments and 7,821 threads, each with its raw comments on disk. Checked: every file opens,
  there are no duplicates, and the threads and raw files match.
  - The PC shut off mid-run on Dec 4. Nothing was damaged; re-running the same command filled in
    the gap and reused the comments already downloaded.
  - Known gaps (Dec 3 audit): `2022_04_ARI_CAR` and `2022_04_NE_GB` have only empty r/nfl
    threads; `2026_08_MIN_DET` has no r/nfl thread.

### YouTube — done Dec 4 (all 392 channels; confirmed Dec 5)
- **Discovery:** `youtube_channel_candidates.csv` lists 392 channels, sorted by search hits, all
  `keep` = TRUE. Trimming off-topic channels was deferred until after the crawl.
  - The first crawl ran with `--limit 100`. Channels 76-100 (2 hits each) still added about as
    many shorts naming players as the top 25, so on Dec 2 evening we decided to crawl the other
    292 too.
  - **If channels are trimmed later:** `youtube-match` still tags every crawled channel. It needs to
    filter by `keep` first.
- **Crawl finished Dec 4, 4:48 p.m.** `youtube_raw_videos.parquet` holds every upload of 180 s or
  less since July 2021: 596,623 shorts from 390 channels (2 channels have none), 2021-07-01 to
  2026-12-04. Re-running `youtube-crawl` now prints nothing (no channels left) and silently re-tags.
  - One channel listed 3 videos twice; none of them name a player, so it's harmless.
  - Views and likes are a snapshot from crawl time (they differ by crawl date; labels don't use them).
  - "Done" means the channel has shorts in the raw file **or** is in `youtube_crawled_channels.txt`.
    The txt file was added partway through, so it lists only 244 channels; counting it alone
    makes the crawl look unfinished.
  - Network errors: `_get` retries 6 times (waits 10 s up to 120 s). A channel that still fails
    is skipped, retried once at the end, and printed. Running the command again fills it in.
  - Player tagging runs automatically only when a crawl finishes without hitting the quota.
  - The first crawls ran Nov 30 - Dec 4 (the most active channels' last saved Shorts are from
    Nov 30), so the saved Shorts end there. `youtube-crawl` skips finished channels and never fetches new uploads.
  - **`youtube-update` (added Dec 12, not run yet):** lists each channel's uploads newest first
    back to 1 day before its last crawl (Nov 27 if none is logged), adds the new Shorts, writes
    each channel's crawl time to `youtube_crawl_log.csv`, then re-tags. About 2,000 units
    estimated; a quota stop saves progress, and channels updated in the last 12 h are skipped
    on a re-run. Tested offline with a fake API (paging, deleted videos, duplicates, quota stop,
    resume). Since then, a deleted/private video (no publish date) no longer ends a channel's listing.
  - Volume grows fast: about 6k shorts (2021, from July), 29k, 47k, 89k, 150k, then 276k (2026).
    So YouTube says little about 2021-23.
- **Tagging:** `match_players` searches title + description against the whole league, using full
  names and nicknames only (no last names). Tone comes from the title only.
  - Re-tagged Dec 2 with the fixed matcher (`youtube-match`): 39,131 shorts name a player,
    covering 899 players.
- **Quota:** 10,000 units/day, resetting at 2 a.m. Central. The first crawl failed because the key
  was pasted twice; `collect_data.py` now checks the key format. `youtube-match` needs no key or quota.
  - Some channels are huge: 2 of the Dec 2 evening channels used about 800 units each.

### Name matching (`build_matcher` in `src/text_tools.py`, fixed Dec 2)
- **Old bugs:**
  - A name ending in "." never matched (no word boundary after a period), so Jr./Sr. players got
    0 Reddit mentions.
  - Last names that are also everyday words ("love", "hurts", "cook") matched the ordinary word.
- **Name versions:**
  - Suffixes (Jr./Sr./II/III) are dropped, so "Marvin Harrison" matches.
  - Also accepted: "AJ Brown" / "A.J. Brown" / "A. J. Brown", no periods ("Amon-Ra St Brown"),
    no apostrophes ("Jamarr Chase"). Curly apostrophes are normalized.
- **Last names alone (Reddit only):** used only when the name is
  - unique among that game's players (or the team's, inside a team subreddit),
  - not shared with a teammate who sat out but mattered: on the weekly roster (ACT/INA/RES), no
    stats that game, and at least half the player's PPR over this season plus the previous one
    (`bystanders_by_game` in `collect_data.py`, added Dec 4). Example: "Rodgers" in
    2021_09_GB_KC meant Aaron (out with COVID), not Amari. Amari went from 493 mentions to 6.
    Backups don't block (Kyle Allen doesn't block Josh Allen). Overall mentions fell 0.4%.
  - 4+ letters long (plus "Nix"),
  - not either head coach's last name (from schedules: "Ben Johnson" isn't Roschon Johnson),
  - and never "Washington".
- **Everyday-word last names** (`WORD_NAMES`: Love, Hurts, Cook, Young, Chase, Long, Rush,
  Downs, Likely, ...) count only when Capitalized or ALL CAPS.
- **Someone else's first name (added Dec 7, from the hand-label "not him" rows):** a last name
  alone is skipped when one Capitalized word comes right before it mid-sentence and that word isn't
  his first name ("Zach Wilson" in a 2024 Jets thread is not Garrett Wilson; "Jerry Jones",
  "Kylie Kelce", "Ben Johnson", "Barry Sanders"). Kept: short forms and misspellings of his first
  name (same first 3 letters, `SHORT_FIRST`, or similar spelling), sentence/line starts, runs of
  3+ Capitalized words (lists without commas, middle names), other names, teams, swear words,
  nickname words ("King Henry", "Hollywood Brown"). Drops about 1.2% of mentions; about 88% of the
  sampled drops were right. Still missed: "Jason Kelce" at the start of a line.
- **Other rules:**
  - Ignored phrases: "Hall of Fame", "Ford Field", "Taylor Swift".
  - A name that fits two players is dropped (the two Josh Johnsons).
  - Nicknames live in `NICKNAMES` (Tua, Dak, Lamar, MHJ, BTJ, JSN, ...).
- **After any edit here or in `src/football_tone.py`:** run `reddit-recount` and `youtube-match`.

## Label definition (changed Dec 2)
- **Spikes:** each spike is log((this game's attention + 1) / (mean over his previous 4 games + 1)).
  - Wikipedia: mean daily views over the 3 days from game day.
  - Reddit: post-game mentions. Missing (not 0) unless both the r/nfl thread and his own team's
    thread have at least `REDDIT_MIN_THREAD_COMMENTS` = 20 comments. Real threads have 25+;
    missing ones are early bot threads (0-1) or a few clip posts. This covers about 3.8% of
    player-games, mostly r/buccaneers 2021-22, which had no post-game threads.
  - YouTube: Shorts naming him within 7 days.
  - **Unfinished windows (added Dec 12):** a game whose Wikipedia 3 days or YouTube 7 days
    weren't over when that source was collected gets no spike from that source (missing, not a
    quiet game); tone still uses the titles collected so far. Wikipedia ends at the last saved
    day; YouTube at the oldest time in `youtube_crawl_log.csv` (without a log: the newest saved
    Short). After the Wednesday grab this hits week 14 (no YouTube spike; Monday's game also has
    no Wikipedia spike unless Dec 16's views are out). On the Dec 7 data it changed 12 labels, all in week 12.
  - The overall spike is the mean of the available ones. A reaction needs at least 1.5×.
  - The first version compared Wikipedia with the 14 days before the game, which flagged 72% of
    games: every game day looked like a spike.
- **Tone:** (positive − critical) / (positive + critical), over the comments and titles with a
  clear tone toward him.
  - It needs at least `MIN_TONED_ITEMS` = 3.
  - Above +0.2 is favorable, below −0.2 unfavorable. Mixed tone or too few items means no label
    (`MIXED_POLICY` = "drop").
  - The first version divided by all mentions, so almost nothing passed ±0.2.
- **Per-comment tone (`src/football_tone.py`, since Dec 5):** VADER plus football rules, scored
  separately for each player a comment names. A comment counts as positive at +0.3 or above and
  critical at −0.3 or below (`COMMENT_TONE_CUT`).
  - **VADER** (Hutto & Gilbert 2014) is a word list rated by people plus grammar rules (negation,
    "but", caps, "!"). It isn't a trained model, so it fits the no-pre-trained-modules rule.
  - **His part only:** names are masked (Love, Hurts, Worthy carry no tone). Each clause naming him
    counts, plus the clauses after it, until one names another player, a head coach, or a unit
    (defense, offense, O-line, run game, passing game, refs, OC, play calling; offense / run game /
    passing game added Dec 7). Team names were tried as units on Dec 7 and dropped: no evidence. Clauses end at . ! ? ; ")" dashes "but" "while"
    "though"; commas don't end them, because they separate lists of players.
  - **Phrase rules → scored marker words**, so negation still works: "can't catch / can't read a
    defense / looked lost / lost a step / happy feet / mid / washed / bench him" are critical; "can't
    be tackled / nobody can cover him / he's HIM / what a catch / cooking / proved them wrong / on
    fire" are positive. "Lost for the season" is neutral.
  - **Added Dec 7 from half A of the hand-label check:** "bench / cut / trade" + his name (only
    "bench him" worked before) and "needs to make better decisions" are critical; "he's the man"
    is positive; "not good enough" is critical but "good enough" is neutral; sympathy ("feel bad
    for him", "poor guy") and being on the receiving end ("they wrecked Burrow") are neutral;
    injury-report words ("questionable", "suffered", "torn") are neutral.
  - **Word overrides:** slang VADER reads backwards is flipped ("sick", "nasty", "destroys",
    "joke"). Result, injury and play words are neutral ("win", "lost", "injury", "healthy",
    "missed", "offensive", "block", "Super Bowl"), so the score and the stats don't leak in.
    Fillers and conversation words are neutral too ("like", "pretty", "yeah", "agree"). Emojis:
    🐐 🔥 🤡 🗑️ are mapped, the rest dropped (VADER reads 😱 😭 as fear and sadness).
  - **YouTube:** the title only. His part if the title names him, the whole title if it names no
    one, no tone if it names only other players or head coaches (coaches' full names, added Dec 7:
    "Brian Daboll Is the NFL's BIGGEST FRAUD" was counted against Jaxson Dart).
  - **Prototype test (80 random threads):** comments with a tone for the player they name went
    from 17% (keywords) to 53%; player-games with 3+ toned items from 22% to 40%. When both found
    a tone, they agreed on direction 76% of the time. The winners-vs-losers gap in net tone fell
    from 0.62 to 0.33.
  - **Still wrong:** sarcasm ("great job Goff, three picks"), "people said he was washed" without
    a clear phrase, and name-matcher slips ("Love all you guys" counted as Jordan Love).
  - The old keyword method (`text_tools.tone`) is kept for comparison. Its Dec 4 removals
    ("special", "mid", "interview", "fumble(d)", "dropped", "pick six") are carried over.
  - **Applied Dec 5, 4:31 p.m.** (`reddit-recount` + `youtube-match` run from Claude's session; the
    keyword-era files are backed up only in the session scratchpad):
    - Mentions are unchanged at 449,992. Reddit critical went from 45,894 to 109,639 and positive
      from 34,370 to 125,979. Saved toned comments went from 81,671 to 239,275 (each with
      `tone_score`). YouTube critical went from 1,710 to 7,590 and positive from 4,038 to 23,488.
    - **Labels (old → new):** favorable 784 → 1,871, unfavorable 899 → 745, unlabeled 4,442 →
      3,509; none is unchanged at 27,281. Training years: 874 favorable, 377 unfavorable. Spike
      games with 3+ toned items went from 2,132 to 3,418.
    - **Less tied to the result:** among labeled reactions, the favorable share is 92% after a win
      and 46% after a loss (old: 82% and 16%).
    - Flipped games checked by hand mostly improved (Dalvin Cook's 205-yard game 2021_14_PIT_MIN
      was unfavorable before). Misreads seen: wishes ("I'd love to see Winston do…") and sarcasm.
    - **Open question (answered Dec 7):** the new tone leans positive (2.5 favorable per
      unfavorable). The hand-label check says the lean is real, not a tone bias: on Reddit Owen's
      labels have 1.1 positive per critical comment and so does the method. The ±0.3 cut stays
      (a higher positive cut only lowered macro-F1).
  - **Hand-label check results (Dec 7, all 300 labeled):** Reddit accuracy 45% → 47% after the
    half-A fixes (keywords 39%), macro-F1 0.46 → 0.48; YouTube 61% → 63%. **Half B, the number
    for the report, went 46% → 43% (macro-F1 0.46 → 0.44)**: only 4 of 144 half-B rows changed
    (1 fixed, 3 broken), well within the ±7-point interval. On 150 fresh threads the fixes changed
    2.1% of calls, and a read-through of 45 of them found about 26 better, 12 worse. Most remaining
    errors are sarcasm, memes, fantasy talk, or need the thread for context.
  - **Applied Dec 7, 12:52 a.m.** (`reddit-recount` + `youtube-match` from Claude's session; the
    Dec 5 files are backed up only in the session scratchpad): Reddit mentions 449,992 → 444,869
    (the first-name rule), critical 109,639 → 108,857, positive 125,979 → 123,214. YouTube
    critical 7,590 → 7,717, positive 23,488 → 23,363. Labels: favorable 1,871 → 1,863, unfavorable
    745 → 764, unlabeled 3,509 → 3,493, none 27,281 → 27,286; training years 864 favorable, 385
    unfavorable. Example: in 2024_08_BAL_CLE, 19 comments trashing safety Eddie Jackson had been
    counted as criticism of Lamar Jackson.
- **Trial run on real data (Dec 2):**
  - Run into a scratch folder with partial Reddit. It ran end to end with no errors.
  - Labels: 27,258 none, 113 favorable, 106 unfavorable, 5,929 unlabeled.
  - The training years have only 1 favorable and 1 unfavorable until Reddit 2021-24 is collected
    (YouTube is sparse there), so its model scores mean nothing.
  - On the 2025 games with Reddit collected: about 3% favorable and 3.5% unfavorable.
  - Q6 (real data, preliminary): same-game R² 0.50 for fantasy vs. 0.32 for efficiency; about
    0.04 for both on the next game.
- **Trial build Dec 4** (full 20 trials, about 79 min, in scratch; this build was also pushed to Pages):
  - Labels: 27,281 none, 784 favorable, 899 unfavorable, 4,442 unlabeled. Training years:
    364 favorable, 446 unfavorable.
  - Test macro-F1: MLP all 0.476, MLP fantasy 0.451, MLP efficiency 0.414; logistic regression
    0.432 / 0.431 / 0.375. The MLP beats logistic regression and fantasy beats efficiency in
    every pair (the bootstrap CIs exclude 0).
  - Precision on favorable/unfavorable is only 12-21%: many false alarms.
- **Trial build Dec 7** (full 20 trials, about 75 min, scratch folder in Claude's session; pushed
  to Pages because Owen asked). Data: the Dec 7 tone rules and matcher; Wikipedia still through
  Dec 1 without the redirect fix; 2026 through week 12.
  - Labels: 27,286 none, 1,863 favorable, 764 unfavorable, 3,493 unlabeled. Training years:
    864 favorable, 385 unfavorable.
  - Test macro-F1: MLP all **0.475**, MLP efficiency 0.458, MLP fantasy 0.453; logistic regression
    all 0.445, fantasy 0.442, efficiency 0.387.
  - **MLP beats logistic regression** in every group (bootstrap CIs exclude 0; fantasy only just:
    +0.010, CI 0.000 to 0.020).
  - **Q2 changed from Dec 4:** for the MLP, fantasy and efficiency now tie (fantasy − efficiency
    −0.006, CI −0.022 to +0.009); for logistic regression, fantasy still wins clearly (+0.055).
    "All" beats both single groups for the MLP.
  - Precision: favorable 21-30%, unfavorable 8-12%; recall 56-73% and 29-69%. Still many false
    alarms, especially for unfavorable.
  - Q6 unchanged: same-game R² 0.50 fantasy vs 0.32 efficiency, about 0.04 for the next game.
  - Logistic regression printed "max_iter reached" warnings in some tuning trials (L1 penalty,
    saga solver, max_iter 5000). Minor; worth scaling-check or a higher max_iter before the final run.
  - **Found Dec 12:** all three logistic-regression picks use L1 (saga), and `train_logreg` passes
    no `random_state`, so unconverged fits differ run to run. A full re-run on the same data
    (Dec 12, scratch) gave logistic regression all 0.442 (Dec 7: 0.445), efficiency 0.394
    (0.387), fantasy 0.442 (0.442); the MLP matched exactly (0.475 / 0.458 / 0.453). **Fixed
    Dec 12** (Owen agreed): `train_logreg` now passes `random_state=config.RANDOM_SEED`; two L1
    fits on the same data give identical predictions.
- **Q2 by audience (Dec 12, on the Dec 7 data; re-check after the final run):**
  - Team subreddits count only their own players (by design), so the split is own fans vs. r/nfl
    (both teams' fans plus neutral fans). 6% of r/nfl threads hit the 2,000-comment cap (team
    subs 1.6%), which slightly flattens r/nfl attention in the biggest games.
  - Own fans write 69% of mentions and are a bit harsher (net tone +0.05 vs. +0.09 on r/nfl).
    They name players 56% more after losses (185k mentions) than after wins (119k).
  - Regression (weeks without news; both audiences in one model, CIs clustered by player):
    - **Attention:** +1 SD fantasy surprise raises mentions +22% (own) / +18% (r/nfl);
      efficiency adds ~0 once fantasy is held fixed. A win cuts own-fan mentions 26%, r/nfl 12%.
    - **Tone** (3,121 games where both have 3+ toned comments): fantasy +0.09 / +0.08,
      efficiency +0.04 / +0.03, so the fantasy-over-efficiency gap is the same in both
      (difference +0.004, CI −0.03 to +0.04). **A win lifts own-fan tone +0.43 vs. +0.22 on
      r/nfl** (difference −0.21, CI −0.24 to −0.17). The idea that own fans, who watch the whole
      game, judge on efficiency is not supported; they judge by the scoreboard.
    - Holds on each audience's own sample (7,609 / 3,454 games): win +0.39 vs. +0.21.
  - Among games where both have a tone: same verdict 42%, opposite verdicts 10%; tone
    correlation 0.45, spike correlation 0.50.
- **Label checks (Dec 12, same data):**
  - Spike correlations: Wikipedia-Reddit 0.43, Wikipedia-YouTube 0.32, Reddit-YouTube 0.23.
    YouTube agrees more as its volume grows (with Wikipedia: 0.24 in 2021-23, 0.39 in 2024-26).
    Of the 4,882 games that count as a reaction, 78% spike in at least 2 sources on their own
    (22% one, 56% two, 22% all three). Reddit vs. YouTube net tone: 0.41 (1,560 games).
  - Reaction duration (Wikipedia, weeks without news, next game 7+ days later): favorable games
    peak at 9.7× his usual day (day 1) and are still 1.4× on day 5; unfavorable peak at 5.6×
    and are back to 1.06× by day 5; no-reaction games 1.9× then below usual. Given the same
    peak and fame, interest fades faster after criticism (−0.17 log points, days 3-5), but once
    the game is held fixed (surprise, result, prime time) the difference is gone (+0.02, CI −0.06
    to +0.10): **how long interest lasts follows how surprising the game was, not the tone.**
- **Q3 luck (Dec 12, same data; weeks without news, per fantasy point, CIs clustered by player):**
  - Tone (9,009 games with 3+ toned items): +0.011 per point from his chances, +0.013 per TD
    point above expected, **+0.037 per yard/catch point above expected**. So TD luck is credited
    like volume (difference +0.002, CI −0.000 to +0.005), and making more of his chances earns
    about 3× the praise per point. Holds for RB/WR/TE alone (0.012 / 0.012 / 0.039), so it isn't
    QB interceptions.
  - Attention (22,732 games): per 10 points +57% (chances), +50% (TD luck), +34% (yards above
    expected). For QBs, yards above expected *lowers* attention (interceptions draw it).
  - Figure 12 shows it per 10 fantasy points.
- **Judged harsher (Dec 15, FINAL data through 2026 week 13; `analysis.judged_harsher`):**
  - Method: net tone (3+ toned items, weeks without news) fitted on the pay/pedigree game
    controls plus season; each player's (team's) mean leftover, shrunk toward 0 by empirical
    Bayes (tau2/sigma2 by method of moments); F-test of unit dummies; split-half = odd vs. even
    games in date order.
  - **Name-matching caveat found here (also affects the label's tone):** only 29% of toned
    Reddit comments name the player by full name or nickname; the rest match a last name alone.
    In r/bengals "Brown" is often owner Mike Brown or OL Orlando Brown ("Fuck Orlando Brown"
    passes the first-name rule because 3+ Capitalized words in a row are kept), which made RB
    Chase Brown the "harshest-judged player" (−0.35). So the main ranking uses only full-name /
    nickname comments (`build_matcher(allow_last_name=False)` on the saved first 300 characters)
    plus YouTube titles; the any-mention version is kept as `*_any_mention` columns and as
    hollow markers in Figure 14. Correlation between the two: 0.68.
  - Players (97 with 10+ games; 3,966 games): players differ beyond chance (F-test p < 0.001),
    true-effect SD 0.17 (15% of leftover variance), odd/even-games r = 0.58. Harshest: Deshaun
    Watson −0.41, DK Metcalf −0.28, Mark Andrews −0.27, Marvin Harrison Jr. −0.19, Dak Prescott
    −0.19 (78 games), Mahomes −0.15. Kindest: Matthew Stafford +0.37 (but only +0.06 on any
    mention: praise uses his full name), Sam Howell +0.26, George Kittle +0.26, Jayden Daniels
    +0.24, Justin Fields +0.19.
  - Teams, own subreddit (2,255 games): harshest DAL −0.08, PHI, MIA, KC (contenders); kindest
    GB +0.08, WAS; odd/even r = 0.46. r/nfl (1,561 games): harshest CLE, DEN, DAL, BAL; kindest
    HOU, WAS, SEA, NO; odd/even r = 0.45. Team intervals are wide; most overlap 0.
- **Pay and pedigree (Dec 12, same data; game held fixed: surprise, impact, pre-game expected
  points, result, prime time, home, fame, position):**
  - Tone: a player paid 1 SD more (within position) gets net tone −0.043 (CI −0.055 to −0.031)
    for the same game, about half a 1-SD fantasy surprise. **Within the same player** (311
    players whose pay changed): −0.023 (CI −0.038 to −0.007) after a raise. First-round picks:
    no difference (−0.013, CI −0.041 to +0.015). A big game earns a highly paid player less
    extra praise (pay × surprise −0.015).
  - Attention: highly paid +0.036 per SD (within player +0.021), first round +0.020; for both,
    attention reacts less to surprises (their usual level is already high).
- **Extra model inputs tested (Dec 12, scratch, VALIDATION only, never the test seasons;**
  MLP with the dress rehearsal's best "all" settings, 3 seeds; scored on 2024 trained on 2021-23,
  and on 2023 trained on 2021-22). Scripts: `feat_exp.py`, `check2023.py`, `ablate.py`,
  `offset_exp.py` in the session scratchpad (not kept).
  - Current "all": 0.481 (2024; seeds 0.448-0.504) / 0.479 (2023). All blocks below together:
    0.520 / 0.518; plus "reputation" (his Reddit tone and attention in his previous 4 games):
    0.528 / 0.534. Logistic regression +0.01 to +0.03.
  - One block at a time, nothing clearly helps; together they do. Leaving one out of the full set:
    **recent output** (prev4_ppr, season-to-date and last-season PPR per game, expected_ppr,
    n_prior_games, snap share) matters most (−0.021 / −0.013), then news flags (−0.007 / −0.005)
    and pay/draft (−0.004 / −0.006). Lines beaten is inconsistent (−0.015 / +0.006).
  - **Hidden stats add nothing:** FTN charting (created and contested catches,
    interception-worthy throws, QB-fault sacks, throwaways, out-of-pocket share) plus PFR broken
    tackles: −0.001 / +0.002 when left out; on top of the efficiency group alone, +0.017 (inside
    the seed noise). Big plays / usage (20+ and 40+ yard plays, longest play and TD, target and
    air-yards share, WOPR) likewise. A finding for the report: the reaction doesn't follow what
    the public can't see.
  - Retuning the decision rule (per-class offsets picked on half the 2024 players, scored on the
    other half): +0.030 on the current inputs, only +0.006 with the new inputs.
  - **Applied Dec 12 (Owen agreed):** recent output, news flags and pay/draft go into the shared
    context every group gets (so Q2 stays a fair comparison). Left out: reputation (it predicts
    reaction from past reaction), lines, hidden stats, big plays and offsets.
  - **Check of that exact set** (validation only, same table and settings; MLP mean of 3 seeds,
    logistic regression L2 with a small C grid), 2024 / 2023:

    | group | MLP before | MLP + shared | LR before | LR + shared |
    |---|---|---|---|---|
    | fantasy | 0.471 / 0.471 | 0.498 / 0.502 | 0.423 / 0.434 | 0.429 / 0.443 |
    | efficiency | 0.448 / 0.450 | 0.486 / 0.496 | 0.377 / 0.390 | 0.403 / 0.411 |
    | all | 0.481 / 0.479 | 0.501 / 0.503 | 0.424 / 0.426 | 0.434 / 0.444 |

    All 12 comparisons go up. **Efficiency gains most, so the Q2 gap shrinks:** fantasy −
    efficiency for the MLP falls from +0.023 / +0.021 to +0.012 / +0.006 (LR: +0.046 / +0.044 to
    +0.026 / +0.032). Part of efficiency's earlier deficit was missing context about the player
    (how much he usually scores), not the stats themselves. Expect the final test-season Q2
    numbers to differ from the Dec 7 trial for this reason.

## Next steps
1. **Reddit is done, with the 4 audit fixes applied (Dec 4, 7:42 p.m.).** Checked afterwards:
   - All 1,538 games and 7,915 threads, each with `n_comments` and a raw file; no duplicates.
   - Vikings: 91 of 96 games have their Recap Thread, and 3 more have a "POSTGAME THREAD". Only
     `2025_12_MIN_GB` and `2026_02_MIN_CHI` have no Vikings thread, so they count as missing.
   - 59 of 3,076 team-games lack full Reddit coverage (28 are Bucs 2021-22).
   - YouTube was re-tagged with the new tone words: 74,729 shorts name 953 players.
   **YouTube is done too** (all 392 channels; finished Dec 4, confirmed Dec 5). The tags are
   current; `youtube-match` is needed again only after editing `src/text_tools.py` or
   `src/football_tone.py`.
2. **Check the new tone method against hand labels: DONE Dec 7. Stop tuning.**
   - Owen re-checked 16 inconsistent rows (`tone_check.py label --items ...`, added Dec 7) and
     settled on one rule: **defending him, or blaming the coaches instead of him, is p** (12 rows
     changed, all to p). Row 271 (blames the play design, says nothing about Burks) stayed c.
   - **Numbers for the report (half B, never used for tuning):** Reddit accuracy **41%** (95% CI
     33-50%) vs keywords 31% (23-40%); macro-F1 **0.41** (0.32-0.49) vs 0.27 (0.19-0.35). The
     method finds 37% of real positive comments (keywords 14%) and 34% of real criticism (11%);
     right 59% / 47% of the time when it calls positive / critical. YouTube half B (27 rows): 61% vs
     48%, macro-F1 0.51 vs 0.29. Full sample (234 Reddit rows): 45% (39-51%) vs 36%.
   - **Main weakness for the report:** comments defending a player against critics ("y'all will
     blame everything on Mariota"): the method called 1 of the 15 re-checked defending rows
     positive (9 neither, 5 critical), because their negative words are about the critics. Plus
     sarcasm and memes. So it under-calls positive: Owen's labels have 1.4 positive per critical,
     the method 1.1. The favorable lean of the labels is therefore not inflated by the method.
   - **Why stop:** Claude has read half B's text while checking labels, so a new rule for defending
     comments ("blame it on him") would be tuned on the test half. A further round would need
     fresh hand labels.
   The 300 rows are picked (Dec 5): 240 Reddit
   pairs from 300 random threads and 60 YouTube titles, 1/3 each that the method calls positive,
   critical or neither. Owen labels them with `python tone_check.py label`, a local page
   (127.0.0.1) where the keys p / c / n / x (x = the name isn't him) save each label at once to
   `data/perception/tone_check_labels.csv`. His PC has no Excel or LibreOffice (`start` on .xlsx
   opens ChatGPT), so the `.xlsx` copy is only for a machine with a spreadsheet program.
   `python tone_check.py score` reports accuracy, macro-F1, precision/recall, the
   positive-per-critical ratio (his labels vs. each method) and a cutoff scan.
   - Neither the page nor the sheet shows the methods' calls, so they can't sway the labels; `score`
     weights rows back to how common each call is. The sample's counts matched
     `reddit_mentions.parquet` 100%.
   - **Halves:** change rules only from half A's misreads (`tone_check_misses.csv`); report half B,
     which stays untouched. `score` re-scores with the current `football_tone.py`.
   - After any rule change, run `reddit-recount` and `youtube-match`.
   - Never `make --force` once Owen has labels: it picks new rows, so his labels no longer fit them
     (they're moved to `tone_check_labels_old.csv`, not deleted).
3. **Cutoff moved Dec 15: through 2026 week 13 (Mon Dec 7), so the poster can be done by
   Wed Dec 16 night.** (Dec 12 plan was week 14 with a Wednesday grab; on Dec 15 week 14 was
   still incomplete in PFR advstats (2 of 30 teams), ff_opportunity and FTN (Monday's game
   missing), while week 13 was complete in every table, 14 games.) Final data grab: Dec 15,
   then no more data. Owen runs these in his own terminals:
   ```powershell
   Remove-Item data\raw\*_2026.parquet                  # nflverse 2026 re-downloads; LAST_WEEK keeps through week 13
   python collect_data.py reddit --seasons 2026         # only week 13 is new (14 games)
   python collect_data.py wikipedia --seasons 2026      # articles for players new in week 13
   python collect_data.py wikipedia-update              # redirect views + refresh to today (1-2 h)
   $env:YOUTUBE_API_KEY="..."; python collect_data.py youtube-update
   python collect_data.py reddit-recount                # fills the betting columns (Dec 15), offline
   python collect_data.py youtube-match                 # same for YouTube titles, offline
   python run_pipeline.py; python make_charts.py; python build_explorer.py --site
   ```
   - The recount rewrites `reddit_mentions.parquet`, `reddit_comments.parquet` and
     `reddit_threads.parquet` from `reddit_raw/` (never touched). Copy those three files to a
     backup folder first. Counts other than betting should come out unchanged.
   - Run Reddit first: it re-downloads the 2026 caches. After that, the Wikipedia pair and
     YouTube can run side by side in two terminals.
   - With the week-13 cutoff, every week-13 window is over by Dec 15 (Wikipedia needs views
     through Dec 9, YouTube Shorts through Dec 13), so week 13 gets all three spikes.
4. **Wikipedia:** the refresh mode and redirect fix are written (Dec 12); they run in the
   final grab (step 3).
5. **Final run:** `python run_pipeline.py` (full: 20 trials). Pages currently shows the **Dec 7
   trial build** (Owen asked to publish it): complete Reddit and YouTube data with the Dec 7 tone
   rules and matcher, but Wikipedia only through Dec 1 and without the redirect fix. The final
   `build_explorer.py --site` replaces it. Check the label balance, then run
   `make_charts.py` and `build_explorer.py --site`.
   - **Dress rehearsal done Dec 12-13** (scratch, full 20 trials, with everything added Dec 12):
     ran end to end in 49 min, all 13 figures and the explorer built, no errors. The new
     tables matched the standalone runs exactly. The logistic-regression seed is fixed (Dec 12).
6. **Commit and push:** the Dec 5 tone switch and the Dec 7 fixes were committed and pushed on
   Dec 7 together with the trial page. After the final build, commit `docs/` again.
7. **Write the report and poster.** A QR code to the Pages URL for the poster was offered.
8. **Additions discussed Dec 12:** Q2 by audience, the label checks, Q3 luck and pay/pedigree
   are DONE and committed (Dec 12). The extra model inputs (recent output, news flags,
   pay/draft as shared context) are applied too (Dec 12). Not done: r/nfl highlight posts with
   upvotes as a 4th source (riskiest). Not worth it: Google Trends, X/Twitter, paid prop lines,
   more tone tuning.
9. **Class notebook: first version built Dec 12** (see "Class notebook" above). After the final
   run, `notebook/model_table.parquet` is refreshed automatically; then run the notebook top to
   bottom in VS Code and commit it with its outputs and `notebook/figures/`.
10. **Dec 15 status (poster due Wed Dec 16 night):** final data grab and `run_pipeline.py` /
   `make_charts.py` / `build_explorer.py --site` done Dec 15 evening on data through 2026 week
   13 (Reddit 14 new games, Wikipedia through Dec 14 with 2,120 redirects, YouTube +14,064
   Shorts, recount of all 1,552 games). Then added (not in that run): Figures 14-15 rendered
   standalone, the verdict label in the notebook. `run_pipeline.py` now also runs
   `judged_harsher`; a rerun isn't needed for the poster.
11. **Dec 16:** verdict label leaves out games named fewer than 3 times (notebook cells 5, 7, 10,
   21; `n_tone_items` added to the notebook table); `reddit-recount` re-run to write
   `reddit_named.parquet` (the other three Reddit files came out identical apart from row order;
   backup in `data/perception/backup_dec16/`); explorer rebuilt with the full named lists.
   Owen still needs to run the notebook in VS Code and commit it with its outputs, plus
   `docs/` (including the new `docs/named/`).

## Conventions
- **Synthetic outputs are format tests only.** Never report them. Q6 and the impact model use
  real nflverse data even in synthetic runs.
- **Trial runs on partial real data go to a scratch folder.** Override `config.OUTPUT_DIR` and
  `config.PROCESSED_DIR`; never write them to `outputs/` or `docs/`.
- **Owen runs the collectors in his own terminals.** They are long runs, and Wikipedia's
  User-Agent carries his email. The offline steps (`reddit-recount`, `youtube-match`) and
  scratch trial runs are fine to run from Claude's session.
- **Keep explanations plain.** Owen is a student; he prefers practical next steps.
- **Before editing `build_explorer.py`, make sure you have his latest version.** He has edited
  on the desktop.
- **Data credits:** nflverse (nflreadpy). FTN charting data is CC-BY-SA 4.0, credit FTN Data via
  nflverse. Tone: VADER (Hutto & Gilbert 2014, vaderSentiment, MIT license). Expected points
  from chances: ffopportunity (ffverse, via nflverse). Contracts: OverTheCap via nflverse.
