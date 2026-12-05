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

Each is run on three feature groups (fantasy, efficiency, all). Splits: train 2021-23,
tune 2024, test 2025-26.

Research questions:
- **Q1** How do fantasy and bettable stats change attention and perception?
- **Q2** Does fantasy outweigh efficiency?
- **Q3** Lucky games (inefficient but above expected) vs. unlucky games (efficient but below expected)
- **Q4** Are spikes bigger after unexpectedly high or low games? News weeks are excluded.
- **Q5** Snap-count limits vs. criticism
- **Q6** Do low-attention stats predict win probability added better than fantasy stats?

## Commands
```powershell
python run_pipeline.py --synthetic --quick   # test on FAKE perception data (outputs/SYNTHETIC_TEST_ONLY)
python run_pipeline.py                       # real run (needs data/perception from the collectors)
python make_charts.py                        # 9 figures -> outputs/<run>/figures (# %% cells for VS Code)
python build_explorer.py --site              # interactive page -> outputs/<run>/player_explorer.html + docs/index.html
python collect_data.py wikipedia|reddit|youtube-discover|youtube-crawl [--seasons ...] [--limit N]
python collect_data.py reddit-recount|youtube-match   # offline: redo counts/tags after editing src/text_tools.py
python collect_data.py reddit --research-teams MIN    # re-search one team's sub (after editing POSTGAME_BY_SUB)
```
`make_charts.py` and `build_explorer.py` use the real outputs when `labeled.parquet` and
`metrics_test.csv` exist, and fall back to synthetic otherwise.

## Layout
- **`config.py`** — seasons and splits, label thresholds (`SPIKE_THRESHOLD`, `TONE_MARGIN`,
  `MIN_TONED_ITEMS`), clutch settings, `CONTACT_EMAIL`, `REDDIT_MAX_COMMENTS`.
- **`src/nflverse_data.py`** — cached nflverse loaders.
  - `_cached(..., required=[...])` re-downloads a cache only when a required column is missing. It
    never refreshes by date (see "nflverse caches" below).
  - Seasons are cast to `int`, because nflreadpy rejects numpy ints.
- **`src/features.py`** — the player-game table.
  - Feature groups: `FANTASY` (uses `turnovers`), `TRADITIONAL`, `EFFICIENCY_CORE`/`EFFICIENCY`, `CONTEXT`.
  - `_clutch`: game-winning TD, game-winning drive (including FG drives), clutch drops, clutch EPA, key plays.
  - `_turnovers`: an INT off a receiver's hands goes on the receiver (FTN `is_drop`, 2022+); lost fumbles go to the fumbler.
- **`src/expected.py`** — pre-game expected PPR and `surprise_z` (the x-axis).
- **`src/flags.py`** — news flags with detail text. Rest days are not counted as injuries.
- **`src/impact.py`** — ridge model: efficiency stats → total WPA, giving `impact_z` (the y-axis).
  Saves `impact_weights.csv`. Q6 is here too.
- **`src/prop_lines.py`** — estimated prop lines (previous-6-game mean, shifted to about 50% overs
  on 2021-23, rounded to .5).
  - Over/under, a `beat` flag, and the biggest swing per game.
  - RB/WR/TE turnover lines are one-sided: they appear only when the player had a turnover.
  - Optional real lines: `data/perception/prop_lines.csv`. Spread and total come from schedules.
- **`src/labels.py`** — spikes, tone, labels, off-field flags (rules in "Label definition" below).
  - `build_evidence` saves the posts/videos behind each label.
  - `synthetic_perception` and `synthetic_evidence` are FAKE data for testing only.
- **`src/text_tools.py`** — tone keyword lists and `build_matcher` (player names in text), shared
  by the Reddit and YouTube collectors.
- **`src/models.py`, `src/train.py`, `src/evaluate.py`** — MLP and logistic regression, random
  search, refit, macro-F1, player-clustered bootstrap.
- **`src/analysis.py`** — Q1 lines vs. reaction, Q3, Q4, Q5.
- **`collect_data.py`** — runs the collectors and the two offline steps; checks the YouTube key format.
- **`src/collect_*.py`** — collectors; see "Data collection" below.
- **`make_charts.py`** — matplotlib figures in the house style: blue #257de0, orange #f47230,
  favorable blue / unfavorable red #ec4647, hairline grid, rounded bar ends, no dual axes.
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
    used critical and positive words, and the net tone; then the top 5 posts/videos
  - source links: PFR box score, ESPN recap and play-by-play, PFR game log, ESPN player page,
    Wikipedia pageviews, Reddit threads
- **`--site` build:** leaves out copied Reddit/YouTube text and keeps the links (YouTube API policy).

## Data collection (status Dec 2, 4:30 p.m.)
Everything runs on Owen's desktop
(`C:\Users\odogu\.vscode\nfl-perception-graphing\nfl-perception-graphing`). The data lives in
`data/` (gitignored). Collectors save progress and skip finished work, so re-running is safe.

### nflverse caches (`data/raw/`)
- These files never refresh by date. The 2026 files were downloaded Dec 1-2, so they include games
  through **Nov 30 (2026 week 12, 179 games)**.
- To include later games, delete the `*_2026.parquet` files. Then re-run Reddit for 2026 (only new
  games get collected) and refresh Wikipedia.
- The first real-data trial (Dec 2) downloaded play-by-play, snaps, injuries, FTN, PFR and trades.
  The final run reuses those files.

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
- **Known gap (not fixed yet):** the pageviews API counts each exact title separately, so 16
  renamed or late-created articles miss earlier views.
  - That's 292 of 34,772 player-games (0.8%).
  - Worst cases: James Cook (63 games), Brandon Powell, Nyheim Hines, Robbie Chosen, DeMario
    Douglas, Gabe Davis.
  - Planned fix: also pull views for each article's redirects (old titles) and add them in.
- **Refresh needed before the final run:** `collect` skips players who already have pageviews,
  so views after Dec 1 aren't fetched. A refresh mode still has to be written.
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

### YouTube — first 100 channels done Dec 2; crawling the rest
- **Discovery:** `youtube_channel_candidates.csv` lists 392 channels, sorted by search hits, all
  `keep` = TRUE. Trimming off-topic channels is deferred until after the crawl.
  - The first crawl ran with `--limit 100`. Channels 76-100 (2 hits each) still added about as
    many shorts naming players as the top 25, so on Dec 2 evening we decided to crawl the other
    292 too (`youtube-crawl` with no `--limit`; it skips finished channels).
  - Progress: 149 of 392 crawled by Dec 2 evening (288,538 shorts). That run then crashed on a
    network timeout (before the retry fix below). Expect several days of quota.
  - **If channels are trimmed later:** `youtube-match` still tags every crawled channel. It needs to
    filter by `keep` first.
- **Crawl:** `youtube_raw_videos.parquet` holds every upload of 180 s or less since July 2021
  (235,635 shorts from the first 100 channels, 2021-07-01 to 2026-12-02).
  - Views and likes are a snapshot from crawl time (they differ by crawl date; labels don't use them).
  - `youtube_crawled_channels.txt` lists finished channels, including ones with 0 shorts, so
    restarts don't re-crawl them.
  - Network errors: `_get` retries 6 times (waits 10 s up to 120 s). A channel that still fails
    is skipped, retried once at the end, and printed. Running the command again fills it in.
  - Player tagging runs automatically only when a crawl finishes without hitting the quota.
  - Volume grows fast: about 1.5k shorts (2021), 10k, 17.5k, 31k, 58k, then 117k (2026). So
    YouTube says little about 2021-23.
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
- **Other rules:**
  - Ignored phrases: "Hall of Fame", "Ford Field", "Taylor Swift".
  - A name that fits two players is dropped (the two Josh Johnsons).
  - Nicknames live in `NICKNAMES` (Tua, Dak, Lamar, MHJ, BTJ, JSN, ...).
- **After any edit here or in the tone lists:** run `reddit-recount` and `youtube-match`.

## Label definition (changed Dec 2)
- **Spikes:** each spike is log((this game's attention + 1) / (mean over his previous 4 games + 1)).
  - Wikipedia: mean daily views over the 3 days from game day.
  - Reddit: post-game mentions. Missing (not 0) unless both the r/nfl thread and his own team's
    thread have at least `REDDIT_MIN_THREAD_COMMENTS` = 20 comments. Real threads have 25+;
    missing ones are early bot threads (0-1) or a few clip posts. This covers about 3.8% of
    player-games, mostly r/buccaneers 2021-22, which had no post-game threads.
  - YouTube: Shorts naming him within 7 days.
  - The overall spike is the mean of the available ones. A reaction needs at least 1.5×.
  - The first version compared Wikipedia with the 14 days before the game, which flagged 72% of
    games: every game day looked like a spike.
- **Tone:** (positive − critical) / (positive + critical), over the comments and titles that use
  tone words.
  - It needs at least `MIN_TONED_ITEMS` = 3.
  - Dropped from the word lists Dec 4: "special" (special teams), "mid" (midfield), "interview"
    (post-game interview), and the play words "fumble(d)", "dropped" and "pick six", which leaked
    turnover stats into the label. Reddit critical words fell 25% and positive words 13%.
  - Above +0.2 is favorable, below −0.2 unfavorable. Mixed tone or too few items means no label
    (`MIXED_POLICY` = "drop").
  - The first version divided by all mentions, so almost nothing passed ±0.2.
- **Trial run on real data (Dec 2):**
  - Run into a scratch folder with partial Reddit. It ran end to end with no errors.
  - Labels: 27,258 none, 113 favorable, 106 unfavorable, 5,929 unlabeled.
  - The training years have only 1 favorable and 1 unfavorable until Reddit 2021-24 is collected
    (YouTube is sparse there), so its model scores mean nothing.
  - On the 2025 games with Reddit collected: about 3% favorable and 3.5% unfavorable.
  - Q6 (real data, preliminary): same-game R² 0.50 for fantasy vs. 0.32 for efficiency; about
    0.04 for both on the next game.

## Next steps
1. **Reddit is done, with the 4 audit fixes applied (Dec 4, 7:42 p.m.).** Checked afterwards:
   - All 1,538 games and 7,915 threads, each with `n_comments` and a raw file; no duplicates.
   - Vikings: 91 of 96 games have their Recap Thread, and 3 more have a "POSTGAME THREAD". Only
     `2025_12_MIN_GB` and `2026_02_MIN_CHI` have no Vikings thread, so they count as missing.
   - 59 of 3,076 team-games lack full Reddit coverage (28 are Bucs 2021-22).
   - YouTube was re-tagged with the new tone words: 74,729 shorts name 953 players.
   **Let the YouTube crawl finish** (244 of 392 channels on Dec 4): re-run `youtube-crawl` after
   each 2 a.m. Central quota reset until it stops listing skipped channels, then run
   `youtube-match` once more.
2. **Spot-check the tone keyword lists** (`src/text_tools.py`) against a few hundred real
   comments/titles. A sample spreadsheet for hand-labeling was offered. Then run
   `reddit-recount` and `youtube-match`.
3. **Decide the data cutoff for 2026 games.** The current data runs through Nov 30. Later games
   need the 2026 caches deleted, Reddit 2026 re-run, and a Wikipedia refresh.
4. **Wikipedia:** write the refresh mode and the redirect fix, and run them just before the final run.
5. **Final run:** `python run_pipeline.py` (full: 20 trials). Check the label balance, then run
   `make_charts.py` and `build_explorer.py --site`.
6. **Commit and push:** the Dec 2 code changes (collectors, `text_tools.py`, `labels.py`,
   `config.py`, `build_explorer.py`), then `docs/` after the final build.
7. **Write the report and poster.** A QR code to the Pages URL for the poster was offered.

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
  nflverse.
