"""Project-wide settings: seasons, splits, thresholds and paths.

Change values here rather than inside the modules so every stage agrees.
"""
from math import log
from pathlib import Path

# ---------------------------------------------------------------- seasons
SEASONS = [2021, 2022, 2023, 2024, 2025, 2026]   # Shorts exist from 2021 on
TRAIN_SEASONS = [2021, 2022, 2023]
VAL_SEASONS = [2024]
TEST_SEASONS = [2025, 2026]
POSITIONS = ["QB", "RB", "WR", "TE"]
# Data cutoff (moved Dec 15 from week 14, for the poster deadline): 2026 stops after week 13
# (last game Mon Dec 7), even if a later download has more weeks, so every source covers the
# same games. On Dec 15 week 14 was still incomplete in PFR advstats, ff_opportunity and FTN.
LAST_WEEK = {2026: 13}

# ---------------------------------------------------------------- paths
ROOT = Path(__file__).resolve().parent
RAW_DIR = ROOT / "data" / "raw"                # cached nflverse downloads
PERCEPTION_DIR = ROOT / "data" / "perception"  # collector outputs (Wikipedia, Reddit, YouTube)
PROCESSED_DIR = ROOT / "data" / "processed"    # player-game table, labels
OUTPUT_DIR = ROOT / "outputs"                  # metrics, predictions, analysis tables
for _d in (RAW_DIR, PERCEPTION_DIR, PROCESSED_DIR, OUTPUT_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------- surprise (Q3, Q4)
MIN_PRIOR_GAMES = 3          # games needed before a player gets a surprise score
SURPRISE_Z = 1.5             # |z| at or above this = "unexpected"
AS_EXPECTED_Z = 0.5          # |z| below this = comparison group

# ---------------------------------------------------------------- perception label
SPIKE_THRESHOLD = log(1.5)   # combined spike below ~1.5x his previous games = "no notable reaction"
TONE_MARGIN = 0.2            # net tone above +0.2 favorable, below -0.2 unfavorable
COMMENT_TONE_CUT = 0.3       # one comment/title counts as positive at >= +0.3, critical at <= -0.3
                             # (VADER + football rules, src/football_tone.py)
MIN_TONED_ITEMS = 3          # comments + titles with a clear tone needed to judge tone
MIN_TONE_ITEMS = 5           # comments + titles naming him needed for the off-field share flag
MIXED_POLICY = "drop"        # spike with tone between -0.2 and +0.2: "drop" or "none"
WIKI_WINDOW_DAYS = 3         # days from game day counted for the Wikipedia spike
WIKI_BASELINE_DAYS = 14      # days before kickoff: median = his usual views (a model feature)
YT_WINDOW_DAYS = 7           # days from game day counted for YouTube Shorts
BASELINE_GAMES = 4           # previous games: baseline for the Wikipedia, Reddit and YouTube spikes
LABELS = {0: "none", 1: "favorable", 2: "unfavorable"}

# ---------------------------------------------------------------- news flags (Q4, Q5)
SNAP_LIMIT_FRACTION = 0.6    # snap share under 60% of his normal share
SNAP_LIMIT_MIN_BASELINE = 0.5  # only regulars (normally on the field for 50%+ of snaps)
WIKI_PREGAME_SPIKE = log(2)  # pageviews in 3 days before kickoff > 2x his median
OFFFIELD_SHARE = 0.25        # >25% of his titles/mentions use off-field words
TRADE_WINDOW_DAYS = 7

# Clutch moments: the last 5 minutes of the 4th quarter or overtime, in a one-score game
CLUTCH_SECONDS = 300
CLUTCH_MARGIN = 8
KEY_PLAY_WPA = 0.08           # a play that moved win probability 8+ points shows as a key play

# ---------------------------------------------------------------- modeling
RANDOM_SEED = 4521
N_TUNING_TRIALS = 20         # random-search trials per model and feature group
BOOTSTRAP_REPS = 1000

# ---------------------------------------------------------------- collectors
CONTACT_EMAIL = "curra188@umn.edu"   # put your email here: Wikimedia asks API users for a contact
REDDIT_MAX_COMMENTS = 2000             # per post-game thread (oldest first); None = every comment
# A post-game thread with fewer comments counts as missing, not as a quiet game. Real threads have
# 25+ (the smallest r/nfl one has 35); missing ones are a bot thread posted hours early (0-1) or a
# few clip posts (0-11). Checked Dec 4 on all 2021-26 games.
REDDIT_MIN_THREAD_COMMENTS = 20
