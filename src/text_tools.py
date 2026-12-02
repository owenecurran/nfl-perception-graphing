"""Keyword tone scoring and player-name matching for Reddit comments and YouTube titles.

The word lists are hand-built (no pre-trained models, per the course rules).
Check them against ~300 hand-labeled titles/comments and edit as needed.
"""
import re

CRITICAL_WORDS = [
    "fraud", "washed", "exposed", "overrated", "bust", "trash", "garbage", "terrible", "awful",
    "choke", "choked", "benched", "bench him", "cut him", "liability", "mid", "fumble", "fumbled",
    "pick six", "pick-six", "dropped", "worst", "embarrassing", "disaster", "cooked",
    "fell off", "falling off", "disappointing", "disappointment", "can't catch",
]
POSITIVE_WORDS = [
    "elite", "goat", "mvp", "underrated", "insane", "unreal", "beast", "dominant", "dominated",
    "clutch", "legend", "incredible", "amazing", "superstar", "stud", "baller", "cooking",
    "that's him", "league winner", "breakout", "masterclass", "special",
]
# Words like "best", "great", "mid" or "done" are common but ambiguous; add them only if the
# hand-labeled check shows they help.
OFFFIELD_WORDS = [
    "arrest", "arrested", "suspension", "suspended", "lawsuit", "contract", "extension", "holdout",
    "trade request", "traded", "girlfriend", "wife", "wedding", "engaged", "dating", "commercial",
    "podcast", "interview", "music video", "met gala", "taylor swift", "charged", "court", "police",
]


def _compile(words):
    escaped = sorted((re.escape(w) for w in words), key=len, reverse=True)
    return re.compile(r"\b(" + "|".join(escaped) + r")\b", re.IGNORECASE)


_CRIT = _compile(CRITICAL_WORDS)
_POS = _compile(POSITIVE_WORDS)
_OFF = _compile(OFFFIELD_WORDS)


def tone(text):
    """Return (critical, positive, offfield) booleans for one comment or title."""
    text = text or ""
    return bool(_CRIT.search(text)), bool(_POS.search(text)), bool(_OFF.search(text))


# ------------------------------------------------------------------ name matching
NICKNAMES = {
    # "nickname": "full name as in nflverse player_display_name"; extend as needed
    "cmc": "Christian McCaffrey",
    "puka": "Puka Nacua",
    "saquon": "Saquon Barkley",
    "kelce": "Travis Kelce",
    "jjettas": "Justin Jefferson",
    "ja'marr": "Ja'Marr Chase",
    "mahomes": "Patrick Mahomes",
}


def build_matcher(players, allow_last_name=True):
    """Build a regex matcher for a set of players.

    players: DataFrame with columns player_id, player_display_name (one game's two rosters,
    or one team's roster inside its own subreddit). Last names are used only when they are
    unique within `players`, which is why per-game or per-team rosters work best.
    Returns a function text -> set of player_ids mentioned.
    """
    players = players.drop_duplicates("player_id")
    patterns = {}
    last_counts = players["player_display_name"].str.split().str[-1].str.lower().value_counts()
    for pid, name in zip(players["player_id"], players["player_display_name"]):
        keys = {name.lower()}
        last = name.split()[-1].lower()
        if allow_last_name and last_counts.get(last, 0) == 1 and len(last) >= 4:
            keys.add(last)
        for nick, full in NICKNAMES.items():
            if full.lower() == name.lower():
                keys.add(nick)
        for k in keys:
            patterns[k] = pid
    if not patterns:
        return lambda text: set()
    regex = _compile(list(patterns))

    def match(text):
        return {patterns[m.lower()] for m in regex.findall(text or "") if m.lower() in patterns}

    return match
