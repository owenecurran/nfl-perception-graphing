"""Keyword tone scoring and player-name matching for Reddit comments and YouTube titles.

The word lists are hand-built (no pre-trained models, per the course rules).
Check them against ~300 hand-labeled titles/comments and edit as needed.
"""
import re
from collections import Counter

import pandas as pd

CRITICAL_WORDS = [
    "fraud", "washed", "exposed", "overrated", "bust", "trash", "garbage", "terrible", "awful",
    "choke", "choked", "benched", "bench him", "cut him", "liability", "worst", "embarrassing",
    "disaster", "cooked", "fell off", "falling off", "disappointing", "disappointment", "can't catch",
]
POSITIVE_WORDS = [
    "elite", "goat", "mvp", "underrated", "insane", "unreal", "beast", "dominant", "dominated",
    "clutch", "legend", "incredible", "amazing", "superstar", "stud", "baller", "cooking",
    "that's him", "league winner", "breakout", "masterclass",
]
OFFFIELD_WORDS = [
    "arrest", "arrested", "suspension", "suspended", "lawsuit", "contract", "extension", "holdout",
    "trade request", "traded", "girlfriend", "wife", "wedding", "engaged", "dating", "commercial",
    "podcast", "music video", "met gala", "taylor swift", "charged", "court", "police",
]
# Removed Dec 4 after checking the Reddit comments:
#   "special"   mostly "special teams"           "mid"        mostly "midfield", "mid-season"
#   "interview" mostly the post-game interview   "fumble(d)", "dropped", "pick six": they describe
#   a play, not a reaction, so they leaked turnover stats into the label.
# Words like "best", "great" or "done" are common but ambiguous; add them only if the
# hand-labeled check shows they help.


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
    # "nickname": "full name as in nflverse player_display_name" (Jr./Sr./III can be left off);
    # extend as needed. Used only when that player is in the roster being matched.
    "cmc": "Christian McCaffrey",
    "puka": "Puka Nacua",
    "saquon": "Saquon Barkley",
    "kelce": "Travis Kelce",
    "jjettas": "Justin Jefferson",
    "ja'marr": "Ja'Marr Chase",
    "mahomes": "Patrick Mahomes",
    "tua": "Tua Tagovailoa",
    "dak": "Dak Prescott",
    "lamar": "Lamar Jackson",
    "kyler": "Kyler Murray",
    "deebo": "Deebo Samuel",
    "bijan": "Bijan Robinson",
    "ceedee": "CeeDee Lamb",
    "tyreek": "Tyreek Hill",
    "jsn": "Jaxon Smith-Njigba",
    "amon-ra": "Amon-Ra St. Brown",
    "arsb": "Amon-Ra St. Brown",
    "mhj": "Marvin Harrison Jr.",
    "btj": "Brian Thomas Jr.",
}

# "Marvin Harrison Jr." -> "Marvin Harrison". People rarely type the suffix, and a key ending in
# "." never matched at all before (a word boundary can't follow a period).
_SUFFIX = re.compile(r"\s+(?:jr|sr|ii|iii|iv|v)\.?$", re.IGNORECASE)
# Last names that are also everyday words ("would love to see...", "that hurts", "let him cook",
# "pass rush"). On their own they only count when written Capitalized or ALL CAPS. Picked by
# checking which last names showed up mostly in lowercase in the 2025-26 Reddit comments.
WORD_NAMES = {
    "love", "hurts", "cook", "cooks", "young", "chase", "lock", "long", "white", "black", "green",
    "gray", "strange", "likely", "worthy", "downs", "rush", "lane", "swift", "hill", "hunt", "rice",
    "price", "bell", "ward", "dart", "hunter", "golden", "fields", "hall", "mills", "little",
    "small", "strong", "pierce", "king", "blue", "burden", "horn", "best", "banks", "page", "hope",
    "early", "cash", "case", "power", "means", "west", "wise", "knight", "moss", "reed", "penny",
    "bush", "mack", "story", "rivers", "bond", "sermon",
}
NEVER_ALONE = {"washington"}        # usually the team, not Malik / Mike Washington
SHORT_LAST_OK = {"nix"}             # 3-letter last names are skipped ("Fox", "Lee"), except these
# Capitalized phrases that contain a player's last name but aren't about him
_IGNORE = re.compile(r"hall of fame|ford field|taylor swift", re.IGNORECASE)


def _base_name(name):
    return _SUFFIX.sub("", str(name).strip())


def _name_keys(name):
    """Ways a full name gets typed: as listed, without periods ("AJ Brown", "Amon-Ra St Brown"),
    without apostrophes ("Jamarr Chase"), and with spaced initials ("A. J. Brown")."""
    base = _base_name(name)
    first, _, rest = base.partition(" ")
    forms = {base}
    if rest and re.fullmatch(r"(?:[A-Z]\.?){2}", first):          # A.J. / AJ / DK / T.J.
        a, b = first.replace(".", "")
        forms |= {f"{a}{b} {rest}", f"{a}.{b}. {rest}", f"{a}. {b}. {rest}"}
    forms |= {f.replace(".", "") for f in forms} | {f.replace("'", "") for f in forms}
    return {f.lower().strip() for f in forms if f.strip()}


def _compile_names(keys, flags=0):
    escaped = sorted((re.escape(k) for k in keys), key=len, reverse=True)
    # (?<!\w) / (?!\w) instead of \b, so keys may start or end with "." or "'"
    return re.compile(r"(?<!\w)(" + "|".join(escaped) + r")(?!\w)", flags)


def build_matcher(players, allow_last_name=True, exclude_last=(), others=None):
    """Build a regex matcher for a set of players.

    players: DataFrame with columns player_id, player_display_name (one game's two rosters,
    or one team's roster inside its own subreddit). Last names are used only when they are
    unique within `players`, which is why per-game or per-team rosters work best.
    exclude_last: last names never matched alone (e.g. the two head coaches: "Ben Johnson"
    is not Roschon Johnson). A name or nickname that fits two players is dropped.
    others: same columns, people who are around the game but not counted (teammates who were
    inactive or on injured reserve). Their names take part in the uniqueness checks, and text
    about them matches nobody: "Rodgers" in 2021_09_GB_KC meant Aaron (out with COVID), not Amari.
    Returns a function text -> set of player_ids mentioned.
    """
    players = players.drop_duplicates("player_id")
    tracked = set(players["player_id"])
    if others is not None and len(others):
        others = others[~others["player_id"].isin(tracked)]
        players = pd.concat([players, others[["player_id", "player_display_name"]]]).drop_duplicates("player_id")
    names = dict(zip(players["player_id"], players["player_display_name"].astype(str)))
    lasts = {pid: _base_name(n).split()[-1].lower() for pid, n in names.items() if _base_name(n)}
    last_counts = Counter(lasts.values())
    exclude = {str(e).lower() for e in exclude_last} | NEVER_ALONE
    nicks = {}
    for nick, full in NICKNAMES.items():
        nicks.setdefault(_base_name(full).lower(), set()).add(nick)
    keys, word_keys = {}, {}                       # key -> player ids (case-insensitive / exact case)
    for pid, name in names.items():
        for k in _name_keys(name) | nicks.get(_base_name(name).lower(), set()):
            keys.setdefault(k, set()).add(pid)
        last = lasts.get(pid)
        if (allow_last_name and last and last_counts[last] == 1 and last not in exclude
                and (len(last) >= 4 or last in SHORT_LAST_OK)):
            if last in WORD_NAMES:
                for form in (last.capitalize(), last.upper()):
                    word_keys.setdefault(form, set()).add(pid)
            else:
                keys.setdefault(last, set()).add(pid)
    keys = {k: ids.pop() for k, ids in keys.items() if len(ids) == 1}
    word_keys = {k: ids.pop() for k, ids in word_keys.items() if len(ids) == 1}
    keys = {k: pid for k, pid in keys.items() if pid in tracked}            # `others` match nobody
    word_keys = {k: pid for k, pid in word_keys.items() if pid in tracked}
    if not keys and not word_keys:
        return lambda text: set()
    regex = _compile_names(keys, re.IGNORECASE) if keys else None
    word_regex = _compile_names(word_keys) if word_keys else None

    def match(text):
        text = _IGNORE.sub(" ", str(text or "").replace("’", "'").replace("‘", "'"))
        found = {keys.get(m.lower()) for m in regex.findall(text)} if regex else set()
        if word_regex:
            found |= {word_keys.get(m) for m in word_regex.findall(text)}
        return found - {None}

    return match
