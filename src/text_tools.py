"""Player-name matching and keyword flags for Reddit comments and YouTube titles.

Since Dec 5 the critical/positive tone of the label comes from src/football_tone.py (VADER plus
football rules, scored per player). Here, OFFFIELD_WORDS still drive the off-field flag;
CRITICAL_WORDS / POSITIVE_WORDS are the first keyword method, kept for comparison in the report.
The word lists are hand-built (no pre-trained models, per the course rules).
"""
import re
from collections import Counter
from difflib import SequenceMatcher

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
    """Return (critical, positive, offfield) keyword booleans for one comment or title.
    The collectors use only offfield from here; tone comes from football_tone.tone_for."""
    text = text or ""
    return bool(_CRIT.search(text)), bool(_POS.search(text)), bool(_OFF.search(text))


# ------------------------------------------------------------------ betting talk
# Analysis only: never part of the label or the model inputs.
# Terms that mean betting on their own. Left out on purpose: "bet" ("I bet he's hurt"), "lock",
# "cover" (coverage), "spread" ("spread the field"), "line" (O-line), "odds" ("against all
# odds"), "vegas" (the Raiders), "units" (special teams), "caesars" (the Superdome),
# "over"/"under" alone. "leg" and "prop(s)" are checked in context below.
BETTING_WORDS = [
    "parlay", "parlays", "sgp", "sgps", "same game parlay", "teaser", "anytime td", "anytime tds",
    "anytime touchdown", "atd", "over/under", "o/u", "ats",
    "against the spread", "covered the spread", "cover the spread", "moneyline", "money line",
    "sportsbook", "sportsbooks", "the books", "bookie", "fanduel", "draftkings", "betmgm",
    "espn bet", "bet365", "prizepicks", "underdog fantasy", "my bet", "my bets", "bet slip",
    "betslip", "my ticket", "my slip", "bettors", "sports betting", "gambling", "gamblers",
    "odds boost", "boosted odds", "cash out", "cashed out", "ticket cashed", "cashed my",
]
_BET = _compile(BETTING_WORDS)
# "the over" / "the under", but not "the over-the-shoulder catch" or "the under-thrown ball".
_OVER = re.compile(r"\bthe\s+(?:over|under)\b(?![-/']|\s+(?:the|thrown|throw|center|route))",
                   re.IGNORECASE)

# "prop" / "props": betting only in these phrases. "Props to him", "give him his props" are kudos.
_PROP = re.compile(
    r"\b(?:player|td|touchdown|yardage|yards|receiving|rushing|passing|reception|receptions|"
    r"anytime|sack|tackle|catch|catches|completion|completions|attempt|attempts)\s+props?\b"
    r"|\bprops?\s+(?:bets?|lines?|hit|hits|cashed|busted|bust|missed|parlay|sgp)\b"
    r"|\b(?:over|under)\s+(?:on\s+)?(?:his|the|my|her)\s+props?\b"
    r"|\b(?:his|the|my)\s+props?\s+(?:is|was|were|are)\s+(?:at|set)\b", re.IGNORECASE)

# "leg": betting on its own in these phrases ...
_LEG_SURE = re.compile(
    r"\b(?:\d+|two|three|four|five|six|seven|eight|nine|ten|twelve)[- ]?leg(?:ger)?s?\s+"
    r"(?:parlay|sgp|teaser|bet)"                                   # "6 leg parlay", "4-legger"
    r"|\b(?:\d+|two|three|four|five|six|seven|eight|nine|ten|twelve)[- ]?legger\b"
    r"|\blegs?\s+of\s+(?:my|the|a|his|this|that)\s+(?:parlay|sgp|teaser|bet|ticket|slip)\b"
    r"|\b(?:parlay|sgp|teaser|ticket|slip)\s+legs?\b"              # "parlay leg"
    r"|\bmy\s+(?:(?:last|final|only|first|second|third|1st|2nd|3rd|\d+th|one|lone)\s+)?leg\b"  # "he was my last leg"
    r"|\bone\s+leg\s+(?:away|short|from)\b"                        # "one leg away"
    r"|\bleg\s+(?:away|short)\b", re.IGNORECASE)
# ... and otherwise only next to a betting verb in the same clause ("the last leg hit"),
_LEG = re.compile(r"\b(?:last|final|other|only|first|second|third|1st|2nd|3rd|\d+th|the)\s+leg\b",
                  re.IGNORECASE)
_LEG_BET_VERB = re.compile(
    r"\b(?:hit|hits|hitting|cash|cashed|cashes|sweat|sweating|busted|bust|bricked|needed|need|"
    r"came through|come through|killed me|ruined|cost me|won me|screwed me|sold me)\b", re.IGNORECASE)
# ... and never when the clause is about a body ("his leg bent", "last legs", "leg drive").
_LEG_BODY = re.compile(
    r"\b(?:legs|injur\w*|hurt\w*|knee|ankle|hamstring|quad|calf|shin|foot|thigh|hip|groin|cramp\w*|"
    r"broke|broken|fracture\w*|cart|carted|trainer|tent|twist\w*|bent|rolled|landed|fell|"
    r"tackled?|mri|limp\w*|brace|leg drive|leg whip|sea legs|(?:in|to|on|at|by)\s+the\s+leg|"
    r"leg\s+of\s+(?:the\s+|this\s+|our\s+)?(?:season|year|trip|schedule|road|journey|playoff\w*))\b",
    re.IGNORECASE)
_BET_CLAUSE = re.compile(r"(?<=[.!?;])\s+|\n+|\s(?=but\b)", re.IGNORECASE)


def betting_terms(text):
    """The betting terms one comment or title uses (empty list: no betting talk)."""
    text = (text or "").replace("’", "'")
    found = [m.group(0).lower() for rx in (_BET, _OVER, _PROP, _LEG_SURE) for m in rx.finditer(text)]
    for clause in _BET_CLAUSE.split(text):
        if _LEG.search(clause) and _LEG_BET_VERB.search(clause) and not _LEG_BODY.search(clause):
            found.append(_LEG.search(clause).group(0).lower())
    return found


def betting(text):
    """True if the comment or title talks about betting."""
    return bool(betting_terms(text))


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

# Someone else's first name before his last name: "Zach Wilson" in a 2024 Jets thread is not
# Garrett Wilson, "Jerry Jones" is not Mac Jones, "Kylie Kelce" is not Travis Kelce. A last name
# alone is skipped when one Capitalized word comes right before it in mid-sentence, unless that
# word is his own first name (a short form: same first 3 letters or SHORT_FIRST; a misspelling:
# "Jackson" for Jaxson), another name, a team, a swear word or a nickname word. Runs of 3+
# Capitalized words are kept: lists without commas ("Mahomes Burrow Herbert Allen"), middle
# names, "Old Man Rodgers". Found from the hand-label check's "not him" rows (Dec 7).
_PREV_WORD = re.compile(r"(?<![A-Za-z'\-])([A-Z][a-z][A-Za-z'\-]*)[ \t]+$")
_CAP_BEFORE = re.compile(r"(?<![A-Za-z'\-])[A-Z][A-Za-z'\-.]*[ \t]+$")
SHORT_FIRST = {"mike": "michael", "bob": "robert", "bill": "william", "jim": "james", "tony": "anthony",
               "drew": "andrew", "jack": "john", "ted": "edward", "chuck": "charles", "dick": "richard",
               "rick": "richard", "zack": "zachary", "zach": "zachary", "kenny": "kenneth", "ken": "kenneth"}
_NOT_A_FIRST_NAME = {
    "fucking", "fuckin", "motherfucking", "fuck", "freaking", "frickin", "goddamn", "damn", "big", "lil",
    "young", "old", "prime", "rookie", "vintage", "peak", "playoff", "hollywood", "saint", "king", "mr", "mister",
    "sir", "lord", "uncle", "papa", "daddy", "baby", "god", "jesus", "christ", "peoples", "money",
    "trade", "cut", "bench", "start", "sit", "draft", "sign", "fire", "free", "pay", "extend", "go",
    "cardinals", "falcons", "ravens", "bills", "panthers", "bears", "bengals", "browns", "cowboys", "broncos",
    "lions", "packers", "texans", "colts", "jaguars", "jags", "chiefs", "raiders", "chargers", "rams",
    "dolphins", "vikings", "patriots", "pats", "saints", "giants", "jets", "eagles", "steelers", "niners",
    "seahawks", "buccaneers", "bucs", "titans", "commanders",
}


def _first_forms(first_names):
    """His first name(s) as lower-case words, with short forms: {"matthew", "mike", ...}."""
    out = {w.lower().replace(".", "") for w in first_names}
    out |= {short for short, full in SHORT_FIRST.items() if full in out}
    return out


def _someone_else(text, start, firsts, names):
    """True if the last name at text[start:] follows another person's first name ("Zach Wilson")."""
    m = _PREV_WORD.search(text, max(0, start - 40), start)
    if not m:
        return False
    before = text[:m.start(1)].rstrip(" \t")
    if not before or before[-1] in ".!?;:\n>*-•(\"“”[|/":     # the word starts a sentence, line or quote
        return False
    if _CAP_BEFORE.search(text, max(0, m.start(1) - 40), m.start(1)):   # 3+ Capitalized words in a row
        return False
    w = m.group(1).lower().replace("'", "")
    if w in _NOT_A_FIRST_NAME or w in names or w in firsts:
        return False
    return not any(w[:3] == f[:3] or SequenceMatcher(None, w, f).ratio() >= 0.7 for f in firsts if len(f) >= 3)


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
    Returns a function text -> set of player_ids mentioned. Its .find(text) gives
    (cleaned text, [(start, end, player_id)]) with the position of each name in the cleaned
    text, which src/football_tone.py needs to cut a comment into each player's part.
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
    regex = _compile_names(keys, re.IGNORECASE) if keys else None
    word_regex = _compile_names(word_keys) if word_keys else None
    firsts = {pid: _first_forms(_base_name(names[pid]).split()[:-1]) for pid in tracked}
    name_words = set(lasts.values()) | {k.replace("'", "") for k in keys if " " not in k}

    def find(text):
        text = _IGNORE.sub(" ", str(text or "").replace("’", "'").replace("‘", "'"))
        spans = [(m.start(1), m.end(1), keys.get(m.group(1).lower())) for m in regex.finditer(text)] if regex else []
        if word_regex:
            spans += [(m.start(1), m.end(1), word_keys.get(m.group(1))) for m in word_regex.finditer(text)]
        return text, [(s, e, p) for s, e, p in spans if p is not None
                      and not (text[s:e].lower() == lasts.get(p) and _someone_else(text, s, firsts[p], name_words))]

    def match(text):
        return {pid for _, _, pid in find(text)[1]}

    match.find = find
    return match
