"""Tone of one Reddit comment or YouTube title toward one player: VADER plus football rules.

VADER (Hutto & Gilbert, 2014) is a hand-rated word list with grammar rules: "not" flips or
weakens the next words, the part after "but" counts more, caps and "!" add emphasis. It is not
a trained model. Plain VADER misreads football talk, so for each comment and player:

  1. Player names become placeholder words (xplayer = him, xother = anyone else), so names that
     are ordinary words (Jordan Love, Jalen Hurts, Xavier Worthy) carry no tone.
  2. Only his part of the comment is scored: each clause naming him, plus the clauses after it
     until one names another player, a head coach, or a unit (defense, offense, O-line, run game,
     refs, play calling).
     "This offense is a disaster. Goff did what he could." gives Goff no tone.
  3. Football phrases become single marker words that carry a score, so VADER's negation and
     "but" rules still apply: "can't catch" / "can't read a defense" / "looked lost" are critical;
     "can't be tackled" / "nobody can cover him" / "he's HIM" / "proved them wrong" are praise.
  4. VADER's word list gets football overrides: our own words added, slang that VADER reads
     backwards flipped ("sick", "nasty", "destroys"), and result, injury and play words made
     neutral ("win", "lost", "injury", "missed", "offensive", "block"), so the score and the
     stats don't leak into the label. Conversation words ("yeah", "agree") and fillers ("like")
     are neutral too.

A comment counts as positive at COMMENT_TONE_CUT or above, critical at -COMMENT_TONE_CUT or below.
Still wrong: sarcasm, and "people said he was washed" claims without a clear phrase.
After editing anything here, run `collect_data.py reddit-recount` and `youtube-match`.
"""
import re
from functools import lru_cache

from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

import config

NEG = (r"(?:can'?t|cannot|couldn'?t|won'?t|wouldn'?t|doesn'?t|didn'?t|don'?t|isn'?t|wasn'?t|never"
       r"|unable to|not able to|no longer|failed to|fails to)")
HIM = r"(?:him|xplayer)"
STOP_VERBS = r"(?:stop|cover|guard|tackle|contain|catch|bring down|slow down|keep up with|handle)"
STOPPED = r"(?:stopped|covered|guarded|tackled|contained|caught|brought down|slowed down)"
SKILLS = (r"(?:catch(?!\s+(?:up|a break|on|covid))|hold onto (?:the )?(?:ball|football)|hang onto (?:the )?(?:ball|football)"
          r"|tackle|block|throw(?: a spiral| accurately| deep)?|read (?:a |the )?(?:defen[cs]es?|coverages?|blitz|field)"
          r"|see the field|get open|separate|get separation|protect the (?:ball|football)"
          r"|beat (?:press|man|zone|coverage|his man|anyone|anybody)|finish (?:runs|drives|plays)"
          r"|win (?:a game|games|a big game|big games|in the playoffs|his matchups?|one on one|1v1|1 on 1))")

# (pattern, marker word, score). Applied in order on lower-cased text: earlier rules win.
PHRASES = [
    # football terms made of scored words: neutral
    (r"\bsuper ?bowls?\b", "superbowl", 0.0),
    (r"\bspecial teams?\b", "specialteams", 0.0),
    (r"\bplay[- ]?call(?:ing|er|s)?\b", "playcalling", 0.0),
    (r"\barm talent\b", "armtalent", 0.0),   # "isn't elite in terms of arm talent" is not praise
    # sympathy is not criticism: "I feel bad for Lance", "poor guy"
    (r"\b(?:feel|feels|felt|feeling)\s+(?:so\s+|really\s+|kinda\s+|kind of\s+)?(?:bad|sorry|terrible|awful)\s+for\b", "xsympathy", 0.0),
    (r"\bpoor (?:guy|kid|dude|man|fella|lad|bastard)\b", "xsympathy", 0.0),
    # on the receiving end: "TEN was able to absolutely wreck Burrow" doesn't criticize Burrow
    (r"\b(?:destroy(?:s|ed|ing)?|wreck(?:s|ed|ing)?|demolish(?:es|ed|ing)?|crush(?:es|ed|ing)?|bod(?:y|ied)|smash(?:es|ed|ing)?"
     r"|pummel(?:s|ed|led|ing)?|batter(?:s|ed|ing)?|bull(?:y|ied)|manhandl(?:e|es|ed|ing)|sack(?:s|ed|ing)?|lit up|light up)\s+(?:xplayer|him)\b",
     "xvictim", 0.0),
    # barely enough is not praise: "Cousins wasn't good, but he was good enough"
    (r"\b(?:not|isn'?t|wasn'?t|ain'?t|never)\s+(?:\w+\s+)?good enough\b", "xnotgoodenough", -1.5),
    (r"\bgood enough\b", "xgoodenough", 0.0),
    # "needs to make better decisions" is criticism
    (r"\b(?:needs? to|has to|have to|had to|gotta|got to|must)\s+(?:\w+\s+){0,2}?(?:better|smarter)\b", "xneedsbetter", -1.5),
    # proving the doubters wrong -> praise (the "people said" cases that are easy to spot)
    (r"\bprov(?:ed|es|ing|en)\s+(?:\w+\s+){0,3}?wrong\b", "xprovedwrong", 2.5),
    (r"\b(?:silenc(?:ed|es|ing)|shut(?:ting)? up)\s+(?:all\s+)?(?:the\s+)?(?:critics|doubters|haters|everyone|people)\b", "xprovedwrong", 2.5),
    (r"\b(?:still got it|still has it|not washed|ain'?t washed|isn'?t washed|wasn'?t washed|so much for (?:him being )?washed)\b", "xprovedwrong", 2.5),
    (r"\bon fire\b", "xonfire", 2.5),
    # comparisons: "X would be better than him" criticizes him; "worse than him" praises him a little
    (r"\b(?:better|more \w+)\s+than\s+xplayer\b", "xworsethan", -2.0),
    (r"\bworse\s+than\s+xplayer\b", "xbetterthan", 1.5),
    (r"\b(?:not|never been|ain'?t|isn'?t|wasn'?t)\s+(?:a\s+)?(?:big\s+|huge\s+)?fan of\b", "xnotafan", -2.0),
    (r"\b(?:big|huge|biggest)\s+fan of\b", "xbigfan", 2.0),
    # nobody can stop him -> praise
    (rf"\b(?:nobody|no one|noone|no1)\s+(?:\w+\s+){{0,2}}?{STOP_VERBS}(?:s|ed)?\s+{HIM}\b", "xunstoppable", 2.5),
    (rf"\b{NEG}\s+(?:even\s+)?{STOP_VERBS}\s+{HIM}\b", "xunstoppable", 2.5),
    (rf"\b{NEG}\s+(?:even\s+)?be\s+{STOPPED}\b", "xunstoppable", 2.5),
    (r"\bun(?:stoppable|coverable|guardable|tackleable|tacklable)\b", "xunstoppable", 2.5),
    # he can't do his job -> criticism
    (rf"\b{NEG}\s+(?:even\s+)?(?:make a\s+)?{SKILLS}\b", "xcantplay", -2.0),
    (r"\blost (?:a|his) step\b", "xlost", -2.0),
    (r"\b(?:he'?s|he is|he was|is|was|looks?|looked|looking|seems?|seemed|so|completely|totally|absolutely|clearly)\s+lost\b"
     r"(?!\s+(?:for|to|with|in|on|the|a|his|this|that|our|their)\b)", "xlost", -2.0),   # not "lost for the season"
    (r"\bhappy feet\b", "xhappyfeet", -2.0),
    (r"\b(?:stares?|stared|staring) (?:down|at)\b", "xstaredown", -1.5),
    (r"\b(?:noodle|limp|weak|dead) arm\b", "xnoodlearm", -2.5),
    (r"\bdink(?:ing)? and dunk(?:ing)?\b", "xdinkdunk", -1.5),
    (r"\b(?:hands of stone|stone ?hands|brick ?hands|butter ?fingers|alligator arms?)\b", "xstonehands", -2.5),
    (r"\blazy (?:routes?|effort|running)\b", "xlazy", -2.0),
    (r"\b(?:non[- ]?factor|no[- ]show|non[- ]?existent|invisible|disappeared|ghosted)\b", "xinvisible", -2.0),
    (r"\b(?:below average|average at best|replacement level|mediocre at best|subpar|sub-par)\b", "xbelowavg", -2.0),
    (r"\babove average\b", "xaboveavg", 1.5),
    (r"\bgame manager\b", "xgamemanager", -1.0),
    (r"\bturnover(?:[- ]prone| machine)\b", "xturnovermachine", -2.0),
    (r"\b(?:washed(?: up)?|has[- ]been|fell off|falling off|over the hill|past his prime)\b", "xwashed", -2.5),
    (r"\b(?:bench\s+(?:him|xplayer|this guy|that guy|this dude|this bum)|should be benched|needs to be benched|deserves to be benched)\b", "xbenchhim", -2.5),
    (r"\b(?:cut|release|trade|move on from|get rid of)\s+(?:him|xplayer|this guy|that guy|this bum)\b", "xcuthim", -2.5),
    (r"\b(?:is|was|been|be|looks?|looked|so|pretty|kinda|kind of|very|just|straight|mega|super|lowkey|honestly)\s+mid\b", "xmid", -1.5),
    (r"\bcooked\s+(?:him|them|em|'em|his|the|that|every|everyone|everybody|dudes?|guys?|cbs?|corners?|safet\w+|defenders?|db?s?|lbs?)\b", "xcooking", 2.5),
    (r"\bcooking\b", "xcooking", 2.5),
    (r"\bcooked\b", "xcooked", -2.0),                 # "he's cooked" = done
    # praise
    (r"\b(?:he'?s|that'?s|is|was|bro'?s|dude'?s|man'?s)\s+(?:fucking\s+|fuckin\s+|fkn\s+|freaking\s+|just\s+|simply\s+|really\s+|actually\s+|literally\s+)?him\b", "xhim", 2.5),
    (r"\b(?:(?:he'?s|is|was|what|that)\s+(?:a\s+)?(?:dawg|dog)|(?:dawg|dog) in him)\b", "xdawg", 2.0),
    (r"\b(?:xplayer|he'?s|he is|he was|is|was)\s+(?:still\s+|just\s+|really\s+|fucking\s+)?the man\b(?!\s+(?:in|on|at|with|from|of|to|behind|who)\b)", "xtheman", 2.0),
    (r"\b(?:what a|hell of a|helluva)\s+(?:catch|throw|run|grab|play|game|performance|player|route|move|effort|day|season|dime|pass)\b", "xwhata", 2.5),
    (r"\binsane\s+(?:catch|throw|run|grab|play|route|speed|athlete|talent|game|move|cut|juke|effort|arm|accuracy|vision|hands|player)\b", "xwhata", 2.5),
    (r"\b(?:xplayer|he'?s|he is|he was)\s+(?:\w+\s+)?insane\b", "xinsane", 2.0),
    (r"\b(?:holy (?:shit|fuck|crap|cow|moly)|hell yeah|hell yes|fuck yeah|fuck yes|lfg|let'?s (?:fucking )?go+)\b", "xhype", 2.0),
    (r"\b(?:killed it|killing it|kills it|crushed it|crushing it|balled out|balling|ballin|went off|goes off|going off)\b", "xballed", 2.5),
    (r"\b(?:got|get|getting|was|were) (?:destroyed|demolished|bullied|manhandled|embarrassed)\b", "xgotbeat", -2.0),
    (r"\b(?:destroy(?:s|ed|ing)?|demolish(?:es|ed|ing)?|toast(?:s|ed|ing)|torch(?:es|ed|ing)?|smoked|burn(?:s|ed|t)|mossed|moss'?d)\b", "xtorched", 2.0),
    (r"\b(?:carried (?:us|the team|the offense|this team)|on his back|put the team on his back)\b", "xcarried", 2.5),
    (r"\b(?:built different|different breed|generational|cheat code|video game|real deal|franchise (?:qb|quarterback)"
     r"|(?:qb|wr|rb|te)1|top (?:\d+|five|three|ten) (?:qb|wr|rb|te|quarterback|receiver|back)"
     r"|matchup nightmare|difference maker|game[- ]?changer|ankle breaker|broke (?:his )?ankles|ice in his veins|ice cold"
     r"|cold[- ]blooded|clutch gene|is special|so special|he'?s special|special talent|special player)\b", "xbuilt", 2.5),
    (r"\b(?:bell ?cow|workhorse|play ?maker|deep threat|yac (?:monster|god|machine)|dimes?|dropping dimes|darts|on a rope|laser"
     r"|pocket presence|poise|poised|composed|stiff[- ]?arm(?:s|ed|ing)?|juk(?:e|es|ed|ing)|hurdl(?:e|es|ed|ing)|weapon|weapons)\b", "xskill", 2.0),
]
_PHRASES = [(re.compile(p), m) for p, m, _ in PHRASES]
HIM_CAPS = re.compile(r"\bHIM\b")    # "Bijan is HIM" (case matters: checked before lower-casing)
OR_EVEN = re.compile(r"\b((?:isn'?t|wasn'?t|not|never|ain'?t|aren'?t)\s+\w+)\s+or\s+(?:even\s+)?")  # "isn't elite or even above average"

# Emojis: VADER reads 😱 and 😭 as fear and sadness, but in highlight titles they mean amazement.
# Map the clear sports ones; drop the rest as ambiguous (😂 is often mockery).
EMOJI = {"🐐": " goat ", "🔥": " xonfire ", "🥶": " xbuilt ", "🤡": " clown ", "🗑": " trash ",
         "👎": " xthumbsdown ", "👏": " xclap ", "🙌": " xclap ", "💪": " xclap "}
_EMOJI_MAP = re.compile("|".join(map(re.escape, EMOJI)))
_EMOJI_DROP = re.compile("[\U0001F000-\U0001FAFF☀-➿⬀-⯿️‍]")

OURS = {   # single words; our keyword lists' phrases are rules above
    "fraud": -2.8, "exposed": -2.5, "overrated": -2.5, "bust": -2.5, "trash": -2.5, "garbage": -2.5,
    "choke": -2.5, "choked": -2.5, "benched": -2.0, "liability": -2.5, "bum": -2.5, "scrub": -2.0,
    "overpaid": -2.0, "elite": 2.5, "goat": 2.5, "mvp": 2.5, "underrated": 2.0, "unreal": 2.5,
    "beast": 2.5, "dominant": 2.5, "dominated": 2.5, "clutch": 2.5, "legend": 2.5, "incredible": 2.8,
    "superstar": 2.5, "stud": 2.5, "baller": 2.5, "breakout": 2.0, "masterclass": 2.5,
    # sports slang that VADER reads backwards or doesn't know
    "sick": 2.0, "nasty": 2.0, "filthy": 2.0, "savage": 1.5, "monster": 2.0, "electric": 2.0, "explosive": 2.0,
    "elusive": 1.5, "shifty": 1.5, "legit": 1.5, "mediocre": -2.0, "pedestrian": -1.5,
    "joke": -2.0, "clown": -2.0, "clowns": -2.0, "xthumbsdown": -1.5, "xclap": 1.0,
}
NEUTRAL = """
offense offensive offenses defense defensive defenses defender pressure pressured attack attacking block blocked blocking
safety safe penalty illegal bomb trap trapped fight fighting war battle strike crush crushed beaten beating challenge
challenged stop stopped stops drop forced cut hand clean hail prevent fire fired firing threat threats violent violence
aggressive aggressively kill killed killing killer dead
win won wins winner winning winnable defeat loss lost lose losing losses champion champions championship alive l w nfc afc
hurt hurts injury injured pain healthy miss missed misses missing questionable doubtful suffer suffers suffered suffering
torn broken ill pray prayers
free save saved pay paid luck lucky rigged chance chances help giving like play played plays playing super pretty special top
insane complimentary crazy ridiculous funny hilarious haters gg lol lmao lmfao haha god hell damn please
yeah yes yep yea nah ok okay sure true agree agreed fair honestly honest definitely clearly certainly truly seriously
straight hope hopefully hoping wish
""".split()
# Groups: football vocabulary; results; injuries ("hurts" is also Jalen Hurts); contracts and fillers
# ("pretty" makes "pretty bad" positive in plain VADER); ambiguous or mocking words; conversation
# words, which are about the comment above, not the player; wishes.

_vader = SentimentIntensityAnalyzer()
for _w in NEUTRAL:
    _vader.lexicon.pop(_w, None)
for _w, _s in OURS.items():
    _old = _vader.lexicon.get(_w)
    keep_old = _old is not None and (_old > 0) == (_s > 0) and abs(_old) > abs(_s)
    _vader.lexicon[_w] = _old if keep_old else _s
for _, _m, _s in PHRASES:
    _vader.lexicon[_m] = _s

# Clause boundaries: sentence ends, semicolons, a closing parenthesis, dashes, and "but / while / though".
# Not commas: they separate lists of players who share one verb ("Goff, Gibbs and LaPorta balled out"),
# and not an opening parenthesis: names in parentheses point back to the clause before them.
# The boundary stays with the clause before it, so VADER's "but" rule works when both halves are kept.
_CLAUSE = re.compile(r"((?<=[.!?;])\s+|\n+|\)|\s[-–—]\s|\s(?=(?:but|while|whereas|although|though)\b))", re.IGNORECASE)
UNITS = re.compile(r"\b(?:defen[cs]e|offen[cs]e|our d|the d|[od][- ]?line|offensive line|ol"
                   r"|run(?:ning)? game|ground game|pass(?:ing)? game|passing attack|refs?|referees?|officials?|officiating"
                   r"|oc|dc|coach(?:es|ing)?|play[- ]?call(?:ing|er|s)?|scheme|kicker|punter|front office|fo)\b", re.IGNORECASE)


@lru_cache(maxsize=4096)
def _names_regex(names):
    return re.compile(r"\b(?:" + "|".join(re.escape(n) for n in names) + r")\b", re.IGNORECASE)


def segment(text, spans, pid, other_names=()):
    """His part of a comment, names replaced (xplayer = him, xother = anyone else).
    spans: [(start, end, player_id)] for every player name in text (build_matcher's find).
    other_names: words for other people who are not players (the two head coaches' names)."""
    out, last = [], 0
    for s, e, p in sorted(spans):
        if s < last:                   # overlapping matches ("Jalen Hurts" and "Hurts"): keep the first
            continue
        out.append(text[last:s])
        out.append(" xplayer " if p == pid else " xother ")
        last = e
    out.append(text[last:])
    masked = "".join(out)
    if other_names:
        masked = _names_regex(tuple(other_names)).sub(" xother ", masked)
    parts = _CLAUSE.split(masked)
    keep, on = [], False
    for i in range(0, len(parts), 2):
        clause = "".join(parts[i:i + 2])       # the clause and the boundary after it
        if "xplayer" in clause:
            on = True
        elif "xother" in clause or UNITS.search(clause):
            on = False
        if on:
            keep.append(clause)
    return " ".join(keep)


def score(text):
    """VADER compound score, -1 (critical) to +1 (positive), for text already cut to his part."""
    text = _EMOJI_DROP.sub(" ", _EMOJI_MAP.sub(lambda m: EMOJI[m.group(0)], text))
    text = HIM_CAPS.sub(" xhim ", text).lower().replace("’", "'").replace("‘", "'")
    text = OR_EVEN.sub(r"\1 or not ", text)
    for rx, marker in _PHRASES:
        text = rx.sub(f" {marker} ", text)
    return _vader.polarity_scores(text)["compound"] if text.strip() else 0.0


def _flags(c):
    return c <= -config.COMMENT_TONE_CUT, c >= config.COMMENT_TONE_CUT, c


def tone_for(text, spans, pid, other_names=()):
    """(critical, positive, score) of one comment toward one player."""
    return _flags(score(segment(text, spans, pid, other_names)))


def title_tone(title, spans, pid, other_names=()):
    """(critical, positive, score) of a video title toward one player named in its title or
    description. Named in the title: his part of it. A title naming no one: all of it.
    A title naming only other players or head coaches (other_names, full names): no tone for him,
    so "Brian Daboll Is the NFL's BIGGEST FRAUD" says nothing about his quarterback."""
    named = {p for _, _, p in spans}
    if pid in named:
        return tone_for(title, spans, pid, other_names)
    if named or (other_names and _names_regex(tuple(other_names)).search(title)):
        return _flags(0.0)
    return _flags(score(title))
