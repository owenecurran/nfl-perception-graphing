"""Collect daily Wikipedia pageviews for each player.

Steps
1. Map players to English Wikipedia articles through Wikidata, using their
   Pro-Football-Reference IDs (falls back to ESPN IDs), then by searching their names.
   Every match is checked against the player's birth year (the article's "YYYY births"
   category), because several NFL players share names (Antonio Brown, Mike Williams, ...).
2. Pull daily pageviews (user traffic only, bots excluded) from the Wikimedia REST API.

Output: data/perception/wiki_daily.parquet with columns player_id, date, views.
Wikimedia asks every client to send a descriptive User-Agent with contact info.
"""
import re
import time
import unicodedata
import urllib.parse

import pandas as pd
import requests

import config

USER_AGENT = f"CSCI4521-final-project (student research; contact: {config.CONTACT_EMAIL})"
WIKIDATA_API = "https://www.wikidata.org/w/api.php"
SPARQL = "https://query.wikidata.org/sparql"
PAGEVIEWS = ("https://wikimedia.org/api/rest_v1/metrics/pageviews/per-article/"
             "en.wikipedia/all-access/user/{title}/daily/{start}/{end}")
SESSION = requests.Session()
SESSION.headers["User-Agent"] = USER_AGENT
SEARCH_PAUSE = 1.0        # seconds between name searches (Wikipedia throttles fast clients)
PAGEVIEW_PAUSE = 0.25     # seconds between pageview requests


def _get(url, params=None, tries=8):
    """GET that waits and retries when Wikimedia says slow down (HTTP 429) or is busy (503)."""
    wait = 5
    for _ in range(tries):
        r = SESSION.get(url, params=params, timeout=60)
        if r.status_code not in (429, 503):
            return r
        retry_after = r.headers.get("Retry-After", "")
        pause = int(retry_after) if retry_after.isdigit() else wait
        print(f"    Wikimedia asked us to slow down; waiting {pause}s")
        time.sleep(pause)
        wait = min(wait * 2, 120)
    return r


def find_property_id(label):
    """Look up a Wikidata property ID by its English label, e.g. 'Pro-Football-Reference.com player ID'."""
    r = _get(WIKIDATA_API, params={"action": "wbsearchentities", "type": "property",
                                          "search": label, "language": "en", "format": "json"})
    r.raise_for_status()
    hits = r.json().get("search", [])
    return hits[0]["id"] if hits else None


def map_ids_to_articles(external_ids, property_id, batch=200):
    """Return {external_id: enwiki article title} for IDs found on Wikidata."""
    out = {}
    ids = [i for i in pd.unique(pd.Series(external_ids).dropna())]
    for start in range(0, len(ids), batch):
        values = " ".join(f'"{i}"' for i in ids[start:start + batch])
        query = f"""
        SELECT ?ext ?article WHERE {{
          VALUES ?ext {{ {values} }}
          ?item wdt:{property_id} ?ext .
          ?article schema:about ?item ; schema:isPartOf <https://en.wikipedia.org/> .
        }}"""
        r = _get(SPARQL, params={"query": query, "format": "json"})
        r.raise_for_status()
        for row in r.json()["results"]["bindings"]:
            title = urllib.parse.unquote(row["article"]["value"].rsplit("/", 1)[-1])
            out[row["ext"]["value"]] = title
        time.sleep(1)
    return out


def _norm_id(x):
    """'16800.0' / 16800.0 / '16800' -> '16800' (rosters store ESPN ids differently by season)."""
    if x is None or (isinstance(x, float) and pd.isna(x)) or str(x).strip() in ("", "nan", "<NA>"):
        return None
    try:
        return str(int(float(x)))
    except ValueError:
        return str(x)


WIKI_API = "https://en.wikipedia.org/w/api.php"
POS_WORDS = {"QB": "quarterback", "RB": "running back", "WR": "wide receiver", "TE": "tight end"}


def _norm_name(s):
    """Letters only, accents and suffixes dropped: 'A. J. Brown', 'A.J. Brown' and 'AJ Brown'
    all become 'ajbrown' (Wikipedia writes initials with a space; nflverse doesn't)."""
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().lower()
    s = re.sub(r"\b(jr|sr|ii|iii|iv|v)\b", " ", s)
    return re.sub(r"[^a-z]", "", s)


BIRTH_CATEGORIES = "|".join(f"Category:{y} births" for y in range(1960, 2008))   # 48 (the API allows 50)


def _lookup(titles):
    """{title: (the article it leads to, or None if there's no such page; set of birth years)}.
    Follows redirects (renamed articles); birth years come from the 'YYYY births' category, and an
    empty set means none was found (e.g. a disambiguation page). 50 titles per request."""
    out, titles = {}, list(dict.fromkeys(titles))
    for i in range(0, len(titles), 50):
        if i:
            time.sleep(SEARCH_PAUSE)
        chunk = titles[i:i + 50]
        r = _get(WIKI_API, params={"action": "query", "format": "json", "prop": "categories", "redirects": 1,
                                   "titles": "|".join(t.replace("_", " ") for t in chunk),
                                   "clcategories": BIRTH_CATEGORIES, "cllimit": "max"})
        r.raise_for_status()
        q = r.json().get("query", {})
        alias = {m["from"]: m["to"] for k in ("normalized", "redirects") for m in q.get(k, [])}
        pages = {p["title"]: p for p in q.get("pages", {}).values()}
        for t in chunk:
            name = t.replace("_", " ")
            for _ in range(3):                     # title -> normalized title -> redirect target
                name = alias.get(name, name)
            p = pages.get(name)
            if p is None or "missing" in p or "invalid" in p:
                out[t] = (None, set())
            else:
                out[t] = (p["title"], {int(c["title"].split(":", 1)[1].split()[0]) for c in p.get("categories", [])})
    return out


def _birth_years(titles):
    """{title: set of birth years} (see _lookup)."""
    return {t: years for t, (_, years) in _lookup(titles).items()}


def _close(years, birth_year):
    """Same person? Sources sometimes disagree on a birth year by one, so allow that."""
    return any(abs(y - birth_year) <= 1 for y in years)


def _title_year(title):
    """1984 for 'Mike_Williams_(wide_receiver,_born_1984)' or 1970 for '..._born_July_1970)', else None."""
    m = re.search(r"born[ _](?:[A-Za-z]+[ _])?(\d{4})", title)
    return int(m.group(1)) if m else None


def _title_conflict(title, birth_year):
    """True when the title itself names a different birth year."""
    y = _title_year(title)
    return y is not None and abs(y - birth_year) > 1


def _pick(titles, pos_word):
    """Prefer '(quarterback)' / '(American football)' / '(..., born 1994)' titles, then a bare name."""
    for t in titles:
        paren = re.search(r"\((.*)\)$", t)
        if paren and any(w and w in paren.group(1).lower() for w in (pos_word, "football", "born")):
            return t
    return next((t for t in titles if "(" not in t), None)


def _by_year(titles, years, birth_year, pos_word):
    """The title whose article has his birth year (exact first, then off by one), else None."""
    for group in ([t for t in titles if birth_year in years[t]], [t for t in titles if _close(years[t], birth_year)]):
        if group:
            return _pick(group, pos_word) or group[0]
    return None


def search_article(names, position=None, birth_year=None):
    """Find a player's English Wikipedia article, trying each spelling in `names` in turn.
    With his birth year known, first looks the name up directly as a title ('Name', 'Name
    (American football)', 'Name (wide receiver)'), following redirects, and takes a page with
    that birth year. Otherwise it searches name + position and keeps results whose title is the
    name, rejecting articles about someone born in another year (players can share a name)."""
    pos_word = POS_WORDS.get(position, "")
    names = [names] if isinstance(names, str) else names
    for k, name in enumerate(dict.fromkeys(n.strip() for n in names if isinstance(n, str) and n.strip())):
        if k:
            time.sleep(SEARCH_PAUSE)
        if birth_year:          # catches renamed articles and '(American football)' pages directly
            found = _lookup([name, f"{name} (American football)"] + ([f"{name} ({pos_word})"] if pos_word else []))
            years = {art: ys for art, ys in found.values() if art}
            t = _by_year(list(years), years, birth_year, pos_word)
            if t:
                return t.replace(" ", "_")
            time.sleep(SEARCH_PAUSE)
        r = _get(WIKI_API, params={"action": "query", "list": "search", "format": "json", "srlimit": 10,
                                   "srsearch": f'"{name}" {pos_word} American football'})
        r.raise_for_status()
        hits = [h["title"] for h in r.json().get("query", {}).get("search", [])]
        exact = [t for t in hits if _norm_name(re.sub(r"\s*\(.*\)$", "", t)) == _norm_name(name)]
        if exact and birth_year:
            years = _birth_years(exact)
            t = _by_year(exact, years, birth_year, pos_word)
            if t:
                return t.replace(" ", "_")
            exact = [t for t in exact if not years[t] and not _title_conflict(t, birth_year)]
        t = _pick(exact, pos_word)
        if t:
            return t.replace(" ", "_")
    return None


def _name_variants(row):
    """Spellings to try: the name he goes by (player stats: Tank Dell, Gabe Davis), roster full
    name, 'football name' + last name, legal first + last name, each also with spaced initials
    ('A. J. Brown', as Wikipedia writes them)."""
    last, names = row.get("last_name"), [row.get("display_name"), row.get("full_name")]
    for first in (row.get("football_name"), row.get("first_name")):
        if isinstance(first, str) and isinstance(last, str):
            names.append(f"{first} {last}")
    out = []
    for n in names:
        if isinstance(n, str) and n.strip():
            out += [n.strip(), re.sub(r"^([A-Z])\.?\s?([A-Z])\.?\s", r"\1. \2. ", n.strip())]
    return list(dict.fromkeys(out))


def _birth_year_map(rosters):
    """gsis_id -> birth year, from the nflverse rosters."""
    if "birth_date" not in rosters:
        return {}
    b = rosters.dropna(subset=["birth_date"]).drop_duplicates("gsis_id").set_index("gsis_id")["birth_date"]
    return {g: int(y) for g, y in pd.to_datetime(b, errors="coerce").dt.year.items() if pd.notna(y)}


def _wikidata_works(prop):
    """Known-answer check: Tom Brady's PFR id should map to his article."""
    try:
        return "Brady" in (map_ids_to_articles(["BradTo00"], prop).get("BradTo00") or "")
    except Exception as err:                       # the query service refused or errored
        print(f"  Wikidata check failed: {err}")
        return False


def build_player_articles(rosters, names=None):
    """rosters: nflverse weekly rosters (gsis_id, pfr_id, espn_id, names, position, birth_date).
    names: optional {player_id: the name he goes by} from player stats.
    Returns player_id -> article title. Wikidata (by PFR id) first, then name search for the rest."""
    names = names or {}
    cols = [c for c in ("gsis_id", "pfr_id", "espn_id", "full_name", "football_name", "first_name",
                        "last_name", "position") if c in rosters]
    ids = rosters[cols].drop_duplicates("gsis_id")
    birth = _birth_year_map(rosters)
    titles = {}
    pfr_prop = find_property_id("Pro-Football-Reference.com player ID")
    if pfr_prop and not _wikidata_works(pfr_prop) and pfr_prop != "P3561" and _wikidata_works("P3561"):
        pfr_prop = "P3561"
    ok = bool(pfr_prop) and _wikidata_works(pfr_prop)
    print(f"  Wikidata property for PFR ids: {pfr_prop} ({'works' if ok else 'not working, using name search'})")
    if ok:
        pfr_map = map_ids_to_articles(ids["pfr_id"], pfr_prop)
        titles.update({g: pfr_map[p] for g, p in zip(ids["gsis_id"], ids["pfr_id"]) if p in pfr_map})
        print(f"  matched {len(titles)} players through Wikidata")
    missing = ids[~ids["gsis_id"].isin(titles)]
    espn_prop = find_property_id("ESPN.com NFL athlete ID")
    print(f"  Wikidata property for ESPN ids: {espn_prop}")
    if espn_prop and len(missing):
        espn_ids = missing["espn_id"].map(_norm_id)
        espn_map = map_ids_to_articles(espn_ids, espn_prop)
        titles.update({g: espn_map[e] for g, e in zip(missing["gsis_id"], espn_ids) if e in espn_map})
    # Name search for everyone still missing
    missing = ids[~ids["gsis_id"].isin(titles)]
    if "full_name" in missing and len(missing):
        print(f"  searching Wikipedia by name for {len(missing)} players ...")
        found = 0
        for n, row in enumerate(missing.to_dict("records"), 1):
            g = row["gsis_id"]
            try:
                t = search_article(_name_variants({**row, "display_name": names.get(g)}), row.get("position"), birth.get(g))
            except Exception as err:
                print(f"    search failed for {row.get('full_name')}: {err}")
                t = None
            if t:
                titles[g] = t
                found += 1
            time.sleep(SEARCH_PAUSE)
            if n % 200 == 0:
                print(f"    {n}/{len(missing)} searched, {found} found")
    print(f"Matched {len(titles)} of {len(ids)} players to Wikipedia articles")
    return titles


def fetch_pageviews(title, start="20210701", end=None):
    end = end or pd.Timestamp.today().strftime("%Y%m%d")
    url = PAGEVIEWS.format(title=urllib.parse.quote(title.replace(" ", "_"), safe=""),
                           start=start, end=end)
    r = _get(url)
    if r.status_code == 404:
        return pd.DataFrame(columns=["date", "views"])
    r.raise_for_status()
    items = r.json().get("items", [])
    return pd.DataFrame({"date": pd.to_datetime([i["timestamp"][:8] for i in items]),
                         "views": [i["views"] for i in items]})


def collect(player_ids, rosters, start="20210701", end=None, limit=None, names=None):
    """Pull pageviews for the given players and save them. Safe to re-run: skips done players.
    names: optional {player_id: the name he goes by} (player stats), tried first when searching."""
    out_path = config.PERCEPTION_DIR / "wiki_daily.parquet"
    done = pd.read_parquet(out_path) if out_path.exists() else pd.DataFrame(
        columns=["player_id", "date", "views"])
    if limit:                                   # quick test: match only a few players
        player_ids = list(pd.unique(pd.Series(list(player_ids))))[:limit]
    titles_path = config.PERCEPTION_DIR / "wiki_titles.csv"
    cached = (pd.read_csv(titles_path).dropna().set_index("player_id")["title"].to_dict()
              if titles_path.exists() else {})
    wanted = set(player_ids)
    known = {p: t for p, t in cached.items() if p in wanted}
    # Re-check saved matches against birth years: an article about someone born in another year is
    # a different player with the same name (Antonio Brown born 1978, not the one born 1988).
    birth = _birth_year_map(rosters)
    check = {p: t for p, t in known.items() if p in birth}
    if check:
        years = _birth_years(list(check.values()))
        wrong = {p for p, t in check.items()
                 if (years[t] and not _close(years[t], birth[p])) or _title_conflict(t, birth[p])}
        print(f"  checked {len(check)} saved matches against birth years: {len(wrong)} were the wrong person")
        if wrong:
            known = {p: t for p, t in known.items() if p not in wrong}
            cached = {p: t for p, t in cached.items() if p not in wrong}
            done = done[~done["player_id"].isin(wrong)]       # those pageviews were the other person's
    still = [p for p in player_ids if p not in known]
    if known:
        print(f"  {len(known)} players already matched to articles; matching the other {len(still)}")
    titles = {**known, **(build_player_articles(rosters[rosters["gsis_id"].isin(still)], names) if still else {})}
    # save every match ever found, not just this run's players, so a --limit test can't shrink the cache
    pd.Series({**cached, **titles}, name="title").rename_axis("player_id").to_csv(titles_path)
    frames = [done]
    have = set(done["player_id"])             # built once: the file has millions of rows
    todo = [p for p in titles if p not in have][:limit]
    for n, pid in enumerate(todo, 1):
        pv = fetch_pageviews(titles[pid], start, end)
        pv["player_id"] = pid
        frames.append(pv)
        time.sleep(PAGEVIEW_PAUSE)           # stay well under the API's rate limit
        if n % 100 == 0:                     # checkpoint
            pd.concat(frames, ignore_index=True).to_parquet(out_path, index=False)
            print(f"  pageviews: {n}/{len(todo)} players")
    result = pd.concat(frames, ignore_index=True)
    result.to_parquet(out_path, index=False)
    return result
