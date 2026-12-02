"""Collect daily Wikipedia pageviews for each player.

Steps
1. Map players to English Wikipedia articles through Wikidata, using their
   Pro-Football-Reference IDs (falls back to ESPN IDs).
2. Pull daily pageviews (user traffic only, bots excluded) from the Wikimedia REST API.

Output: data/perception/wiki_daily.parquet with columns player_id, date, views.
Wikimedia asks every client to send a descriptive User-Agent with contact info.
"""
import time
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


def find_property_id(label):
    """Look up a Wikidata property ID by its English label, e.g. 'Pro-Football-Reference.com player ID'."""
    r = SESSION.get(WIKIDATA_API, params={"action": "wbsearchentities", "type": "property",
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
        r = SESSION.get(SPARQL, params={"query": query, "format": "json"})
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


def build_player_articles(rosters):
    """rosters: nflverse weekly rosters (gsis_id, pfr_id, espn_id). Returns player_id -> title."""
    ids = rosters[["gsis_id", "pfr_id", "espn_id"]].drop_duplicates("gsis_id")
    titles = {}
    pfr_prop = find_property_id("Pro-Football-Reference.com player ID")
    print(f"  Wikidata property for PFR ids: {pfr_prop}")
    if pfr_prop:
        pfr_map = map_ids_to_articles(ids["pfr_id"], pfr_prop)
        titles.update({g: pfr_map[p] for g, p in zip(ids["gsis_id"], ids["pfr_id"]) if p in pfr_map})
    missing = ids[~ids["gsis_id"].isin(titles)]
    espn_prop = find_property_id("ESPN.com NFL athlete ID")
    print(f"  Wikidata property for ESPN ids: {espn_prop}")
    if espn_prop and len(missing):
        espn_ids = missing["espn_id"].map(_norm_id)
        espn_map = map_ids_to_articles(espn_ids, espn_prop)
        titles.update({g: espn_map[e] for g, e in zip(missing["gsis_id"], espn_ids) if e in espn_map})
    print(f"Matched {len(titles)} of {len(ids)} players to Wikipedia articles")
    return titles


def fetch_pageviews(title, start="20210701", end=None):
    end = end or pd.Timestamp.today().strftime("%Y%m%d")
    url = PAGEVIEWS.format(title=urllib.parse.quote(title.replace(" ", "_"), safe=""),
                           start=start, end=end)
    r = SESSION.get(url)
    if r.status_code == 404:
        return pd.DataFrame(columns=["date", "views"])
    r.raise_for_status()
    items = r.json().get("items", [])
    return pd.DataFrame({"date": pd.to_datetime([i["timestamp"][:8] for i in items]),
                         "views": [i["views"] for i in items]})


def collect(player_ids, rosters, start="20210701", end=None, limit=None):
    """Pull pageviews for the given players and save them. Safe to re-run: skips done players."""
    out_path = config.PERCEPTION_DIR / "wiki_daily.parquet"
    done = pd.read_parquet(out_path) if out_path.exists() else pd.DataFrame(
        columns=["player_id", "date", "views"])
    titles = build_player_articles(rosters[rosters["gsis_id"].isin(player_ids)])
    pd.Series(titles, name="title").rename_axis("player_id").to_csv(
        config.PERCEPTION_DIR / "wiki_titles.csv")
    frames = [done]
    todo = [p for p in titles if p not in set(done["player_id"])][:limit]
    for n, pid in enumerate(todo, 1):
        pv = fetch_pageviews(titles[pid], start, end)
        pv["player_id"] = pid
        frames.append(pv)
        time.sleep(0.1)                      # stay well under the API's rate limit
        if n % 100 == 0:                     # checkpoint
            pd.concat(frames, ignore_index=True).to_parquet(out_path, index=False)
            print(f"  pageviews: {n}/{len(todo)} players")
    result = pd.concat(frames, ignore_index=True)
    result.to_parquet(out_path, index=False)
    return result
