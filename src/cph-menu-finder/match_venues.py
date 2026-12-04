"""
Match Google Maps restaurants to Wolt venues, to measure what we lose by using Wolt menus only.

The two sources share no id, so a Google Maps restaurant counts as "on Wolt" when a Wolt venue
lies close to it and has a similar name. All restaurants and venues are matched, across the
whole Track A bounding box. Each is also given its area (one of the 10 bydele of Copenhagen
Municipality, or Frederiksberg Municipality), used only for the area analysis; points outside
those have no area.

The Google Maps population is the Track A one (operational, "proper" restaurant types, see
data_cleaner.get_raw_data). Many Wolt venues therefore have no counterpart: virtual brands,
several brands from one kitchen, catering listings, and places Google types as meal_takeaway,
kebab_shop, sandwich_shop, ... Coverage is measured from the Google side.

Steps:
    1. Load the area polygons (data/geo/) and give every Google Maps restaurant and Wolt venue
       the area its point lies in (empty outside all areas, they are kept). Virtual Wolt venues
       ("Dette er et virtuelt sted" as address) are flagged but still matched: some are brands
       without a place of their own, but some are real restaurants that hide their address
       (e.g. Hubb Kitchens Nordvest, Le Couscous), and their coordinates are still real
    2. Candidate pairs: every (Google, Wolt) pair less than MAX_CANDIDATE_DIST_M apart
    3. Address: street + house number parsed from both addresses, abbreviations expanded
       (Gl. -> gammel, Pl. -> plads, ...), the house letter ignored. same_addr = they agree.
       Not a rule of its own, since food halls and malls put many venues on one address
    4. Name similarity on the "core" of each name: lowercased, accents folded (ø -> o, æ -> ae, å -> aa),
       apostrophes dropped (Ashiq´s -> ashiqs), and generic words removed (restaurant, pizza,
       area and mall names, and the street of the pair's own addresses when a word, or a run of words, is
       that street). Without this step "Restaurant Grønnegade" matches "Hello Pasta Grønnegade", and the
       restaurant "Sankt Annæ" matches "Joe & The Juice Sankt Annæ Plads". Score = the best of
       thefuzz's token_sort_ratio and token_set_ratio (the latter only for cores of at least
       5 characters, as a short core is a subset of too many names)
    5. Accept a pair in one of these tiers:
         0 identical full names (folded), within MAX_MATCH_DIST_M. Catches names that are only
           generic words, e.g. "Sushi Nørregade" with core ""
         1 similarity >= MIN_SIM, within MAX_MATCH_DIST_M
         2 every word of one core is in the other ("max" in "max premium"), and the two are at
           the same address or within MAX_CONTAINED_DIST_M. A chain's Wolt name adds the branch
       Matches are one-to-one, taken greedily (lowest tier, then highest similarity, then
       shortest distance), so a chain's one Wolt venue cannot be matched to several branches
    6. Pairs in NOT_SAME are rejected whatever their tier: the rule accepts them, but reading them
       showed they are different places (e.g. Kiin Kiin and its takeaway concept Aroiidee by Kiin Kiin)

The tiers were chosen by reading samples of each (similarity x distance x address) band, not
by measured precision/recall. Same address with similarity 70-90 is mixed (about 5 of 16 wrong,
mostly mall addresses) and is rejected, so coverage is slightly underestimated.

Outputs (data/coverage/):
    gmaps_coverage.csv  one row per Google Maps restaurant, with its area (empty outside the areas),
                        on_wolt, and the matched Wolt venue (wolt_id, wolt_name, dist_m, sim,
                        same_addr, tier)
    wolt_coverage.csv   one row per Wolt venue, with its area, virtual and matched

@author: Claude Code
@review: Rakul Tórgarð

Usage:
    uv run python match_venues.py
"""
import json
import re
import sys
import unicodedata

import numpy as np
import pandas as pd
from matplotlib.path import Path as MPath
from thefuzz import fuzz

from config import *
from data_cleaner import get_raw_data

BYDELE_FILE = GEO_DATA_DIR / "bydele.geojson"                # City of Copenhagen, opendata.dk
FREDERIKSBERG_FILE = GEO_DATA_DIR / "frederiksberg.geojson"  # DAGI via Bifrost, fetch_frederiksberg.py
WOLT_VENUES_FILE = WOLT_DATA_DIR / "copenhagen" / "venues.csv"

MAX_CANDIDATE_DIST_M = 150
MAX_MATCH_DIST_M = 75
MAX_CONTAINED_DIST_M = 25
MIN_SIM = 90
VIRTUAL_ADDRESS = "Dette er et virtuelt sted"
# (Google name, Wolt name) pairs the rule accepts but that are different places, checked by hand.
# Kept short and explicit: a general rule ("X by Y" is another concept) would also break right matches
# like "Ramen to Bíiru by Mikkeller", and "by" is also Danish for city ("Indre By")
NOT_SAME = {
    ("Kiin Kiin", "Aroiidee by Kiin Kiin"),   # Kiin Kiin's takeaway concept, not its tasting menu
}

# words that say what kind of place it is or where it is, not which place it is.
# Written accent-folded, as they are compared after fold()
GENERIC_WORDS = set("""
restaurant restaurante ristorante trattoria pizza pizzeria pizzaria pizzabar sushi bar cafe kitchen
grill grillbar burger burgers burgerhouse kebab house food street thai takeaway take away deli bistro kro
the og and by aps de la le il di da ii
copenhagen kobenhavn kbh cph indre norrebro osterbro vesterbro frederiksberg valby amager vanlose
bronshoj bispebjerg nordvest sydhavn orestad islands brygge christianshavn norreport kodbyen tivoli
hall magasin illum torvehallerne carlsberg byen st ost vest nord syd nyhavn nordhavn
fisketorvet fields field bycenter centret center hovedbanegarden
""".split())
STREET_SUFFIXES = ("vej", "gade", "alle", "plads", "boulevard", "torv", "brygge", "straede", "stræde")
# written-out forms of street abbreviations, applied to the accent-folded street
STREET_ABBREVIATIONS = {r"\bgl\b": "gammel", r"\bpl\b": "plads", r"\bblvd\b": "boulevard", r"\bh c\b": "hc"}


def load_areas():
    """
    A tuple of [(area name, GeoJSON geometry)] for the neighbourhoods in Copenhagen 
        (10 bydele + 1 Frederiksberg)
    """
    for f in (BYDELE_FILE, FREDERIKSBERG_FILE):
        if not f.exists():
            sys.exit(f"{f} not found, see the data/geo section of match_venues.py")
    areas = [(f["properties"]["navn"], f["geometry"]) for f in json.loads(BYDELE_FILE.read_text())["features"]]
    areas += [("Frederiksberg", f["geometry"]) for f in json.loads(FREDERIKSBERG_FILE.read_text())["features"]]
    return areas


def polygons(geometry):
    """A Polygon is one polygon, a MultiPolygon a list of them. Each is [outer ring, *holes].
    Holes are ignored when assigning areas: only Østerbro has any (three small ones in Nordhavn),
    and no restaurant lies in them."""
    return [geometry["coordinates"]] if geometry["type"] == "Polygon" else geometry["coordinates"]


def assign_area(df, areas):
    """The name of the area each (lon, lat) point lies in, or NA."""
    points = df[["lon", "lat"]].to_numpy()
    area = pd.Series(pd.NA, index=df.index, dtype="object")
    for name, geometry in areas:
        inside = np.zeros(len(df), dtype=bool)
        for outer, *_ in polygons(geometry):
            inside |= MPath(outer).contains_points(points)
        area[inside] = name
    return area


def distances_m(a, b):
    """Haversine distance in metres between every point in a and every point in b."""
    lat1, lon1 = np.radians(a.lat.to_numpy())[:, None], np.radians(a.lon.to_numpy())[:, None]
    lat2, lon2 = np.radians(b.lat.to_numpy())[None], np.radians(b.lon.to_numpy())[None]
    h = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * 6_371_000 * np.arcsin(np.sqrt(h))


def fold(s):
    """Lowercase and strip accents. ø and æ are not accents to unicodedata, so they are replaced first.
    å would fold to "a", but is replaced with "aa" so the old spelling (Aamanns, Krebsegaarden) agrees with it."""
    s = s.lower().replace("ø", "o").replace("æ", "ae").replace("å", "aa")
    return "".join(ch for ch in unicodedata.normalize("NFKD", s) if not unicodedata.combining(ch))


def street_number(address):
    """'Gl. Kongevej 33b, 1610 København' -> 'gammelkongevej 33', or None if it doesn't parse."""
    if not isinstance(address, str):
        return None
    first = re.sub(r"[.\-]", " ", fold(address.split(",")[0]))
    m = re.match(r"^([a-z ]+?)\s*(\d+)", re.sub(r"\s+", " ", first).strip())
    if not m:
        return None
    street = m.group(1).strip()
    for abbreviation, written in STREET_ABBREVIATIONS.items():
        street = re.sub(abbreviation, written, street)
    # without spaces, so "Falkoner Allé" and "Falkoner Alle" and "falkoner allé" agree
    return f"{street.replace(' ', '')} {m.group(2)}"


def words(name):
    # apostrophes go before fold(), which would turn ´ into a space + combining accent ("flo s")
    return re.sub(r"[^a-z0-9 ]", " ", fold(re.sub(r"[’'´`]", "", name))).split()


def core_name(name, streets=()):
    """The words that say which place it is. streets: street names (as street_number gives them) to drop too."""
    def is_street(t):
        # the street itself, or its last part ("kongevej" of "gammelkongevej"). It must look like a
        # street to count, otherwise "bella" of "Bella Grill" on Bellahøjvej would go too
        return any(t == street or (street.endswith(t) and t.endswith(STREET_SUFFIXES)) for street in streets)
    tokens = words(name)
    # streets are kept without spaces, so a street of several words ("Sankt Annæ Plads" -> "sanktannaeplads")
    # is found by joining runs of consecutive words. Without this "Joe & The Juice Sankt Annæ Plads" keeps
    # "sankt annae" and matches the restaurant "Sankt Annæ" next door
    drop = set()
    for i in range(len(tokens)):
        for j in range(i + 1, len(tokens) + 1):
            if is_street("".join(tokens[i:j])):
                drop.update(range(i, j))
    # short numbers ("2", "41") are branch numbers or addresses, longer ones (e.g. "1001") are part of the name
    return " ".join(t for k, t in enumerate(tokens)
                    if t not in GENERIC_WORDS and k not in drop and not (t.isdigit() and len(t) <= 2))


def name_similarity(a, b):
    if not a or not b:
        return 0
    sort = fuzz.token_sort_ratio(a, b)
    subset = fuzz.token_set_ratio(a, b) if min(len(a), len(b)) >= 5 else 0
    return max(sort, subset)


def contained(a, b):
    """Every word of one core is in the other."""
    a, b = set(a.split()), set(b.split())
    return bool(a) and bool(b) and (a <= b or b <= a)


def candidates(gm, wolt):
    """Every (Google, Wolt) pair within MAX_CANDIDATE_DIST_M, with the matching features and its tier (NA = rejected)."""
    dist = distances_m(gm, wolt)
    rows = []
    for i, j in zip(*np.where(dist < MAX_CANDIDATE_DIST_M)):
        gm_addr, wolt_addr = gm.addr[i], wolt.addr[j]
        # an address that didn't parse is NaN in the dataframe
        streets = [a.split(" ")[0] for a in (gm_addr, wolt_addr) if isinstance(a, str)]
        a, b = core_name(gm.name[i], streets), core_name(wolt.name[j], streets)
        rows.append({
            "gm": i, "wolt": j, "dist_m": dist[i, j],
            "same_name": words(gm.name[i]) == words(wolt.name[j]),
            "sim": name_similarity(a, b),
            "contained": contained(a, b),
            "same_addr": isinstance(gm_addr, str) and gm_addr == wolt_addr,
            "not_same": (gm.name[i], wolt.name[j]) in NOT_SAME,
        })
    c = pd.DataFrame(rows)
    near = c.dist_m <= MAX_MATCH_DIST_M
    c["tier"] = pd.NA
    c.loc[c.contained & (c.same_addr | (c.dist_m <= MAX_CONTAINED_DIST_M)), "tier"] = 2
    c.loc[near & (c.sim >= MIN_SIM), "tier"] = 1
    c.loc[near & c.same_name, "tier"] = 0
    c.loc[c.not_same, "tier"] = pd.NA
    return c


def match(gm, wolt):
    """Greedy one-to-one matching over the accepted candidates. Returns the kept pairs."""
    accepted = candidates(gm, wolt).dropna(subset="tier")
    accepted = accepted.sort_values(["tier", "sim", "dist_m"], ascending=[True, False, True])
    used_gm, used_wolt, keep = set(), set(), []
    for row in accepted.itertuples():
        if row.gm in used_gm or row.wolt in used_wolt:
            continue
        used_gm.add(row.gm)
        used_wolt.add(row.wolt)
        keep.append(row.Index)
    return accepted.loc[keep]


def main():
    if not WOLT_VENUES_FILE.exists():
        sys.exit(f"{WOLT_VENUES_FILE} not found, run wolt_menus.py --area copenhagen first")
    areas = load_areas()
    # positional index: the matching looks rows up by their position in the distance matrix
    gm = get_raw_data().reset_index(drop=True)
    wolt = pd.read_csv(WOLT_VENUES_FILE)

    gm["area"] = assign_area(gm, areas)
    wolt["area"] = assign_area(wolt, areas)
    # everything is matched; the area is only used by the area analysis
    print(f"inside the areas: {gm.area.notna().sum()} of {len(gm)} Google Maps, "
          f"{wolt.area.notna().sum()} of {len(wolt)} Wolt")

    wolt["virtual"] = wolt.address.str.contains(VIRTUAL_ADDRESS, na=False)
    gm["addr"] = gm.formattedAddress.map(street_number)
    wolt["addr"] = wolt.address.map(street_number)

    pairs = match(gm, wolt)
    pairs["wolt_id"] = wolt.wolt_id[pairs.wolt].to_numpy()
    pairs["wolt_name"] = wolt.name[pairs.wolt].to_numpy()
    pairs["dist_m"] = pairs.dist_m.round(1)
    gm = gm.join(pairs.set_index("gm")[["wolt_id", "wolt_name", "dist_m", "sim", "same_addr", "tier"]])
    gm["on_wolt"] = gm.wolt_id.notna()
    wolt["matched"] = wolt.wolt_id.isin(gm.wolt_id)

    COVERAGE_DATA_DIR.mkdir(parents=True, exist_ok=True)
    gm.to_csv(COVERAGE_DATA_DIR / "gmaps_coverage.csv", index=False)
    wolt.to_csv(COVERAGE_DATA_DIR / "wolt_coverage.csv", index=False)
    print(f"matched {gm.on_wolt.sum()} ({gm.on_wolt.mean():.0%}) of Google Maps restaurants, "
          f"{wolt.matched.sum()} of Wolt venues ({wolt.virtual.sum()} of them virtual, {wolt[wolt.virtual].matched.sum()} matched). Saved to {COVERAGE_DATA_DIR}")
    print("matches per tier:", gm.tier.value_counts().sort_index().to_dict())


if __name__ == "__main__":
    main()
