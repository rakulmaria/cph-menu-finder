"""
Step 1 of linking Google Maps restaurants to Wolt venues: every pair of a Google Maps restaurant
and a Wolt venue that could be the same restaurant, with the evidence for and against it.

The two sources share no id, so a link has to rest on evidence. Each pair gets three independent
signals, and link_venues.py decides from them (no single signal is enough on its own):
    location   distance between the two points. Fails in dense streets and food halls, where
               many places are a few metres apart
    address    street + house number. Fails in food halls, malls and corner buildings
    name       similarity of the two names, after removing the words that only say what kind of
               place it is or where it is. Fails for chains, rebrands and virtual brands

The Google side is the Track A restaurants (operational, "proper" types, see
data_cleaner.get_raw_data), the population coverage is measured on. Other Google places (cafés,
bakeries, kebab shops, ...) are left out. They could only matter if a Wolt venue whose own place is
one of them were linked to a restaurant next door instead, and the rule never links without the
names agreeing. Linking against all 4,392 raw Google places gave exactly the same links.

Steps:
    1. Load the Track A restaurants and the Copenhagen Wolt venues
    2. Blocking: a pair is a candidate when the two are at most MAX_CANDIDATE_DIST_M apart, or at the
       same address and at most MAX_ADDRESS_DIST_M apart (for when one source has the wrong pin).
       Blocking only limits which pairs are compared, it decides nothing
    3. Address: street + house number parsed from both addresses, abbreviations written out
       (Gl. -> gammel, Skt. -> sankt, ...), the house letter ignored. addr_match is
           same          same street and number
           same_street   same street, other number
           different     different street
           unknown       one of them doesn't parse (e.g. a virtual Wolt venue)
       n_google_at_addr / n_wolt_at_addr count the restaurants / venues at that address in each
       source: more than one means a food hall, mall or shared kitchen, where the same address says
       little
    4. Name: both names reduced to their "core": lowercased, accents folded (ø -> o, æ -> ae,
       å -> aa), apostrophes dropped, and generic words removed (GENERIC_WORDS: restaurant, pizza,
       area, town and mall names, ..., and the street of either address). Without this "Restaurant
       Grønnegade" matches "Hello Pasta Grønnegade". Then
           same_name   the full names are the same words (catches names that are only generic
                       words, e.g. "Sushi Nørregade", whose core is empty)
           name_sim    thefuzz token_sort_ratio of the cores, 0-100. If both cores are empty (names
                       of only generic words, "Nordvest Pizzaria"), of the full names instead
           contained   every word of one core is in the other ("max" in "max premium"), as a
                       chain's Wolt name often adds the branch
    5. Calibration: prints the distributions the thresholds of link_venues.py are read from
           a) coordinate noise: how far apart a Wolt venue and the Google restaurant with the same
              name are. Their distances show how far the two sources' pins drift for the same place
           b) name variation: name similarity of pairs that are alone at their address in both
              sources and close together (nearly all the same place), against pairs close together
              at different addresses (nearly all different places)

Outputs (data/coverage/):
    link_candidates.csv   one row per candidate pair: both ids and names, dist_m, addr_match,
                          n_google_at_addr, n_wolt_at_addr, same_name, name_sim, contained, the
                          cores, google_type, wolt_virtual and rank (1 = the nearest Google
                          restaurant to this Wolt venue)

@author: Claude Code
@review: Rakul Tórgarð

Usage:
    uv run python src/menu_finder/prepare/link_candidates.py
    uv run python src/menu_finder/prepare/link_venues.py          # step 2, decides the links
"""
import re
import sys
import unicodedata

import numpy as np
import pandas as pd
from thefuzz import fuzz

from menu_finder.shared.config import *
from menu_finder.shared.data_cleaner import get_raw_data

RAW_GOOGLE_FILE = RAW_DATA_DIR / "copenhagen-bounds-full-raw.json"
WOLT_VENUES_FILE = WOLT_DATA_DIR / "copenhagen" / "venues.csv"
CANDIDATES_FILE = COVERAGE_DATA_DIR / "link_candidates.csv"

MAX_CANDIDATE_DIST_M = 300
MAX_ADDRESS_DIST_M = 2000    # same street and number further apart than this is another town
VIRTUAL_ADDRESS = "Dette er et virtuelt sted"

# words that say what kind of place it is or where it is, not which place it is.
# Written accent-folded, as they are compared after fold()
GENERIC_WORDS = set("""
restaurant restaurante ristorante trattoria osteria pizza pizzeria pizzaria pizzabar sushi bar cafe
kitchen grill grillbar burger burgers burgerhouse kebab house food street thai takeaway take away
deli bistro kro the og and by aps de la le il di da ii
copenhagen kobenhavn kbh cph indre norrebro osterbro vesterbro frederiksberg valby amager vanlose
bronshoj bispebjerg nordvest sydhavn orestad islands brygge christianshavn norreport kodbyen tivoli
hall magasin illum torvehallerne carlsberg byen st ost vest nord syd nyhavn nordhavn
fisketorvet fields field bycenter centret center hovedbanegarden storcenter bytorv city2 foodhall
""".split())
# the towns around Copenhagen, from the localities in Google's addresses (those used by 3+ places).
# Without them "NOAHS Glostrup" and "Nova Pizza Glostrup" are 89 similar
GENERIC_WORDS |= set("""
albertslund bagsvaerd ballerup brondby charlottenlund dragor dyssegaard farum gentofte glostrup greve
hellerup herlev holte husum hvidovre ishoj karlslunde kastrup klampenborg lyngby kgs kongens maalov
naerum rodovre skodsborg skovlunde skovshoved slangerup smorum solrod stenlose sundbyoster soborg
taastrup vallensbaek strand vekso virum vaerlose enghave
""".split())
STREET_SUFFIXES = ("vej", "gade", "alle", "plads", "boulevard", "torv", "brygge", "straede")
# written-out forms of street abbreviations, applied to the accent-folded street
STREET_ABBREVIATIONS = {r"\bgl\b": "gammel", r"\bpl\b": "plads", r"\bblvd\b": "boulevard",
                        r"\bskt\b": "sankt", r"\bkgs\b": "kongens", r"\bndr\b": "nordre",
                        r"\bsdr\b": "sondre", r"\bh c\b": "hc"}


def fold(s):
    """Lowercase and strip accents. ø and æ are not accents to unicodedata, so they are replaced first.
    å would fold to "a", but is replaced with "aa" so the old spelling (Aamanns) agrees with it."""
    s = s.lower().replace("ø", "o").replace("æ", "ae").replace("å", "aa")
    return "".join(ch for ch in unicodedata.normalize("NFKD", s) if not unicodedata.combining(ch))


def street_number(address):
    """'Gl. Kongevej 33b, 1610 København' -> 'gammelkongevej 33', or None if it doesn't parse.
    The first comma-separated part that looks like street + number is used, so a building name in
    front ("Torvehallerne, Frederiksborggade 21") is skipped."""
    if not isinstance(address, str) or VIRTUAL_ADDRESS in address:
        return None
    for part in address.split(","):
        part = re.sub(r"\s+", " ", re.sub(r"[.\-]", " ", fold(part))).strip()
        m = re.match(r"^([a-z ]+?)\s*(\d+)", part)
        if m:
            street = m.group(1).strip()
            for abbreviation, written in STREET_ABBREVIATIONS.items():
                street = re.sub(abbreviation, written, street)
            # without spaces, so "Falkoner Allé" and "Falkoneralle" agree
            return f"{street.replace(' ', '')} {m.group(2)}"
    return None


def words(name):
    # apostrophes go before fold(), which would turn ´ into a space + combining accent ("flo s")
    return re.sub(r"[^a-z0-9 ]", " ", fold(re.sub(r"[’'´`]", "", name))).split()


def core_name(name, streets=()):
    """The words of a name that say which place it is. streets: the streets of the pair's addresses
    (as street_number gives them, without spaces), dropped too."""
    def is_street(t):
        # the street itself, or its last part ("kongevej" of "gammelkongevej") if that looks like a
        # street, so "bella" of "Bella Grill" on Bellahøjvej is kept
        return any(t == s or (s.endswith(t) and t.endswith(STREET_SUFFIXES)) for s in streets)

    tokens = words(name)
    # a street of several words ("Sankt Annæ Plads" -> "sanktannaeplads") is found by joining runs of
    # words. Without this "Joe & The Juice Sankt Annæ Plads" keeps "sankt annae" and matches the
    # restaurant "Sankt Annæ" next door
    drop = set()
    for i in range(len(tokens)):
        for j in range(i + 1, len(tokens) + 1):
            if is_street("".join(tokens[i:j])):
                drop.update(range(i, j))
    # short numbers ("2", "41") are branch or house numbers, longer ones ("1001") are part of the name
    return " ".join(t for k, t in enumerate(tokens)
                    if t not in GENERIC_WORDS and k not in drop and not (t.isdigit() and len(t) <= 2))


def name_similarity(name_a, name_b, core_a, core_b):
    """token_sort_ratio of the cores, 0-100. When both names are only generic words ("Nordvest
    Pizzaria" and "Nordvest Pizzeria") their cores are empty, so the full names are compared instead."""
    if core_a and core_b:
        return fuzz.token_sort_ratio(core_a, core_b)
    if not core_a and not core_b:
        return fuzz.token_sort_ratio(" ".join(words(name_a)), " ".join(words(name_b)))
    # only one is all generic words: "Tivoli Food Hall" is not "Zócalo Tivoli Food Hall"
    return 0


def contained(a, b):
    """Every word of one core is in the other."""
    a, b = set(a.split()), set(b.split())
    return bool(a) and bool(b) and (a <= b or b <= a)


def distances_m(a, b):
    """Haversine distance in metres between every point in a and every point in b."""
    lat1, lon1 = np.radians(a.lat.to_numpy())[:, None], np.radians(a.lon.to_numpy())[:, None]
    lat2, lon2 = np.radians(b.lat.to_numpy())[None], np.radians(b.lon.to_numpy())[None]
    h = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * 6_371_000 * np.arcsin(np.sqrt(h))


def load_google():
    """The Track A restaurants, with their parsed address."""
    if not RAW_GOOGLE_FILE.exists():
        sys.exit(f"{RAW_GOOGLE_FILE} not found, it is the raw Google Maps places data of Track A")
    g = get_raw_data(RAW_GOOGLE_FILE.name)
    g["addr"] = g.formattedAddress.map(street_number)
    return g[["id", "name", "primaryType", "formattedAddress", "googleMapsUri", "addr", "lat", "lon"]]


def load_wolt():
    if not WOLT_VENUES_FILE.exists():
        sys.exit(f"{WOLT_VENUES_FILE} not found, run wolt_menus.py --area copenhagen first")
    w = pd.read_csv(WOLT_VENUES_FILE, dtype={"wolt_id": str})
    w["virtual"] = w.address.str.contains(VIRTUAL_ADDRESS, na=False, regex=False)
    w["addr"] = w.address.map(street_number)
    return w


def candidates(g, w):
    """Every (Google, Wolt) pair that passes the blocking, with its features."""
    dist = distances_m(w, g)   # one row per Wolt venue
    same_addr = (w.addr.to_numpy()[:, None] == g.addr.to_numpy()[None]) & w.addr.notna().to_numpy()[:, None]
    block = (dist <= MAX_CANDIDATE_DIST_M) | (same_addr & (dist <= MAX_ADDRESS_DIST_M))
    # rank of each Google place by distance from the Wolt venue, 1 = nearest
    rank = dist.argsort(axis=1).argsort(axis=1) + 1
    n_google_at_addr, n_wolt_at_addr = g.addr.value_counts(), w.addr.value_counts()

    rows = []
    for j, i in zip(*np.where(block)):
        gp, wv = g.iloc[i], w.iloc[j]
        g_addr, w_addr = gp.addr, wv.addr
        # an address that didn't parse is NaN in the dataframe
        if pd.isna(g_addr) or pd.isna(w_addr):
            addr_match = "unknown"
        elif g_addr == w_addr:
            addr_match = "same"
        elif g_addr.split(" ")[0] == w_addr.split(" ")[0]:
            addr_match = "same_street"
        else:
            addr_match = "different"
        streets = [a.split(" ")[0] for a in (g_addr, w_addr) if pd.notna(a)]
        g_core, w_core = core_name(gp["name"], streets), core_name(wv["name"], streets)
        rows.append({
            "gm_id": gp.id, "wolt_id": wv.wolt_id, "google_name": gp["name"], "wolt_name": wv["name"],
            "dist_m": round(dist[j, i], 1), "rank": rank[j, i],
            "addr_match": addr_match,
            "n_google_at_addr": n_google_at_addr.get(g_addr, 0), "n_wolt_at_addr": n_wolt_at_addr.get(w_addr, 0),
            "same_name": words(gp["name"]) == words(wv["name"]),
            "name_sim": name_similarity(gp["name"], wv["name"], g_core, w_core),
            "contained": contained(g_core, w_core),
            "google_core": g_core, "wolt_core": w_core,
            "google_type": gp.primaryType,
            "wolt_virtual": wv.virtual,
        })
    return pd.DataFrame(rows)


def percentiles(s, ps=(50, 75, 90, 95, 99)):
    return "  ".join(f"p{p} {np.percentile(s, p):.0f}" for p in ps)


def print_calibration(c):
    print("\n--- a) coordinate noise: distance (m) from a Wolt venue to the nearest Google place with the same name")
    same = c[c.same_name].sort_values("dist_m").drop_duplicates("wolt_id")
    print(f"{len(same)} Wolt venues have one: {percentiles(same.dist_m)}")
    bands = pd.cut(same.dist_m, [0, 10, 25, 50, 75, 100, 150, 200, MAX_ADDRESS_DIST_M], include_lowest=True)
    print(bands.value_counts(sort=False).to_string())
    print("share at the same address, per band:")
    print(same.groupby(bands, observed=True).addr_match.apply(lambda s: round((s == "same").mean(), 2)).to_string())

    print("\n--- b) name similarity of pairs close together (<= 50 m)")
    near = c[c.dist_m <= 50]
    alone = near[(near.addr_match == "same") & (near.n_google_at_addr == 1) & (near.n_wolt_at_addr == 1)]
    other = near[near.addr_match == "different"]
    sim_bands = [-1, 0, 30, 50, 60, 70, 80, 90, 99, 100]
    table = pd.DataFrame({
        "alone at same address": pd.cut(alone.name_sim, sim_bands).value_counts(sort=False),
        "different address": pd.cut(other.name_sim, sim_bands).value_counts(sort=False),
    })
    table.index = ["0"] + [str(b) for b in table.index[1:]]
    print(table.to_string())
    print(f"contained (one core inside the other): {alone.contained.sum()} of {len(alone)} alone at same address, "
          f"{other.contained.sum()} of {len(other)} at different addresses")


def main():
    g, w = load_google(), load_wolt()
    print(f"{len(g)} Google Maps restaurants, {len(w)} Wolt venues "
          f"({w.virtual.sum()} virtual). Addresses parsed: Google {g.addr.notna().mean():.0%}, "
          f"Wolt {w.addr.notna().mean():.0%} ({(~w.virtual).sum()} non-virtual: {w.addr[~w.virtual].notna().mean():.0%})")
    c = candidates(g, w)
    COVERAGE_DATA_DIR.mkdir(parents=True, exist_ok=True)
    c.to_csv(CANDIDATES_FILE, index=False)
    print(f"{len(c)} candidate pairs for {c.wolt_id.nunique()} Wolt venues and {c.gm_id.nunique()} Google places. "
          f"Saved to {CANDIDATES_FILE}")
    print_calibration(c)


if __name__ == "__main__":
    main()
