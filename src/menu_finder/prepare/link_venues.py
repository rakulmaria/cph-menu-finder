"""
Step 2 of linking Google Maps restaurants to Wolt venues: decide which candidate pairs from
link_candidates.py are the same restaurant, and which Google Maps restaurants are on Wolt.

What a link means (the codebook, also shown in annotate_venue_links.py): the Wolt venue sells this
Google Maps restaurant's own menu from this place. That is the same restaurant, or a branch of a
chain at this location. A restaurant with another name on Wolt is the same place only if the live
Google Maps page shows the new name too, i.e. our Google data is out of date. It is not another
concept from the same owner or kitchen (virtual brands, "Aroiidee by Kiin Kiin" for "Kiin Kiin"), a
catering listing ("GRØD Catering" for "Grød"), or another business at the same address (food halls,
malls).

The rule: a pair is linked without a hand check only when two independent signals agree, and the
name is always one of them, because location and address agree for every vendor in a food hall.
The thresholds come from the calibration that link_candidates.py prints:
    NEAR_M = 50         97% of Wolt venues are within 50 m of the Google place with the same name
                        (p95 33 m). Beyond 50 m the share at the same address falls
    NAME_STRONG = 90    of the near pairs at different addresses (nearly all different places), none
                        has a similarity of 90-99, and those at 100 are the same place. Between 50 and
                        89 there are false ones, e.g. "Axelborg Bodega" and "Axelborg Chinese
                        Restaurant" (65)
    NAME_PARTIAL = 50   below 50, almost every pair is a different place unless one name contains the other

Tiers:
    accept   strong name (same name, or similarity >= NAME_STRONG), and near or at the same address
    review   a) strong name only: further apart than NEAR_M, at another address. A pin far off
                (often in malls: "McDonald's City 2" 87 m) or another branch of the chain
             b) partial name (one contains the other, or similarity NAME_PARTIAL-89), and near or
                at the same address. Usually a chain's Wolt name with the branch added ("Otto" /
                "OTTO Pizza Hellerup"), but sometimes another concept ("Iki Sushi" / "Iki Wok")
             c) no name in common, but near, at the same address, and the only restaurant at that
                address on Google and the only venue on Wolt: a renamed restaurant (checked on the
                live Google Maps page), or a virtual brand cooked there
    reject   everything else
Review pairs become links only once checked by hand (annotate_venue_links.py --queue review), and
unchecked ones count as not linked. The checks override the rule both ways: a pair checked as the
same place is linked whatever its tier, a pair checked as different never is.

Steps:
    1. Read link_candidates.csv and give every pair its tier and evidence
    2. Apply the hand checks (link_reviews.csv and, for restaurants found in the recall check,
       recall_checks.csv)
    3. The rule links each Wolt venue to one restaurant, so a chain's one Wolt venue can't count
       for several branches: the same name first, then the highest name similarity, then the
       shortest distance. The accept pairs this leaves out go to the review queue. A hand check can
       link a Wolt venue to a second restaurant, when Google lists the same restaurant twice ("Hija
       de Sanchez Torvehallerne" and "... Hal 1"): both listings then count as on Wolt. A
       restaurant may have several Wolt venues, and for coverage one is enough
    4. Validation samples, checked with annotate_venue_links.py and evaluated with evaluate_links.py:
           precision   PRECISION_SAMPLE Track A restaurants linked by the rule alone
           recall      RECALL_SAMPLE Track A restaurants not linked
       Both are drawn from the result of steps 1-3 without the validation checks, so a fix made
       during validation (e.g. linking a missed restaurant) doesn't change the population its
       sample came from. The order is a seeded hash of the Google id. A sample stays the same across
       runs and when the thresholds change, apart from restaurants that enter or leave its population
    5. Each Google Maps restaurant and Wolt venue gets its area (one of the 10 bydele of Copenhagen
       Municipality, or Frederiksberg Municipality, empty outside them), for the area analysis

Outputs (data/coverage/):
    gmaps_links.csv   one row per Track A restaurant (the columns of data_cleaner.get_raw_data), with
                      area, on_wolt, n_wolt (Wolt venues linked to it), to_review (has unchecked review
                      pairs), and its best link: wolt_id, wolt_name, dist_m, name_sim, addr_match, tier,
                      evidence, source (rule / checked / recall)
    wolt_links.csv    one row per Wolt venue, with area, virtual, linked, and its (best) Google restaurant: gm_id, google_name, google_type, dist_m, name_sim, addr_match, tier,
                      evidence, source
The hand checks (link_reviews.csv, recall_checks.csv) are only read here, never written.

@author: Claude Code
@review: Rakul Tórgarð

Usage:
    uv run python src/menu_finder/prepare/link_candidates.py                       # candidate pairs + calibration
    uv run python src/menu_finder/prepare/link_venues.py                           # links, queue and sample sizes
    uv run python src/menu_finder/annotate/annotate_venue_links.py --queue review  # then precision, then recall
    uv run python src/menu_finder/prepare/link_venues.py                           # apply the checks
    uv run python src/menu_finder/analyse/evaluate_links.py                        # coverage, precision, recall
"""
import hashlib
import json
import sys

import numpy as np
import pandas as pd
from matplotlib.path import Path as MPath

from menu_finder.shared.config import *
from menu_finder.shared.data_cleaner import get_raw_data
from menu_finder.prepare.link_candidates import CANDIDATES_FILE, load_wolt

LINK_REVIEW_FILE = COVERAGE_DATA_DIR / "link_reviews.csv"      # pair checks, from annotate_venue_links.py
RECALL_CHECK_FILE = COVERAGE_DATA_DIR / "recall_checks.csv"    # recall checks, from annotate_venue_links.py
GMAPS_LINKS_FILE = COVERAGE_DATA_DIR / "gmaps_links.csv"
WOLT_LINKS_FILE = COVERAGE_DATA_DIR / "wolt_links.csv"
BYDELE_FILE = GEO_DATA_DIR / "bydele.geojson"                  # City of Copenhagen, opendata.dk
FREDERIKSBERG_FILE = GEO_DATA_DIR / "frederiksberg.geojson"    # DAGI via Bifrost, fetch_frederiksberg.py

REVIEW_COLUMNS = ["gm_id", "wolt_id", "same", "queue", "note"]
RECALL_COLUMNS = ["gm_id", "on_wolt", "wolt_id", "wolt_url", "note"]

NEAR_M = 50
NAME_STRONG = 90
NAME_PARTIAL = 50
PRECISION_SAMPLE = 100
RECALL_SAMPLE = 100
SEED = 42


def load_candidates():
    if not CANDIDATES_FILE.exists():
        sys.exit(f"{CANDIDATES_FILE} not found, run link_candidates.py first")
    # keep_default_na=False: an empty core stays "", and a name like "NA" stays a name
    return pd.read_csv(CANDIDATES_FILE, keep_default_na=False, dtype={"gm_id": str, "wolt_id": str})


def add_tiers(c):
    """The tier (accept / review / reject) and the evidence behind it for every candidate pair."""
    c = c.copy()
    strong = c.same_name | (c.name_sim >= NAME_STRONG)
    partial = ~strong & (c.contained | (c.name_sim >= NAME_PARTIAL))
    near = c.dist_m <= NEAR_M
    same_addr = c.addr_match == "same"
    alone = same_addr & (c.n_google_at_addr == 1) & (c.n_wolt_at_addr == 1)

    c["tier"] = "reject"
    c.loc[~strong & ~partial & near & alone, "tier"] = "review"
    c.loc[partial & (near | same_addr), "tier"] = "review"
    c.loc[strong & ~near & ~same_addr, "tier"] = "review"
    c.loc[strong & (near | same_addr), "tier"] = "accept"

    name = np.select([strong, partial], ["name", "partial name"], "")
    c["evidence"] = [" + ".join(e for e in parts if e)
                     for parts in zip(name, np.where(near, "near", ""), np.where(same_addr, "address", ""))]
    return c


def load_reviews():
    """The pair checks: one row per check, same = "1" same place / "0" different."""
    if not LINK_REVIEW_FILE.exists():
        return pd.DataFrame(columns=REVIEW_COLUMNS)
    r = pd.read_csv(LINK_REVIEW_FILE, keep_default_na=False, dtype=str)
    if "queue" not in r:
        r["queue"] = ""
    # checks made with the earlier annotation tool have no queue: they were all review checks
    r["queue"] = r.queue.replace("", "review")
    return r[REVIEW_COLUMNS]


def load_recall_checks():
    """The recall checks: on_wolt = "1" / "0" / "?", and the Wolt venue if it is in our data."""
    if not RECALL_CHECK_FILE.exists():
        return pd.DataFrame(columns=RECALL_COLUMNS)
    return pd.read_csv(RECALL_CHECK_FILE, keep_default_na=False, dtype=str)[RECALL_COLUMNS]


def hand_checks(queues):
    """The hand checks from the given queues (review, precision, recall), one row per
    (gm_id, wolt_id) with same = "1" / "0" and the queue it came from. The latest check of a pair wins."""
    r = load_reviews()
    checks = r[r.queue.isin(queues)][["gm_id", "wolt_id", "same", "queue"]]
    if "recall" in queues:
        rc = load_recall_checks()
        found = rc[(rc.on_wolt == "1") & (rc.wolt_id != "")]
        checks = pd.concat([checks, found.assign(same="1", queue="recall")[checks.columns]])
    return checks.drop_duplicates(["gm_id", "wolt_id"], keep="last")


def by_name(links):
    """Links sorted best first: the same name, then the highest name similarity, then the shortest
    distance. The same name comes before similarity, as "Pizzeria Leo" and "Ristorante Café Leo"
    both have the core "leo"."""
    return links.sort_values(["same_name", "name_sim", "dist_m"], ascending=[False, False, True])


def resolve(c, checks, accept_tiers=("accept",)):
    """The links (step 3), sorted best first: each Wolt venue's best pair (by_name) among the pairs
    in accept_tiers that are not checked as different, and every pair checked as the same place.
    Each link gets source rule / checked / recall."""
    # outer, as the recall check can find a Wolt venue that is not a candidate (e.g. a pin far off)
    c = c.merge(checks, on=["gm_id", "wolt_id"], how="outer")
    c["same"] = c.same.fillna("")
    c["same_name"] = c.same_name.fillna(False).astype(bool)
    possible = c[(c.tier.isin(accept_tiers) & (c.same != "0")) | (c.same == "1")].copy()
    possible["source"] = np.where(possible.same != "1", "rule",
                                  np.where(possible.queue == "recall", "recall", "checked"))
    best = by_name(possible).drop_duplicates("wolt_id")
    # a pair checked as the same place is linked even when its Wolt venue has a better pair:
    # Google then lists the restaurant twice, and both listings are on Wolt
    checked = possible[possible.same == "1"]
    return by_name(pd.concat([best, checked]).drop_duplicates(["gm_id", "wolt_id"]))


def best_per_restaurant(links):
    """Each restaurant's best link and its number of Wolt venues. links must be sorted best first."""
    best = links.drop_duplicates("gm_id").set_index("gm_id")
    best["n_wolt"] = links.gm_id.value_counts()
    return best


def hash_order(ids):
    """ids in a random order that is the same every run, and doesn't change when ids are added or removed."""
    return sorted(ids, key=lambda i: hashlib.sha256(f"{SEED}:{i}".encode()).hexdigest())


def base_result(c, restaurant_ids):
    """The links from the rule and the review checks only, i.e. before validation, and the two
    validation samples drawn from it: (links, precision sample, recall sample). The samples are
    Google ids. restaurant_ids: all Track A restaurants, also those without candidates, as they can
    be unlinked too."""
    base = resolve(c, hand_checks(["review"]))
    best = best_per_restaurant(base)
    rule_linked = best.index[best.source == "rule"]
    not_linked = [i for i in restaurant_ids if i not in best.index]
    return base, hash_order(rule_linked)[:PRECISION_SAMPLE], hash_order(not_linked)[:RECALL_SAMPLE]


def review_queue(c, base):
    """The pairs to check by hand that can still change coverage: review pairs, and accept pairs whose
    Wolt venue went to another restaurant, of a restaurant that is not linked yet, not checked yet.
    wolt_linked_to is the restaurant the Wolt venue is already linked to, if any: the same place
    then means Google lists the restaurant twice. Sorted by restaurant, most similar first, so once
    one pair of a restaurant is checked as the same place the rest can be skipped."""
    checked = load_reviews()
    checked = set(zip(checked.gm_id, checked.wolt_id))
    linked = set(zip(base.gm_id, base.wolt_id))
    lost = (c.tier == "accept") & np.array([k not in linked for k in zip(c.gm_id, c.wolt_id)])
    q = c[((c.tier == "review") | lost) & ~c.gm_id.isin(base.gm_id)]
    q = q[[k not in checked for k in zip(q.gm_id, q.wolt_id)]].copy()
    q["wolt_linked_to"] = q.wolt_id.map(base.drop_duplicates("wolt_id").set_index("wolt_id").google_name).fillna("")
    return q.sort_values(["google_name", "gm_id", "name_sim", "dist_m"], ascending=[True, True, False, True])


def load_areas():
    """[(area name, GeoJSON geometry)] for the 10 bydele of Copenhagen and Frederiksberg."""
    for f in (BYDELE_FILE, FREDERIKSBERG_FILE):
        if not f.exists():
            sys.exit(f"{f} not found: bydele.geojson is from opendata.dk, frederiksberg.geojson from "
                     "fetch_frederiksberg.py")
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


LINK_COLUMNS = ["dist_m", "name_sim", "addr_match", "tier", "evidence", "source"]


def main():
    c = add_tiers(load_candidates())
    gm = get_raw_data()
    wolt = load_wolt()
    areas = load_areas()

    base, precision_ids, recall_ids = base_result(c, list(gm.id))
    links = resolve(c, hand_checks(["review", "precision", "recall"]))
    best = best_per_restaurant(links)
    queue = review_queue(c, base)

    gm["area"] = assign_area(gm, areas)
    gm = gm.join(best[["wolt_id", "n_wolt"] + LINK_COLUMNS], on="id")
    gm["wolt_name"] = gm.wolt_id.map(wolt.set_index("wolt_id")["name"])
    gm["on_wolt"] = gm.wolt_id.notna()
    gm["n_wolt"] = gm.n_wolt.fillna(0).astype(int)
    gm["to_review"] = ~gm.on_wolt & gm.id.isin(queue.gm_id)

    wolt["area"] = assign_area(wolt, areas)
    best_wolt = links.drop_duplicates("wolt_id").set_index("wolt_id")
    wolt = wolt.join(best_wolt[["gm_id", "google_name", "google_type"] + LINK_COLUMNS], on="wolt_id")
    wolt["linked"] = wolt.gm_id.notna()

    COVERAGE_DATA_DIR.mkdir(parents=True, exist_ok=True)
    gm.to_csv(GMAPS_LINKS_FILE, index=False)
    wolt.to_csv(WOLT_LINKS_FILE, index=False)

    print("candidate pairs per tier:", c.tier.value_counts().to_dict())
    print(c[c.tier != "reject"].groupby(["tier", "evidence"]).size().to_string())
    print(f"\n{gm.on_wolt.sum()} of {len(gm)} Track A restaurants linked ({gm.on_wolt.mean():.1%}), by source: "
          f"{gm.source.value_counts().to_dict()}. Saved to {GMAPS_LINKS_FILE}")
    print(f"{wolt.linked.sum()} of {len(wolt)} Wolt venues linked to a restaurant "
          f"({wolt[wolt.virtual].linked.sum()} of {wolt.virtual.sum()} virtual venues). Saved to {WOLT_LINKS_FILE}")

    reviews, recall = load_reviews(), load_recall_checks()
    checked = set(zip(reviews.gm_id, reviews.wolt_id))
    precision_pairs = best_per_restaurant(base).wolt_id[precision_ids]
    n_precision = sum(k in checked for k in precision_pairs.items())
    n_recall = recall.gm_id.isin(recall_ids).sum()
    print(f"\nto check by hand (annotate_venue_links.py --queue ...):")
    print(f"  review     {len(queue)} pairs for {queue.gm_id.nunique()} restaurants")
    print(f"  precision  {n_precision} of {len(precision_ids)} checked")
    print(f"  recall     {n_recall} of {len(recall_ids)} checked")


if __name__ == "__main__":
    main()
