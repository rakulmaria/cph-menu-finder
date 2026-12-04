"""
List the Wolt venues that match_venues.py did not match to a Google Maps restaurant, with the
most likely reason, so they can be inspected by hand.

The coverage population is the Track A one (operational, "proper" restaurant types), so many
Wolt venues have no counterpart there by design. To see what each one is, it is compared with
ALL places in the raw Google Maps data (any type, any status), using the same name and address
features and the same accept rule as match_venues.py.

Reasons, checked in this order (the first that applies is given):
    virtual            Wolt address is "Dette er et virtuelt sted" (a brand without a place of
                       its own, or a restaurant hiding its address)
    second_listing     the same place is a Google restaurant, but that one is already matched to
                       another Wolt venue (one-to-one), e.g. a catering listing or a second brand
    not_a_restaurant   the same place is on Google, but with a type the Track A filter drops
                       (meal_takeaway, kebab_shop, sandwich_shop, cafe, ...) or not operational
    possible_miss      a Google restaurant within MAX_MATCH_DIST_M with a similar name
                       (similarity POSSIBLE_MISS_SIM-89) that the rule rejected. Check these
    shared_address     shares its address with another Wolt venue (several brands from one
                       kitchen, food halls)
    other_business     a Google place within NEARBY_DIST_M, but a different business
    nothing_nearby     no Google place of any type within NEARBY_DIST_M

The reasons are a first sort by rule, not verified by hand.

Outputs:
    data/coverage/wolt_unmatched.csv   one row per unmatched Wolt venue, sorted by reason, with the
                                       closest same-place or nearest Google place and the
                                       features behind the reason

@author: Claude Code
@review: Rakul Tórgarð

Usage:
    uv run python inspect_unmatched.py
"""
import sys

import numpy as np
import pandas as pd

from config import *
from match_venues import (MAX_CANDIDATE_DIST_M, MAX_CONTAINED_DIST_M, MAX_MATCH_DIST_M, MIN_SIM, NOT_SAME, contained, core_name,
                          distances_m, name_similarity, street_number, words)
from prepare_data import is_restaurant_type

RAW_FILE = RAW_DATA_DIR / "copenhagen-bounds-full-raw.json"
NEARBY_DIST_M = 50
POSSIBLE_MISS_SIM = 60
REASONS = ["virtual", "second_listing", "not_a_restaurant", "possible_miss",
           "shared_address", "other_business", "nothing_nearby"]


def load_raw_google():
    """Every place in the raw Google Maps data, with proper = what the coverage population keeps."""
    raw = pd.read_json(RAW_FILE)
    raw["name"] = raw.displayName.map(lambda d: d["text"] if isinstance(d, dict) else d)
    raw["lat"] = raw.location.map(lambda x: x["latitude"])
    raw["lon"] = raw.location.map(lambda x: x["longitude"])
    raw["proper"] = (is_restaurant_type(raw.primaryType).to_numpy() & (raw.businessStatus == "OPERATIONAL"))
    raw["addr"] = raw.formattedAddress.map(street_number)
    return raw[["id", "name", "primaryType", "businessStatus", "formattedAddress", "addr", "lat", "lon", "proper"]]


def same_place(gm_name, gm_addr, wolt_name, wolt_addr, dist):
    """The accept rule of match_venues.candidates() for one pair: (accepted, similarity)."""
    streets = [a.split(" ")[0] for a in (gm_addr, wolt_addr) if isinstance(a, str)]
    a, b = core_name(gm_name, streets), core_name(wolt_name, streets)
    sim = name_similarity(a, b)
    same_addr = isinstance(gm_addr, str) and gm_addr == wolt_addr
    accepted = (dist <= MAX_MATCH_DIST_M and (words(gm_name) == words(wolt_name) or sim >= MIN_SIM)) \
        or (contained(a, b) and (same_addr or dist <= MAX_CONTAINED_DIST_M))
    return accepted and (gm_name, wolt_name) not in NOT_SAME, sim


def main():
    for f in (COVERAGE_DATA_DIR / "wolt_coverage.csv", COVERAGE_DATA_DIR / "gmaps_coverage.csv"):
        if not f.exists():
            sys.exit(f"{f} not found, run match_venues.py first")
    wolt = pd.read_csv(COVERAGE_DATA_DIR / "wolt_coverage.csv")
    gm = pd.read_csv(COVERAGE_DATA_DIR / "gmaps_coverage.csv")
    raw = load_raw_google().reset_index(drop=True)

    unmatched = wolt[~wolt.matched].reset_index(drop=True)
    # which Wolt venue each matched Google restaurant went to, to name it for second listings
    matched_to = gm.dropna(subset="wolt_id").set_index("id").wolt_name
    wolt_per_addr = wolt.addr.value_counts()
    dist = distances_m(unmatched, raw)

    rows = []
    for k, venue in unmatched.iterrows():
        near = np.where(dist[k] < MAX_CANDIDATE_DIST_M)[0]
        # the same place on Google (any type), and the most similar proper restaurant
        same, best_proper = None, None
        for j in near:
            place = raw.loc[j]
            accepted, sim = same_place(place["name"], place.addr, venue["name"], venue.addr, dist[k, j])
            if accepted and (same is None or sim > same[1]):
                same = (j, sim)
            # a pair checked by hand to be different places is no possible miss either
            if place.proper and dist[k, j] <= MAX_MATCH_DIST_M and (place["name"], venue["name"]) not in NOT_SAME \
                    and (best_proper is None or sim > best_proper[1]):
                best_proper = (j, sim)

        if venue.virtual:
            reason, shown = "virtual", same or best_proper
        elif same is not None and raw.proper[same[0]]:
            reason, shown = "second_listing", same
        elif same is not None:
            reason, shown = "not_a_restaurant", same
        elif best_proper is not None and best_proper[1] >= POSSIBLE_MISS_SIM:
            reason, shown = "possible_miss", best_proper
        elif isinstance(venue.addr, str) and wolt_per_addr.get(venue.addr, 0) > 1:
            reason, shown = "shared_address", None
        elif dist[k].min() <= NEARBY_DIST_M:
            reason, shown = "other_business", None
        else:
            reason, shown = "nothing_nearby", None
        # with nothing better to show, show the nearest Google place of any type
        j, sim = shown if shown is not None else (int(dist[k].argmin()), None)

        place = raw.loc[j]
        rows.append({
            "reason": reason,
            "wolt_id": venue.wolt_id, "name": venue["name"], "address": venue.address,
            "cuisine": venue.cuisine, "area": venue.area,
            "google_name": place["name"], "google_type": place.primaryType,
            "google_status": place.businessStatus, "google_address": place.formattedAddress,
            "google_dist_m": round(dist[k, j], 1), "google_sim": sim,
            "google_matched_to": matched_to.get(place.id, ""),
        })

    out = pd.DataFrame(rows)
    out["reason"] = pd.Categorical(out.reason, categories=REASONS, ordered=True)
    out = out.sort_values(["reason", "google_type", "name"])
    out.to_csv(COVERAGE_DATA_DIR / "wolt_unmatched.csv", index=False)

    print(f"{len(out)} unmatched Wolt venues, saved to {COVERAGE_DATA_DIR / 'wolt_unmatched.csv'}")
    print(out.reason.value_counts(sort=False).to_string())
    print("\nGoogle type of not_a_restaurant:")
    print(out[out.reason == "not_a_restaurant"].google_type.value_counts().head(15).to_string())


if __name__ == "__main__":
    main()
