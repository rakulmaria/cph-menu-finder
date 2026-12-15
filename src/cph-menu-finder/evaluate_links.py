"""
Step 3 of linking Google Maps restaurants to Wolt venues: how many Track A restaurants are on Wolt,
how sure we can be, and how much the answer depends on the linking choices.

The linking makes two kinds of errors, and both bias coverage: a wrong link makes it too high, a
missed one too low. They are measured on the two random samples of link_venues.py, checked by hand
with annotate_venue_links.py. Missed links are measured separately from restaurants that are on
Wolt but missing from our Wolt data: the first is an error of the linking, the second of the scrape.

Writes to results/evaluate_links.txt
    1. Coverage of the Track A restaurants
           rule only, strict     accept tier
           rule only, lenient    accept + review tiers, as if every review pair were the same place
           rule + review checks  the result the samples are drawn from
           all checks            also with the fixes made during validation (the data as it is used)
    2. Sensitivity: rule-only coverage for other values of NEAR_M and NAME_STRONG
    3. Precision of the rule: the share of the sampled rule-linked restaurants checked as the
       same place
    4. Misses: of the sampled restaurants that are not linked, the share that is on Wolt and in our
       data (missed by the linking), on Wolt but not in our data (missed by the scrape), not on Wolt
       and can't tell. Shares are of the restaurants that could be decided (not "can't tell")
    5. Corrected coverage. Restaurants linked by a review check count as on Wolt, those linked by
       the rule alone count with the measured precision, and the unlinked ones with the measured
       miss rate:
           (checked + rule x precision + not linked x miss rate) / restaurants
       The interval uses the lower (upper) 95% bounds of both rates together, so it is wider than
       a joint interval would be. On Wolt at all adds the restaurants missing from the scrape
All intervals are 95% Wilson score intervals.

@author: Claude Code
@review: Rakul Tórgarð

Usage:
    uv run python evaluate_links.py
"""
import pandas as pd
from statsmodels.stats.proportion import proportion_confint

from link_candidates import load_google
from link_venues import (NAME_STRONG, NEAR_M, add_tiers, base_result, best_per_restaurant, hand_checks,
                         load_candidates, load_recall_checks, load_reviews, resolve)
from results import write_results

NEAR_M_VALUES = [25, NEAR_M, 100]
NAME_STRONG_VALUES = [80, NAME_STRONG, 100]
NO_CHECKS = pd.DataFrame(columns=["gm_id", "wolt_id", "same", "queue"])


def rate(k, n):
    """(share, low, high) with a 95% Wilson interval, or None when nothing is checked."""
    if n == 0:
        return None
    low, high = proportion_confint(k, n, alpha=0.05, method="wilson")
    return k / n, low, high


def fmt(r):
    return "not checked yet" if r is None else f"{r[0]:.1%}  [{r[1]:.1%}, {r[2]:.1%}]"


def main():
    candidates = load_candidates()
    c = add_tiers(candidates)
    restaurant_ids = list(load_google().id)
    n = len(restaurant_ids)

    print(f"--- 1. coverage of the {n} Track A restaurants")
    base, precision_ids, recall_ids = base_result(c, restaurant_ids)
    rows = {
        "rule only, strict (accept)": resolve(c, NO_CHECKS),
        "rule only, lenient (accept + review)": resolve(c, NO_CHECKS, ("accept", "review")),
        "rule + review checks": base,
        "all checks": resolve(c, hand_checks(["review", "precision", "recall"])),
    }
    for name, links in rows.items():
        k = links.gm_id.nunique()
        print(f"  {name:<38} {k:>5}  {k / n:.1%}")

    print("\n--- 2. sensitivity: rule-only coverage (strict) for other thresholds")
    table = pd.DataFrame(index=pd.Index(NEAR_M_VALUES, name="NEAR_M"), columns=pd.Index(NAME_STRONG_VALUES, name="NAME_STRONG"))
    for near_m in NEAR_M_VALUES:
        for name_strong in NAME_STRONG_VALUES:
            links = resolve(add_tiers(candidates, near_m=near_m, name_strong=name_strong), NO_CHECKS)
            table.loc[near_m, name_strong] = f"{links.gm_id.nunique() / n:.1%}"
    print(table.to_string())

    print("\n--- 3. precision of the rule")
    best = best_per_restaurant(base)
    reviews = load_reviews().drop_duplicates(["gm_id", "wolt_id"], keep="last")
    same = dict(zip(zip(reviews.gm_id, reviews.wolt_id), reviews.same))
    checked = [same.get((gm_id, best.wolt_id[gm_id])) for gm_id in precision_ids]
    checked = [s for s in checked if s is not None]
    precision = rate(checked.count("1"), len(checked))
    print(f"  {len(checked)} of {len(precision_ids)} sampled rule links checked, {checked.count('1')} the same place")
    print(f"  precision {fmt(precision)}")

    print("\n--- 4. restaurants not linked")
    recall = load_recall_checks()
    recall = recall[recall.gm_id.isin(recall_ids)].drop_duplicates("gm_id", keep="last")
    on_wolt, in_data = recall.on_wolt == "1", recall.wolt_id != ""
    is_missed, is_not_scraped = on_wolt & in_data, on_wolt & ~in_data
    decided = recall.on_wolt.isin(["1", "0"]).sum()
    missed, not_scraped = rate(is_missed.sum(), decided), rate(is_not_scraped.sum(), decided)
    print(f"  {len(recall)} of {len(recall_ids)} sampled restaurants checked, {decided} could be decided")
    print(f"  on Wolt, in our data (missed by the linking)    {is_missed.sum():>4}  {fmt(missed)}")
    print(f"  on Wolt, not in our data (missed by the scrape) {is_not_scraped.sum():>4}  {fmt(not_scraped)}")
    print(f"  not on Wolt                                     {(recall.on_wolt == '0').sum():>4}")
    print(f"  can't tell                                      {(recall.on_wolt == '?').sum():>4}")

    print("\n--- 5. corrected coverage")
    n_checked, n_rule = (best.source != "rule").sum(), (best.source == "rule").sum()
    n_unlinked = n - n_checked - n_rule
    print(f"  linked by a review check {n_checked}, by the rule alone {n_rule}, not linked {n_unlinked}")
    if precision is None or missed is None:
        print("  needs both samples checked: annotate_venue_links.py --queue precision / --queue recall")
        return
    # i = 0 point estimate, 1 lower bound, 2 upper bound
    for name, gap in [("in our Wolt data", (0, 0, 0)), ("on Wolt at all", not_scraped)]:
        estimate = [(n_checked + n_rule * precision[i] + n_unlinked * (missed[i] + gap[i])) / n for i in range(3)]
        print(f"  {name:<18} {fmt(estimate)}")


if __name__ == "__main__":
    with write_results("evaluate_links.txt"):
        main()
