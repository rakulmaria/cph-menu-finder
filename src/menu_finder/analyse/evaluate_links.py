"""
Step 3 of linking Google Maps restaurants to Wolt venues: how many Track A restaurants are on Wolt,
and how often the linking rule is wrong.

The linking can make two kinds of errors: a wrong link makes coverage too high, a missed one too low.
They are measured on the two random samples of link_venues.py, checked by hand with
annotate_venue_links.py. Missed links are counted separately from restaurants that are on Wolt but
missing from our Wolt data: the first is an error of the linking, the second of the scrape.

Writes to results/evaluate_links.txt
    1. Coverage of the Track A restaurants, split by how they were linked: by the rule alone or by a
       manual check
    2. Wrong links: how many of the sampled rule-linked restaurants were checked as the same place
    3. Missed links: how many of the sampled restaurants that are not linked are on Wolt and in our data
       (missed by the linking), on Wolt but not in our data (missed by the scrape), not on Wolt, or
       can't be told

@author: Claude Code
@review: Rakul Tórgarð

Usage:
    uv run python src/menu_finder/analyse/evaluate_links.py
"""
from menu_finder.prepare.link_candidates import load_google
from menu_finder.prepare.link_venues import add_tiers, base_result, best_per_restaurant, load_candidates, load_recall_checks, load_reviews
from menu_finder.shared.results import write_results


def main():
    restaurant_ids = list(load_google().id)
    n = len(restaurant_ids)
    base, precision_ids, recall_ids = base_result(add_tiers(load_candidates()), restaurant_ids)
    best = best_per_restaurant(base)

    print(f"--- 1. coverage of the {n} Track A restaurants")
    n_rule, n_checked = (best.source == "rule").sum(), (best.source != "rule").sum()
    for name, k in [("linked by the rule alone", n_rule), ("linked by a manual check", n_checked),
                    ("on Wolt in total", n_rule + n_checked), ("not linked", n - n_rule - n_checked)]:
        print(f"  {name:<26} {k:>5}  {k / n:.1%}")

    print("\n--- 2. wrong links: a sample of the restaurants linked by the rule alone")
    reviews = load_reviews().drop_duplicates(["gm_id", "wolt_id"], keep="last")
    same = dict(zip(zip(reviews.gm_id, reviews.wolt_id), reviews.same))
    checked = [same.get((gm_id, best.wolt_id[gm_id])) for gm_id in precision_ids]
    checked = [s for s in checked if s is not None]
    print(f"  {len(checked)} of {len(precision_ids)} sampled links checked, {checked.count('1')} the same place")

    print("\n--- 3. missed links: a sample of the restaurants not linked")
    recall = load_recall_checks()
    recall = recall[recall.gm_id.isin(recall_ids)].drop_duplicates("gm_id", keep="last")
    on_wolt, in_data = recall.on_wolt == "1", recall.wolt_id != ""
    is_missed, is_not_scraped = on_wolt & in_data, on_wolt & ~in_data
    print(f"  {len(recall)} of {len(recall_ids)} sampled restaurants checked")
    print(f"  on Wolt, in our data (missed by the linking)    {is_missed.sum():>4}")
    print(f"  on Wolt, not in our data (missed by the scrape) {is_not_scraped.sum():>4}")
    print(f"  not on Wolt                                     {(recall.on_wolt == '0').sum():>4}")
    print(f"  can't tell                                      {(recall.on_wolt == '?').sum():>4}")


if __name__ == "__main__":
    with write_results("evaluate_links.txt"):
        main()
