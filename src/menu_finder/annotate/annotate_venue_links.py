"""Hand checks for linking Google Maps restaurants to Wolt venues (link_venues.py), in three queues:

    review      the pairs the rule can't decide (review tier, and accept pairs whose Wolt venue the
                rule gave to another restaurant). They become links only when checked as the
                same place here
    precision   a random sample of the restaurants the rule linked on its own: is the link right?
                Measures the precision of the rule
    recall      a random sample of the restaurants that are not linked: are they on Wolt after all?
                Measures how many restaurants the linking misses, and how many are on Wolt but
                missing from our Wolt data (a gap in the scrape, not in the linking)
evaluate_links.py counts the wrong and missed links in the precision and recall checks.

Codebook. Same place = the Wolt venue sells this Google Maps restaurant's own menu from this place:
    same place [y]   the same restaurant, or a branch of the chain at this location. A restaurant
                     with another name on Wolt only if the live Google Maps page (the link shown)
                     has the new name too, i.e. our Google data is out of date
    different  [n]   another restaurant or concept, even from the same owner or kitchen (virtual
                     brands, "Aroiidee by Kiin Kiin" for "Kiin Kiin"), a catering listing ("GRØD
                     Catering" for "Grød"), another business at the same address (food halls,
                     malls), or a new name the live Google Maps page doesn't have
When the Wolt venue is already linked to another Google restaurant (shown as a NOTE), [y] means
Google lists that same restaurant twice. Both listings then count as on Wolt.

The review and precision queues show one pair at a time: both names, types, addresses and links,
their distance, whether their addresses agree and how similar the names are. They ask [y] / [n]
and an optional note. In the review queue, once a restaurant is checked as the same place as one
Wolt venue, its other pairs are skipped.

The recall queue shows one restaurant and the Wolt venues in our data nearest to it. Search for it
on Wolt (the search link helps; if the live Google Maps page has a new name, search for that too),
then answer
    [1-5]   it is this Wolt venue in the list
    [w]     it is on Wolt, but not in the list: paste the Wolt link. A venue that isn't in our Wolt
            data is saved as on Wolt but missing from the data
    [n]     not on Wolt
    [?]     can't tell (closed, or no way to be sure)
and an optional note.

The queues are in the same order every run (review by restaurant name, the samples in their seeded
random order, see link_venues.py). Progress is saved after every single check, to link_reviews.csv
(review, precision) or recall_checks.csv (recall), so you can quit any time (Ctrl+C or 'q') and
re-run the script later to pick up where you left off. 'u' undoes the last check of this session.
link_venues.py only reads the checks: run it again afterwards to apply them.

Author: @Claude Code
Reviewed: @Rakul M. H. Tórgarð

Run from the terminal (in the root folder of the repository):
    uv run python src/menu_finder/annotate/annotate_venue_links.py --queue review
    uv run python src/menu_finder/annotate/annotate_venue_links.py --queue precision
    uv run python src/menu_finder/annotate/annotate_venue_links.py --queue recall
    uv run python src/menu_finder/prepare/link_venues.py         # applies the checks
    uv run python src/menu_finder/analyse/evaluate_links.py
"""

import argparse
import re
import sys
from urllib.parse import quote

import pandas as pd

from menu_finder.prepare.link_candidates import load_google, load_wolt
from menu_finder.prepare.link_venues import (LINK_REVIEW_FILE, RECALL_CHECK_FILE, add_tiers, base_result, best_per_restaurant,
                                         load_candidates, load_recall_checks, load_reviews, review_queue)

WOLT_URL = "https://wolt.com/da/dnk/copenhagen/restaurant/{slug}"
WOLT_SLUG = re.compile(r"wolt\.com/.*?/(?:restaurant|venue)/([^/?#]+)")
SEARCH_URL = "https://www.google.com/search?q={query}"
LABELS = {"y": "1", "n": "0"}
N_NEAREST = 5


def build_queue(queue, c, base, precision_ids, recall_ids):
    """The pairs (review, precision) or restaurants (recall) of a queue, before removing the checked ones."""
    if queue == "review":
        return review_queue(c, base).reset_index(drop=True)
    if queue == "precision":
        best = best_per_restaurant(base).loc[precision_ids].reset_index()
        return best.assign(wolt_linked_to="")
    return pd.DataFrame({"gm_id": recall_ids})


def remaining(queue, items):
    if queue == "recall":
        return items[~items.gm_id.isin(load_recall_checks().gm_id)].reset_index(drop=True)
    done = load_reviews()
    done = set(zip(done.gm_id, done.wolt_id))
    return items[[k not in done for k in zip(items.gm_id, items.wolt_id)]].reset_index(drop=True)


def maps_url(gp):
    # the part after & only tracks how the place was found
    return gp.googleMapsUri.split("&")[0]


def cuisine(wv):
    return f"({wv.cuisine})" if isinstance(wv.cuisine, str) else ""


def show_pair(pair, g, w, n_done, total):
    gp, wv = g.loc[pair.gm_id], w.loc[pair.wolt_id]
    print("\n" + "=" * 70)
    print(f"[{n_done + 1}/{total}]  {pair.dist_m:.0f} m apart, address {pair.addr_match}, "
          f"name similarity {pair.name_sim:.0f}   ({pair.evidence or 'no name, location or address in common'})")
    print(f"GOOGLE: {gp['name']}   ({gp.primaryType})")
    print(f"        {gp.formattedAddress}")
    print(f"        {maps_url(gp)}")
    print(f"WOLT:   {wv['name']}   {cuisine(wv)}")
    print(f"        {wv.address}")
    print(f"        {WOLT_URL.format(slug=wv.slug)}")
    if pair.n_google_at_addr > 1 or pair.n_wolt_at_addr > 1:
        print(f"        {pair.n_google_at_addr} Google restaurants and {pair.n_wolt_at_addr} Wolt venues at this address")
    if "name" not in pair.evidence:
        print("NAMES:  nothing in common. A new name counts only if the live Google Maps page above has it too")
    if pair.wolt_linked_to:
        print(f"NOTE:   this Wolt venue is already linked to Google's '{pair.wolt_linked_to}'.\n"
              f"        [y] = Google lists that same restaurant twice")
    print("=" * 70)


def show_restaurant(gp, nearest, w, linked_to, n_done, total):
    print("\n" + "=" * 70)
    print(f"[{n_done + 1}/{total}]  Is this restaurant on Wolt?")
    print(f"GOOGLE: {gp['name']}   ({gp.primaryType})")
    print(f"        {gp.formattedAddress}")
    print(f"        {maps_url(gp)}")
    print(f"        search: {SEARCH_URL.format(query=quote('site:wolt.com ' + gp['name']))}")
    print("NEAREST WOLT VENUES IN OUR DATA:")
    for k, row in enumerate(nearest.itertuples(), 1):
        wv = w.loc[row.wolt_id]
        print(f"  [{k}] {wv['name']}   {cuisine(wv)}, {row.dist_m:.0f} m, {wv.address}")
        print(f"      {WOLT_URL.format(slug=wv.slug)}")
        if row.wolt_id in linked_to:
            print(f"      already linked to Google's '{linked_to[row.wolt_id]}'")
    if nearest.empty:
        print("  (none within 300 m or at the same address)")
    print("=" * 70)


def prompt_pair():
    """Returns "1" (same place), "0" (different), or one of the commands s, u, q."""
    prompt = ("  [y] same place   [n] different place\n"
              "  [s] skip for now   [u] undo last   [q] save and quit\n"
              "  > ")
    while True:
        choice = input(prompt).strip().lower()
        if choice in LABELS:
            return LABELS[choice]
        if choice in ("s", "u", "q"):
            return choice
        print("  Invalid input, try again.\n")


def prompt_recall(n_listed):
    """Returns a position in the list (int), or one of w, n, ?, s, u, q."""
    pick = f"[1-{n_listed}] it is this Wolt venue   " if n_listed else ""
    prompt = (f"  {pick}[w] on Wolt, not listed   [n] not on Wolt   [?] can't tell\n"
              "  [s] skip for now   [u] undo last   [q] save and quit\n"
              "  > ")
    while True:
        choice = input(prompt).strip().lower()
        if choice.isdigit() and 1 <= int(choice) <= n_listed:
            return int(choice) - 1
        if choice in ("w", "n", "?", "s", "u", "q"):
            return choice
        print("  Invalid input, try again.\n")


def prompt_wolt_url(slug_to_id):
    """Asks for the Wolt link. Returns (wolt_id, url), with wolt_id "" if the venue is not in our
    Wolt data, or None to go back."""
    while True:
        url = input("  Wolt link (enter to go back): ").strip()
        if not url:
            return None
        m = WOLT_SLUG.search(url)
        if not m:
            print("  That is not a link to a Wolt venue (wolt.com/.../restaurant/<name>), try again.")
            continue
        if m.group(1) in slug_to_id:
            return slug_to_id[m.group(1)], url
        answer = input(f"  '{m.group(1)}' is not in our Wolt data. Save as on Wolt, but missing from our data? [y/n] ")
        if answer.strip().lower() == "y":
            return "", url


def check_pairs(queue, todo, total, g, w):
    reviews = load_reviews()
    n_done = total - len(todo)
    history = []        # (position in todo, same) of the checks made this session, for undo
    i = 0
    while i < len(todo):
        pair = todo.iloc[i]
        # a restaurant checked as the same place as one Wolt venue is linked, its other pairs can't change coverage
        if queue == "review" and any(todo.gm_id[j] == pair.gm_id and same == "1" for j, same in history):
            i += 1
            continue
        show_pair(pair, g, w, n_done, total)
        result = prompt_pair()

        if result == "q":
            print(f"\nSaved. {n_done}/{total} checked. Stored at {LINK_REVIEW_FILE}")
            sys.exit(0)
        if result == "s":
            i += 1
            continue
        if result == "u":
            if not history:
                print("  Nothing to undo in this session.")
                continue
            i, _ = history.pop()
            undone = todo.iloc[i]
            reviews = reviews[~((reviews.gm_id == undone.gm_id) & (reviews.wolt_id == undone.wolt_id))]
            reviews.to_csv(LINK_REVIEW_FILE, index=False)
            n_done -= 1
            print(f"  Undid '{undone.google_name}' / '{undone.wolt_name}'.")
            continue

        note = input("  note (optional, enter to skip): ").strip()
        row = {"gm_id": pair.gm_id, "wolt_id": pair.wolt_id, "same": result, "queue": queue, "note": note}
        reviews = pd.concat([reviews, pd.DataFrame([row])], ignore_index=True)
        reviews.to_csv(LINK_REVIEW_FILE, index=False)
        history.append((i, result))
        n_done += 1
        i += 1
    print(f"\nQueue done ({n_done}/{total} checked). Saved to {LINK_REVIEW_FILE}. Run link_venues.py to apply them.")


def check_recall(todo, total, c, g, w, linked_to):
    checks = load_recall_checks()
    slug_to_id = dict(zip(w.slug, w.index))
    n_done = total - len(todo)
    history = []        # positions in todo of the checks made this session, for undo
    i = 0
    while i < len(todo):
        gm_id = todo.gm_id[i]
        nearest = c[c.gm_id == gm_id].sort_values("dist_m").head(N_NEAREST).reset_index(drop=True)
        show_restaurant(g.loc[gm_id], nearest, w, linked_to, n_done, total)
        result = prompt_recall(len(nearest))

        if result == "q":
            print(f"\nSaved. {n_done}/{total} checked. Stored at {RECALL_CHECK_FILE}")
            sys.exit(0)
        if result == "s":
            i += 1
            continue
        if result == "u":
            if not history:
                print("  Nothing to undo in this session.")
                continue
            i = history.pop()
            checks = checks[checks.gm_id != todo.gm_id[i]]
            checks.to_csv(RECALL_CHECK_FILE, index=False)
            n_done -= 1
            print(f"  Undid '{g.loc[todo.gm_id[i], 'name']}'.")
            continue

        if isinstance(result, int):
            wolt_id = nearest.wolt_id[result]
            on_wolt, url = "1", WOLT_URL.format(slug=w.loc[wolt_id, "slug"])
        elif result == "w":
            found = prompt_wolt_url(slug_to_id)
            if found is None:
                continue
            on_wolt, (wolt_id, url) = "1", found
        else:
            on_wolt, wolt_id, url = ("0" if result == "n" else "?"), "", ""

        note = input("  note (optional, enter to skip): ").strip()
        row = {"gm_id": gm_id, "on_wolt": on_wolt, "wolt_id": wolt_id, "wolt_url": url, "note": note}
        checks = pd.concat([checks, pd.DataFrame([row])], ignore_index=True)
        checks.to_csv(RECALL_CHECK_FILE, index=False)
        history.append(i)
        n_done += 1
        i += 1
    print(f"\nQueue done ({n_done}/{total} checked). Saved to {RECALL_CHECK_FILE}. Run evaluate_links.py.")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--queue", choices=["review", "precision", "recall"], default="review")
    args = parser.parse_args()

    c = add_tiers(load_candidates())
    g = load_google().set_index("id", drop=False)
    w = load_wolt().set_index("wolt_id", drop=False)
    base, precision_ids, recall_ids = base_result(c, list(g.id))
    items = build_queue(args.queue, c, base, precision_ids, recall_ids)
    todo = remaining(args.queue, items)
    print(f"{args.queue}: {len(items) - len(todo)}/{len(items)} checked, {len(todo)} remaining.")

    if args.queue == "recall":
        best_wolt = base.drop_duplicates("wolt_id")
        check_recall(todo, len(items), c, g, w, dict(zip(best_wolt.wolt_id, best_wolt.google_name)))
    else:
        check_pairs(args.queue, todo, len(items), g, w)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print(f"\n\nStopped. Progress up to the last check is stored in {LINK_REVIEW_FILE} / {RECALL_CHECK_FILE}")
