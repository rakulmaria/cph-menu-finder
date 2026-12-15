"""The Wolt data in numbers: what was collected, and how much of it the ingredient annotation covers.

Uses the full Copenhagen data in data/wolt/copenhagen/. Only counts are written to the results file, no
names or addresses of venues, as the Wolt data itself must not be published.

Steps, each writing its numbers to the results file:
    1. Venues. How many there are, how many values each field has, how many are virtual brands
       (delivery-only, without an address of their own) and how many have no menu items.
    2. Menu items. How many there are, how many values each field has, the categories (free text written
       by the venues, counted in lowercase) and how many items have a description, in total and per venue.
    3. Ingredient candidates: the raw ingredients build_wolt_data_model.py found in the descriptions, and
       how many of them were annotated with annotate_ingredients.py. Candidates with n = 0 are left out:
       they come from an earlier run of build_wolt_data_model.py and are in no menu item any more.

Output:
    results/wolt.txt    all the numbers and tables

@author: Rakul Tórgarð & Claude Code
@review: Rakul Tórgarð

Run from the terminal (in the root folder of the repository):
    uv run python src/menu_finder/analyse/analyse_wolt.py
"""
import sys

import pandas as pd

from menu_finder.prepare.build_wolt_data_model import paths, read_ingredients
from menu_finder.shared.config import *
from menu_finder.prepare.link_candidates import VIRTUAL_ADDRESS
from menu_finder.shared.results import write_results

AREA = "copenhagen"
WOLT_DIR = WOLT_DATA_DIR / AREA
TOP_CATEGORIES = 20


def analyse_venues(venues, items):
    print("--- 1. venues")
    print(f"{len(venues):,} venues. Values per field:")
    print(venues.notna().sum().to_string())
    print(f"\nvirtual brands: {venues.address.str.contains(VIRTUAL_ADDRESS, na=False, regex=False).sum()}")

    without_items = venues[~venues.wolt_id.isin(items.wolt_id)]
    downloaded = without_items.slug.map(lambda slug: (WOLT_DIR / "assortments" / f"{slug}.json").exists())
    print(f"venues with menu items: {items.wolt_id.nunique():,}, without: {len(without_items)} "
          f"({downloaded.sum()} with an empty menu, {(~downloaded).sum()} whose menu could not be downloaded)")


def analyse_items(items):
    print("\n--- 2. menu items")
    print(f"{len(items):,} items. Values per field:")
    print(items.notna().sum().to_string())

    category = items.category.str.strip().str.lower()
    print(f"\n{category.nunique():,} different category names. The {TOP_CATEGORIES} most common, by number of items:")
    print(category.value_counts().head(TOP_CATEGORIES).to_string(header=False))

    has_description = items.description.fillna("").str.strip() != ""
    words = items.description[has_description].str.split().str.len()
    print(f"\nitems with a description: {has_description.sum():,} ({has_description.mean():.0%}), median length {words.median():.0f} words")
    share_per_venue = has_description.groupby(items.wolt_id).mean()
    print(f"venues without any descriptions: {(share_per_venue == 0).sum()}, venues that describe every item: {(share_per_venue == 1).sum()}")


def analyse_ingredients(ingredients):
    print("\n--- 3. ingredient candidates")
    candidates = ingredients[ingredients.n > 0]
    annotated = candidates[candidates.is_ingredient != ""]
    food = annotated[annotated.is_ingredient == "1"]
    print(f"{len(candidates):,} unique candidates, {candidates.n.sum():,} occurrences in the menu items "
          f"({len(ingredients) - len(candidates)} more from an earlier run are left out)")
    print(f"annotated: {len(annotated):,} ({len(annotated) / len(candidates):.1%} of the candidates, "
          f"{annotated.n.sum() / candidates.n.sum():.1%} of the occurrences), all that appear {annotated.n.min()} times or more")
    print(f"marked as food: {len(food)}, as not food: {len(annotated) - len(food)}")
    print(f"unique ingredients after correcting the names: {food.ingredient_verified.nunique()}")


def main():
    _, ingredients_path = paths(AREA)
    if not (WOLT_DIR / "items.csv").exists():
        sys.exit(f"{WOLT_DIR / 'items.csv'} not found, run wolt_menus.py --area {AREA} first")
    if not ingredients_path.exists():
        sys.exit(f"{ingredients_path} not found, run build_wolt_data_model.py --area {AREA} first")
    venues = pd.read_csv(WOLT_DIR / "venues.csv")
    items = pd.read_csv(WOLT_DIR / "items.csv")

    with write_results("wolt.txt"):
        analyse_venues(venues, items)
        analyse_items(items)
        analyse_ingredients(read_ingredients(ingredients_path))


if __name__ == "__main__":
    main()
