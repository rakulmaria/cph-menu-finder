"""The raw Google Maps data in numbers: which fields are set, and which places the filtering removes.

Uses the raw file with all the places that were collected, and the same filter as prepare_data.py. Only
reads the file, nothing is collected from Google.

Steps, each writing its numbers to the results file:
    1. Fields. For how many places each field is set. In the report, name comes from displayName, lat and lon
       from location, and startPrice and endPrice from priceRange.
    2. Filtering. How many places and primary types are left when only the operational places are kept, and
       then only the "proper" restaurant types.
    3. Removed types. Every primary type that the filter removes, with the number of places and how many of
       them are operational.

Output:
    results/google_data.txt    all the numbers and tables

@author: Rakul Tórgarð & Claude Code
@review: Rakul Tórgarð

Run from the terminal (in the root folder of the repository):
    uv run python src/menu_finder/analyse/analyse_google_data.py
"""
import sys

import pandas as pd

from menu_finder.shared.config import *
from menu_finder.prepare.prepare_data import filter_dataframe, is_restaurant_type
from menu_finder.shared.results import write_results

RAW_FILE = RAW_DATA_DIR / "copenhagen-bounds-full-raw.json"


def analyse_fields(places):
    print("--- 1. fields")
    print(f"{len(places):,} places with {places.shape[1]} fields. Number of places each field is set for:")
    print(places.notna().sum().to_string())


def analyse_filtering(places):
    print("\n--- 2. filtering")
    steps = {
        "all places": places,
        "operational": places[places.businessStatus == "OPERATIONAL"],
        "operational and a restaurant type": filter_dataframe(places),
    }
    print(pd.DataFrame({
        "places": {step: len(df) for step, df in steps.items()},
        "primary types": {step: df.primaryType.nunique() for step, df in steps.items()},
    }).to_string())


def analyse_removed_types(places):
    print("\n--- 3. removed primary types")
    removed = places[~is_restaurant_type(places.primaryType)]
    table = (
        removed.assign(primaryType=removed.primaryType.fillna("missing"), operational=removed.businessStatus == "OPERATIONAL")
        .groupby("primaryType")
        .agg(places=("id", "size"), operational=("operational", "sum"))
        .sort_values(["places", "primaryType"], ascending=[False, True])
    )
    table.loc["total"] = table.sum()
    print(table.to_string())


def main():
    if not RAW_FILE.exists():
        sys.exit(f"{RAW_FILE} not found, it holds the places collected from the Google Maps API")
    places = pd.read_json(RAW_FILE)

    with write_results("google_data.txt"):
        analyse_fields(places)
        analyse_filtering(places)
        analyse_removed_types(places)


if __name__ == "__main__":
    main()
