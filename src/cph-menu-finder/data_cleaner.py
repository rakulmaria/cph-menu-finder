"""Helper functions for loading and cleaning the data used in the analysis notebooks.

Mainly used to get the two dataframes the analysis is built on, the Google Maps
restaurants and the LLM responses, and to clean them so they can be joined and
compared. find_chains() groups the Wolt venues into chains (Track B).

@author: Rakul Tórgarð & Claude Code
@review: Rakul Tórgarð

"""
import json

import re
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from config import *
from prepare_data import *

def trim_urls(df):
    url_prefix_pattern = re.compile(r'^(?:https?://)?(?:www\.)?', re.IGNORECASE)

    df['normalized_urls'] = df['menuLink'].str.replace(url_prefix_pattern, '', regex=True)
    df['normalized_urls'] = df['normalized_urls'].str.rstrip('/')

    return df


def get_df(file_path, possible_filter=None):
    """
    Mainly used to get the LLM responses as one dataframe for analysis.

    Reads the response csv files in file_path and
    - only reads the files matching possible_filter (a glob pattern, e.g. '2026100*'),
      or every csv file in the folder if no filter is given
    - unpacks the JSON answer into columns (id, name, hasFoundMenu, menuLink, format, source)
    - shortens the model name (openai/gpt-5.6-luna -> gpt-5.6-luna)
    Returns one row per restaurant per model
    """
    # only the files matching the filter (e.g. '2026100*'), otherwise every csv file in the folder
    files = sorted(file_path.glob(possible_filter if possible_filter else '*.csv'))
    cols_to_keep = ['model', 'batch_index', 'answer' ]

    dfs = []
    for f in files:
        df = pd.read_csv(f, usecols=cols_to_keep)

        # turn answer response to json and unpack it
        df['answer'] = df['answer'].apply(lambda a: json.loads(a) if isinstance(a, str) else {})
        df_answer = pd.json_normalize(df['answer'])
        df = df.drop(columns=['answer']).join(df_answer)

        df['model'] = df['model'].str.split('/').str[1]
        dfs.append(df)

    df = pd.concat(dfs, ignore_index=True)

    return df

def get_raw_data(file='copenhagen-bounds-full-raw.json'):
    """
    Mainly used to get the full Google Maps dataframe for analysis.

    Reads the raw Google Maps places data and
    - filters by operational restaurants only
    - filters away "unproper" restaurant types (hot dog stands etc.)
    - unpacks nested fields (name, price range, location)
    Keeps the columns relevant for analysis
    """
    df = pd.read_json(RAW_DATA_DIR / file)
    df = filter_dataframe(df)
    # unpack name
    df["name"] = df["displayName"].apply(lambda d: d["text"] if isinstance(d, dict) else d)

    cols_to_keep = [
        "id", 
        "name",
        "formattedAddress", 
        "primaryType",
        "types",
        "googleMapsUri",
        "websiteUri",
        "businessStatus",
        "rating", 
        "takeout",
        "delivery",
        "dineIn",
        "servesBreakfast",
        "servesLunch",
        "servesDinner",
        "servesBrunch",
        "servesDessert",
        "servesVegetarianFood",
        "priceLevel",
        "startPrice",
        "endPrice",
        "lat",
        "lon",
    ]

    # unpack price range
    price_range = pd.json_normalize(df['priceRange']).drop(columns=['startPrice.currencyCode', 'endPrice.currencyCode'])
    price_range.rename({'startPrice.units': 'startPrice', 'endPrice.units': 'endPrice'}, axis='columns', inplace=True)
    df = pd.concat([df, price_range], axis=1)

    # unwrap location
    df["lat"] = df["location"].apply(lambda x: x["latitude"])
    df["lon"] = df["location"].apply(lambda x: x["longitude"])

    # reindex and filter columns
    df = df[cols_to_keep]

    return df


def find_chains(venues, items, min_overlap=0.5):
    """
    Give every Wolt venue a chain number, so a chain can be counted once instead of once per address.

    Two venues are in the same chain when at least min_overlap of their item names are shared
    (Jaccard similarity: shared names / all names on the two menus). Chains with slightly different
    menus per address are still joined, because A ~ B and B ~ C puts A, B and C in one chain.
    Returns a Series with one chain number per row of venues.
    """
    names = items.dropna(subset="item").assign(name=lambda d: d["item"].str.lower().str.strip())
    names = names[["wolt_id", "name"]].drop_duplicates()

    # venue x item name matrix with a 1 where the venue's menu has that name
    venue_idx = {w: i for i, w in enumerate(venues.wolt_id)}
    name_idx = {n: i for i, n in enumerate(names.name.unique())}
    menus = csr_matrix((np.ones(len(names)), (names.wolt_id.map(venue_idx), names.name.map(name_idx))),
                       shape=(len(venues), len(name_idx)))

    shared = (menus @ menus.T).toarray()                 # number of names two venues have in common
    size = np.asarray(menus.sum(axis=1)).ravel()         # number of names on each menu
    jaccard = shared / (size[:, None] + size[None, :] - shared + 1e-9)
    _, chain = connected_components(csr_matrix(jaccard >= min_overlap), directed=False)
    return pd.Series(chain, index=venues.index, name="chain")
