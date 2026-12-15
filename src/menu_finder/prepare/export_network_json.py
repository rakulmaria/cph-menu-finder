"""Export the Noise-Corrected ingredient network as a JSON file for the interactive D3 plot
in plots/d3_interactive_plots/network.html.

The page lets the reader pick any δ with a slider, so instead of one file per δ this script
writes every pair once, with its z-score (z = score / sdev_cij). backboning.thresholding keeps a
pair when z > δ, so the page can do the same filtering in the browser.

Steps:
    1. Build the verified (item, ingredient) table, as in prepare_network.py.
    2. Run the NC backboning on the edge list (EDGES_FILE) and compute z for every pair.
    3. Keep the pairs with z > MIN_DELTA (the loosest δ the slider can show).
    4. For every whole-number δ on the slider, build the backbone as a networkx graph and detect
       communities with networkx's Leiden: it maximises modularity with resolution 2 (above 1, so
       the communities are smaller than with standard modularity), with the edges weighted by the NC
       score (not by nij). The communities of each δ are ranked by size (0 = largest, ties broken
       by the alphabetically first member), so a colour means roughly the same from one δ to the
       next. A node that is not in the backbone at that δ gets -1.
       networkx's Leiden depends on Python's string hashing, so seed=42 alone does not give the
       same communities in every run. Run with a fixed PYTHONHASHSEED (see below) to reproduce them.
       The report uses PYTHONHASHSEED=16: in 100 runs with hash seeds 0-99, 18 communities at
       δ = 72 was the most common outcome (52 runs), and hash seed 16 gives one of those partitions.
    5. For every δ, compute the modularity Q of the communities found in step 4 on that backbone
       (networkx's modularity with the standard resolution 1 and the same NC score weights). Leiden
       maximised modularity with resolution 2, but Q at resolution 1 is the value that can be compared
       with other networks: around 0.3 and above means clearly more edges inside the communities than
       expected by chance.
    6. Write nodes (name, category, number of items, and the community per δ for each algorithm),
       links (source, target, nij, z) and the modularity per δ for each algorithm.

    7. Write every pair of the full network (before backboning) to a second file, as
       [node index, node index, weight]. The page loads it only when "show full network" is switched
       on, and draws it faintly behind the backbone.

Options:
    --modularity-only   do not detect communities again: read the communities already stored in
                        network.json, add the modularity per δ to it (step 5) and write it back.
                        Use this to keep the communities of an earlier run.

Output:
    plots/d3_interactive_plots/network.json         {"categories": {...colours}, "deltas": [min, max], "nodes": [...], "links": [...],
                                                     "modularity": {"leiden": [Q at δ = 2, 3, ..., MAX_DELTA]}}
    plots/d3_interactive_plots/network_full.json    {"links": [[i, j, weight], ...]}, i and j index into "nodes" above

@author: Rakul Tórgarð & Claude Code
@review: Rakul Tórgarð

Run from the terminal (in the root folder of the repository), with a fixed hash seed so the communities can be reproduced:
    PYTHONHASHSEED=16 uv run python src/menu_finder/prepare/export_network_json.py
Add the modularity to an existing network.json, keeping its communities:
    uv run python src/menu_finder/prepare/export_network_json.py --modularity-only
Then serve the folder and open the page:
    cd plots/d3_interactive_plots && python3 -m http.server 8000
"""

import argparse
import json
import sys

from menu_finder.shared import backboning
import networkx as nx
import pandas as pd
import matplotlib.pyplot as plt
from menu_finder.annotate.annotate_ingredient_categories import CATEGORIES
from menu_finder.shared.config import *
from menu_finder.prepare.prepare_network import read_data

MIN_DELTA = 1.28     # the loosest δ on the slider; pairs below it are never shown
MAX_DELTA = 200      # the highest δ on the slider

ALGORITHMS = {
    "leiden": lambda g: nx.community.leiden_communities(g, weight="score", metric='modularity', resolution=2, seed=42),
}
EDGES_FILE = NETWORK_DATA_DIR / "edges-2026-11-18.csv"
OUTPUT = PLOTS_DIR / "d3_interactive_plots" / "network.json"
OUTPUT_FULL = PLOTS_DIR / "d3_interactive_plots" / "network_full.json"


def communities_per_delta(pairs, names, detect):
    """For each whole-number δ from 2 to MAX_DELTA, the community that `detect` finds for every
    ingredient in that backbone (ranked by size, 0 = largest), or -1 when it is not in the backbone."""
    result = {n: [] for n in names}
    for delta in range(2, MAX_DELTA + 1):
        backbone = pairs[pairs.z > delta]          # same rule as backboning.thresholding
        graph = nx.from_pandas_edgelist(backbone, "src", "trg", edge_attr="score")
        found = detect(graph)
        # biggest first; the smallest name breaks ties so the ranking does not depend on set order
        found = sorted(found, key=lambda c: (-len(c), min(c)))
        rank = {n: i for i, c in enumerate(found) for n in c}
        for n in names:
            result[n].append(rank.get(n, -1))
    return result


def modularity_per_delta(pairs, communities):
    """For each whole-number δ from 2 to MAX_DELTA, the modularity Q of the given communities on that
    backbone. `communities` maps every ingredient to its community per δ (-1 = not in the backbone),
    as communities_per_delta returns it, so the communities are not detected again here."""
    result = []
    for i, delta in enumerate(range(2, MAX_DELTA + 1)):
        backbone = pairs[pairs.z > delta]          # same rule as backboning.thresholding
        graph = nx.from_pandas_edgelist(backbone, "src", "trg", edge_attr="score")
        groups = {}
        for name, found in communities.items():
            if found[i] >= 0:
                groups.setdefault(found[i], set()).add(name)
        q = nx.community.modularity(graph, groups.values(), weight="score", resolution=1)
        result.append(round(q, 4))
    return result


def nc_pairs():
    """Every pair of the NC backbone with z > MIN_DELTA, with its z-score (z = score / sdev_cij)."""
    table, _, _ = backboning.read(EDGES_FILE, column_of_interest="weight",
                                  triangular_input=True, consider_self_loops=False, undirected=True, sep=",")
    nc_table = backboning.noise_corrected(table, undirected=True)

    pairs = nc_table[nc_table.src < nc_table.trg].copy()    # every pair is stored in both directions
    pairs["z"] = pairs.score / pairs.sdev_cij
    pairs = pairs.dropna(subset="z")
    return pairs[pairs.z > MIN_DELTA].sort_values("z", ascending=False)


def add_modularity_only():
    """Add the modularity per δ to the existing network.json, using the communities stored in it."""
    if not OUTPUT.exists():
        sys.exit(f"{OUTPUT} not found, run export_network_json.py first")
    data = json.loads(OUTPUT.read_text())
    pairs = nc_pairs()
    data["modularity"] = {
        algorithm: modularity_per_delta(pairs, {n["id"]: n["communities"][algorithm] for n in data["nodes"]})
        for algorithm in data["nodes"][0]["communities"]
    }
    OUTPUT.write_text(json.dumps(data, ensure_ascii=False))
    for algorithm, q in data["modularity"].items():
        print(f"{algorithm}: modularity at δ = 72 is {q[72 - 2]}")
    print(f"added the modularity per δ to {OUTPUT}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--modularity-only", action="store_true",
                        help="add the modularity to the existing network.json without detecting communities again")
    args = parser.parse_args()
    if args.modularity_only:
        add_modularity_only()
        return

    dishes_ingredients = read_data()
    n_items = dishes_ingredients.ingredient.value_counts()
    categories = pd.read_csv(WOLT_DATA_DIR / "copenhagen" / "categories.csv").set_index("ingredient_verified").category

    pairs = nc_pairs()

    # only ingredients that are in at least one pair; the rest could never be drawn
    names = sorted(set(pairs.src) | set(pairs.trg))
    communities = {algorithm: communities_per_delta(pairs, names, detect) for algorithm, detect in ALGORITHMS.items()}
    modularity = {algorithm: modularity_per_delta(pairs, found) for algorithm, found in communities.items()}
    nodes = [{"id": n, "category": categories[n], "n": int(n_items[n]),
              "communities": {algorithm: found[n] for algorithm, found in communities.items()}} for n in names]
    links = [{"source": r.src, "target": r.trg, "nij": int(r.nij), "z": round(float(r.z), 3)}
             for r in pairs.itertuples()]

    # one colour per category
    colors = {name: "#%02x%02x%02x" % tuple(int(255 * c) for c in rgb)
              for name, rgb in zip(CATEGORIES.values(), plt.cm.tab20.colors)}

    OUTPUT.parent.mkdir(exist_ok=True)
    OUTPUT.write_text(json.dumps({"categories": colors, "deltas": [2, MAX_DELTA], "nodes": nodes, "links": links,
                                  "modularity": modularity}, ensure_ascii=False))
    # the full network: every pair of edges.csv. Pairs with an ingredient that is not in "nodes" cannot be
    # placed, so they are left out (none at the moment: all ingredients are in the backbone at the loosest δ)
    index = {n: i for i, n in enumerate(names)}
    full = pd.read_csv(EDGES_FILE)
    full = full[full.src.isin(index) & full.trg.isin(index)]
    OUTPUT_FULL.write_text(json.dumps({"links": [[index[r.src], index[r.trg], int(r.weight)] for r in full.itertuples()]}))
    print(f"wrote {len(full)} pairs of the full network to {OUTPUT_FULL}")
    print(f"wrote {len(nodes)} nodes and {len(links)} links to {OUTPUT}")


if __name__ == "__main__":
    main()
