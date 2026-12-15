"""How much do the communities of the ingredient network change from run to run?

networkx's Leiden algorithm depends on Python's string hashing, so seed=42 alone does not give the same
communities every time. This script detects the communities of the backbone at δ = 72 100 times, with
PYTHONHASHSEED 0 to 99. The hash seed can only be set when Python starts, so every run is a new Python
process. The algorithm and its settings are the ones in export_network_json.py.

Steps:
    1. Per hash seed: detect the communities (resolution 2) and compute their modularity Q (resolution 1).
    2. Count how often each number of communities is found, with the mean and range of Q.
    3. Check that hash seed 16, the one used in the report, gives the communities in network.json.

Output:
    results/leiden_runs.txt    the table over the 100 runs, and the result of every run

@author: Rakul Tórgarð & Claude Code
@review: Rakul Tórgarð

Run from the terminal (in the root folder of the repository), takes a few minutes:
    uv run python src/menu_finder/analyse/analyse_leiden_runs.py
"""
import json
import os
import subprocess
import sys

import networkx as nx
import pandas as pd
from tqdm import tqdm

from menu_finder.analyse.analyse_network import DELTA, NETWORK_JSON, read_communities
from menu_finder.prepare.export_network_json import ALGORITHMS, EDGES_FILE, nc_pairs
from menu_finder.shared.results import write_results

HASH_SEEDS = range(100)
REPORT_HASH_SEED = 16


def detect():
    """One run, in its own process: prints the communities and their modularity as json."""
    pairs = nc_pairs()
    graph = nx.from_pandas_edgelist(pairs[pairs.z > DELTA], "src", "trg", edge_attr="score")
    found = ALGORITHMS["leiden"](graph)
    q = nx.community.modularity(graph, found, weight="score", resolution=1)
    print(json.dumps({"communities": [sorted(c) for c in found], "Q": q}))


def run_with_hash_seed(hash_seed):
    run = subprocess.run([sys.executable, __file__, "detect"], env={**os.environ, "PYTHONHASHSEED": str(hash_seed)},
                         stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if run.returncode != 0:
        sys.exit(f"the run with hash seed {hash_seed} failed:\n{run.stderr}")
    return json.loads(run.stdout)


def main():
    if not EDGES_FILE.exists():
        sys.exit(f"{EDGES_FILE} not found, run prepare_network.py first")
    if not NETWORK_JSON.exists():
        sys.exit(f"{NETWORK_JSON} not found, run export_network_json.py first")

    runs = {hash_seed: run_with_hash_seed(hash_seed) for hash_seed in tqdm(HASH_SEEDS, desc="leiden", unit="run")}
    table = pd.DataFrame([{"hash_seed": s, "communities": len(r["communities"]), "Q": r["Q"]} for s, r in runs.items()])

    in_report = read_communities()[0].reset_index().groupby("community").ingredient.apply(frozenset)
    same = {frozenset(c) for c in runs[REPORT_HASH_SEED]["communities"]} == set(in_report)

    with write_results("leiden_runs.txt"):
        print(f"{len(table)} runs of Leiden on the backbone at δ = {DELTA}, by the number of communities found:")
        print(table.groupby("communities").Q.agg(["size", "mean", "min", "max"]).rename(columns={"size": "runs"}).round(3).to_string())
        print(f"\nhash seed {REPORT_HASH_SEED} gives the communities in {NETWORK_JSON.name}, used in the report: {'yes' if same else 'NO'}")
        print("\nEvery run:")
        print(table.round(4).to_string(index=False))


if __name__ == "__main__":
    detect() if sys.argv[1:] == ["detect"] else main()
