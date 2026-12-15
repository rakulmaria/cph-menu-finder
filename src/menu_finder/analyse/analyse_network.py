"""The ingredient network: choosing the backbone, its communities and the most central ingredients.

Uses the edge list from prepare_network.py (two ingredients are linked when they are in the same menu item,
weight = the number of items they share) and the communities in plots/d3_interactive_plots/network.json.

Steps, each writing its numbers to the results file:
    1. Backbone. The Noise-Corrected backbone keeps a pair when it is more than δ standard deviations above
       what is expected by chance. Coverage is the share of the ingredients that still have at least one
       pair, as in Coscia & Neffke (2017). The report uses the largest whole δ with a coverage of at
       least 95%, which is DELTA = 72.
    2. Communities of that backbone: their size, most common ingredients and modularity. They are read from
       network.json and not detected again, so they are the ones in the report (see export_network_json.py).
       How much they vary from run to run is in analyse_leiden_runs.py.
    3. Centrality: closeness, betweenness and degree of every ingredient, with every pair in the backbone
       counted as one step (no weights), and how many other communities the ingredients with the highest
       betweenness are linked to.

Options:
    --save    write the figures to plots/ (overwrites the ones used in the report)
    --show    open the figures in the browser

Output:
    results/network.txt    all the numbers and tables
With --save also the figures:
    plots/backbone-coverage-full.svg
    plots/betweenness-degree-full.svg

@author: Rakul Tórgarð & Claude Code
@review: Rakul Tórgarð

Run from the terminal (in the root folder of the repository):
    uv run python src/menu_finder/analyse/analyse_network.py
    uv run python src/menu_finder/analyse/analyse_network.py --save
"""
import argparse
import json
import sys

from menu_finder.shared import backboning
import networkx as nx
import numpy as np
import pandas as pd
import plotly.express as px
from scipy.stats import norm

from menu_finder.prepare.export_network_json import EDGES_FILE, OUTPUT as NETWORK_JSON
from menu_finder.shared.plot_style import MARGIN, plot_title, save_plot
from menu_finder.shared.results import write_results

DELTA = 72             # the backbone used in the report
MIN_COVERAGE = 0.95
P_VALUES = [0.1, 0.05, 0.01, 0.001, 0.0001, 0.00001]   # as δ: 1.28, 1.64, 2.33, 3.09, 3.72, 4.26
DELTAS = [norm.ppf(1 - p) for p in P_VALUES] + [5, 6, 7, 8, 9, 10, 12, 15, 20, 25, 30, 40, 50, 72, 75, 90, 100, 150, 200, 300, 500]

TOP_INGREDIENTS = 10   # ingredients listed per community
TOP_BETWEENNESS = 9    # ingredients listed and labelled in the figure

# where the label of an ingredient goes in the betweenness figure, in px from its dot (< 0 = above)
LABEL_OFFSET = {"æble": -24, "avocado": 24, "eddike": -24, "crouton": 24, "mozzarella": 24, "ris": 24}
# these three sit close together, so their labels go up in steps, each ending at its own vertical line
LABEL_STEPS = {"remoulade": -68, "bolle": -46, "romaine": -24}


def score_pairs():
    """Every pair of the network with max_delta, the largest δ at which it is still in the backbone,
    strongest pair first. Also returns the number of ingredients and pairs in the network."""
    table, n_ingredients, n_pairs = backboning.read(EDGES_FILE, column_of_interest="weight", triangular_input=True,
                                                    consider_self_loops=False, undirected=True)
    pairs = backboning.noise_corrected(table, undirected=True)
    pairs["max_delta"] = pairs.score / pairs.sdev_cij
    pairs = pairs.sort_values("max_delta", ascending=False).reset_index(drop=True)
    return pairs, n_ingredients, int(n_pairs)


def analyse_backbone(pairs, n_ingredients, n_pairs):
    print("--- 1. backbone")
    print(f"{n_ingredients} ingredients and {n_pairs:,} pairs in the full network\n")

    def backbone_size(delta):
        backbone = pairs[pairs.max_delta > delta]
        n = len(set(backbone.src) | set(backbone.trg))
        return {"δ": round(delta, 2), "pairs": len(backbone), "ingredients": n, "coverage": n / n_ingredients}

    print(pd.DataFrame([backbone_size(d) for d in DELTAS]).to_string(index=False, formatters={"δ": "{:g}".format, "coverage": "{:.3f}".format}))

    coverage = {d: backbone_size(d)["coverage"] for d in range(1, 501)}
    print(f"\nsmallest whole δ with a coverage below 100%: {min(d for d in coverage if coverage[d] < 1)}")
    print(f"largest whole δ with a coverage of at least {MIN_COVERAGE:.0%}: {max(d for d in coverage if coverage[d] >= MIN_COVERAGE)}")

    # keep the k strongest pairs, for every k: an ingredient is covered from the first pair it is in
    first = pd.concat([pairs.src, pairs.trg]).rename("ingredient").reset_index().groupby("ingredient")["index"].min()
    k = np.arange(1, len(pairs) + 1)
    plot_df = pd.DataFrame({
        "share": k / n_pairs,
        "coverage": np.searchsorted(np.sort(first.values), k - 1, side="right") / n_ingredients,
    })
    fig = px.line(
        plot_df,
        x="share",
        y="coverage",
        log_x=True,
        title=plot_title("Coverage of the Noise-Corrected backbone",
                         f"100% = {n_ingredients:,} ingredients and {n_pairs:,} pairs"),
        labels={"share": "Share of edges in backbone", "coverage": "Coverage"},
    )
    fig.update_traces(line=dict(width=3), hovertemplate="Share of edges: %{x:.3f}<br>Coverage: %{y:.3f}<extra></extra>")
    fig.update_layout(
        # log axis ranges are in powers of ten: all pairs (10^0) on the left, stricter thresholds to the right
        xaxis=dict(range=[0, -3], tickvals=[1, 0.1, 0.01, 0.001], ticktext=["1", "0.1", "0.01", "0.001"]),
        yaxis=dict(range=[0, 1.05]),
        width=700,
        height=500,
        margin=MARGIN,
    )
    # minor ticks at 2, 3, ..., 9 times each power of ten
    fig.update_xaxes(minor=dict(ticks="outside", ticklen=3, tickcolor="black", dtick="D1", showgrid=False))
    fig.update_yaxes(showgrid=True, gridcolor="#e5e5e5", gridwidth=0.5,
                     minor=dict(ticks="outside", ticklen=3, tickcolor="black", dtick=0.1, showgrid=False))
    return fig


def read_communities():
    """The communities at DELTA from network.json: one row per ingredient with its community
    (1 = largest) and n, the number of menu items it is in. Also returns their modularity."""
    data = json.loads(NETWORK_JSON.read_text())
    i = DELTA - data["deltas"][0]   # the file has one community per whole δ, starting at deltas[0]
    table = pd.DataFrame([{"ingredient": node["id"], "n": node["n"], "community": node["communities"]["leiden"][i] + 1}
                          for node in data["nodes"]])
    return table[table.community > 0].set_index("ingredient"), data["modularity"]["leiden"][i]   # 0 = not in the backbone


def analyse_communities(communities, modularity):
    print(f"\n--- 2. communities of the backbone at δ = {DELTA}")
    sizes = communities.community.value_counts()
    print(f"{len(sizes)} communities of {sizes.min()} to {sizes.max()} ingredients, modularity {modularity:.3f}")
    print(f"Number of ingredients, and the {TOP_INGREDIENTS} that are in most menu items:")
    for community, members in communities.sort_values("n", ascending=False).groupby("community"):
        print(f"{community:>3}  {len(members):>2}  {', '.join(members.index[:TOP_INGREDIENTS])}")


def analyse_centrality(graph, communities):
    print(f"\n--- 3. centrality in the backbone at δ = {DELTA}")
    centrality = pd.DataFrame({
        "closeness": nx.closeness_centrality(graph),
        "betweenness": nx.betweenness_centrality(graph),
        "degree": dict(graph.degree()),
    })
    print(centrality.describe().round(4).to_string())
    print(f"\naverage shortest path: {nx.average_shortest_path_length(graph):.2f} steps")
    zero = centrality[centrality.betweenness == 0]
    print(f"betweenness of 0: {len(zero)} ingredients ({len(zero) / len(centrality):.0%}), {(zero.degree == 1).sum()} of them with degree 1")

    community = communities.community
    top = centrality.nlargest(TOP_BETWEENNESS, "betweenness")
    top["community"] = community[top.index]
    top["other_communities"] = [len({community[n] for n in graph[i]} - {community[i]}) for i in top.index]
    print(f"\nThe {TOP_BETWEENNESS} ingredients with the highest betweenness, their own community and how many others they are linked to:")
    print(top.round(4).to_string())

    fig = px.scatter(
        centrality.rename_axis("ingredient").reset_index(),
        x="betweenness",
        y="degree",
        hover_name="ingredient",
        title=plot_title("Betweenness centrality against degree", f"NC backbone, δ = {DELTA}"),
        labels={"degree": "Degree in backbone", "betweenness": "Betweenness centrality"},
    )
    fig.update_traces(marker=dict(size=10, opacity=0.5, line=dict(width=0.5, color="white")),
                      hovertemplate="<b>%{hovertext}</b><br>betweenness: %{x:.4f}<br>degree: %{y}<extra></extra>")
    line = dict(showarrow=True, arrowhead=0, arrowwidth=0.8, arrowcolor="#888", standoff=5, ax=0)
    for ingredient, row in top.iterrows():
        dot = dict(x=row.betweenness, y=row.degree)
        if ingredient in LABEL_STEPS:   # the line and the text separately, so the text can end at the line
            offset = LABEL_STEPS[ingredient]
            fig.add_annotation(**dot, **line, text="", ay=offset)
            fig.add_annotation(**dot, text=ingredient, showarrow=False, xanchor="right", yanchor="bottom", xshift=12, yshift=-offset)
        else:
            fig.add_annotation(**dot, **line, text=ingredient, ay=LABEL_OFFSET.get(ingredient, -24))
    fig.update_layout(width=800, height=600, margin=MARGIN)
    fig.update_xaxes(range=[-0.003, 0.1], showgrid=True, gridcolor="#e5e5e5", gridwidth=0.5,
                     minor=dict(ticks="outside", ticklen=3, tickcolor="black", dtick=0.01, showgrid=False))
    fig.update_yaxes(range=[0, centrality.degree.max() + 2], showgrid=True, gridcolor="#e5e5e5", gridwidth=0.5,
                     minor=dict(ticks="outside", ticklen=3, tickcolor="black", dtick=1, showgrid=False))
    return fig


def main():
    parser = argparse.ArgumentParser(description="Backbone, communities and centrality of the ingredient network")
    parser.add_argument("--save", action="store_true", help="write the figures to plots/")
    parser.add_argument("--show", action="store_true", help="open the figures in the browser")
    args = parser.parse_args()

    if not EDGES_FILE.exists():
        sys.exit(f"{EDGES_FILE} not found, run prepare_network.py first")
    if not NETWORK_JSON.exists():
        sys.exit(f"{NETWORK_JSON} not found, run export_network_json.py first")

    pairs, n_ingredients, n_pairs = score_pairs()
    graph = nx.from_pandas_edgelist(pairs[pairs.max_delta > DELTA], "src", "trg")
    communities, modularity = read_communities()
    if set(communities.index) != set(graph):
        sys.exit(f"{NETWORK_JSON} does not match the backbone, run export_network_json.py again")

    with write_results("network.txt"):
        coverage_fig = analyse_backbone(pairs, n_ingredients, n_pairs)
        analyse_communities(communities, modularity)
        betweenness_fig = analyse_centrality(graph, communities)
    figures = {"backbone-coverage-full.svg": coverage_fig, "betweenness-degree-full.svg": betweenness_fig}
    for filename, fig in figures.items():
        if args.save:
            save_plot(fig, filename)
        if args.show:
            fig.show()


if __name__ == "__main__":
    main()
