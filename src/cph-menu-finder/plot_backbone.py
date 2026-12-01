"""Draw the Noise-Corrected backbone with its communities as a static figure for the report.

A force layout of the whole backbone pulls every community towards the large hubs (ris, sauce,
ost, tomat), so the communities overlap even though few edges run between them. This script lays
the network out in two levels instead, so every community gets its own area:

Steps:
    1. Build the backbone at δ and take its communities from d3_interactive_plots/network.json, so
       the figure shows the same communities as the interactive page. They are not detected again
       here, because networkx's Leiden gives a different partition in every Python process (it
       depends on string hashing, so seed=42 is not enough). Communities are ranked by size,
       1 = largest.
    2. Lay out each community on its own with Kamada-Kawai (shortest paths weighted by 1 - score,
       so strongly associated pairs end up close) and scale it to a disc whose area grows with
       the number of ingredients.
    3. Place the discs with a small force simulation on the community graph: communities that share
       many backbone edges attract, discs that overlap push apart, and a weak pull keeps the
       picture round. Discs never overlap in the result.
    4. Colour the communities by greedy colouring of the community graph, so two communities that
       sit next to each other or share an edge never get the same colour. 18 communities are more than any palette can
       tell apart, so a community is identified by its label, and colour only separates neighbours.
    5. Draw a smooth hull per community, the edges inside a community in its colour (width = number
       of shared items, sqrt-scaled), the nodes (area = number of items) and labels for the most
       common ingredients of each community. The edges between two communities are bundled: each
       one curves through the facing edges of the two discs, so the pairs between the same two
       communities merge into one grey band instead of a hairball.

Every community gets a numbered badge on its hull, and the key on the right lists its name (from
COMMUNITY_NAMES, else its three most common ingredients) and size. There is no title: the report's
figure caption says what the plot shows.

Options:
    --delta     the backbone threshold, a whole number (default 72, the backbone used in the report)
    --labels    how many ingredients to label per community at most (default 5)

Output:
    plots/backbone-communities-full.svg    for the report
    plots/backbone-communities-full.png    preview
    data/network/communities-<δ>.csv       ingredient, community, n, colour: to look up members

@author: Claude Code
@review: Rakul Tórgarð

Run from the terminal (inside src/cph-menu-finder):
    uv run python plot_backbone.py
    uv run python plot_backbone.py --delta 50 --labels 8
"""

import argparse
import json
import sys

import backboning
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
import networkx as nx
import numpy as np
import pandas as pd
from adjustText import adjust_text
from matplotlib.collections import LineCollection
from matplotlib.patches import PathPatch, Polygon
from matplotlib.path import Path as MplPath
from scipy.spatial import ConvexHull
from config import *
from export_network_json import EDGES_FILE, OUTPUT as NETWORK_JSON
from prepare_network import read_data

# Short names for the communities, shown on the hulls. The keys are the community ranks (1 = largest).
# They are interpretations: check the members in data/network/communities-<δ>.csv before using them.
# A community without a name is labelled with its three most common ingredients.
COMMUNITY_NAMES = {}

# eight hues that stay apart for colour-blind readers (validated default palette of the dataviz skill)
PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT = "#191919"
MUTED = "#666666"
FIGSIZE = (10, 8)           # inches, about the text width of the report, so font sizes are as printed
NODE_AREA = (5, 300)        # marker area (points²) of the rarest and the most common ingredient
EDGE_WIDTH = (0.2, 2.5)     # line width of the weakest and the strongest pair
GAP = 1.6                   # minimum space between two discs, room for a community label
SEED = 42


def read_backbone(delta):
    """The backbone at δ as a graph (with score and nij on the edges), and the community of every
    ingredient (1 = largest) as exported by export_network_json.py."""
    table, _, _ = backboning.read(EDGES_FILE, column_of_interest="weight",
                                  triangular_input=True, consider_self_loops=False, undirected=True, sep=",")
    nc_table = backboning.noise_corrected(table, undirected=True)
    pairs = nc_table[nc_table.src < nc_table.trg].copy()
    pairs["z"] = pairs.score / pairs.sdev_cij
    backbone = pairs[pairs.z > delta]          # same rule as backboning.thresholding
    graph = nx.from_pandas_edgelist(backbone, "src", "trg", edge_attr=["score", "nij"])

    # the page stores one community per whole-number δ, starting at deltas[0]
    export = json.loads(NETWORK_JSON.read_text())
    step = int(delta) - export["deltas"][0]
    community = {n["id"]: n["communities"]["leiden"][step] + 1 for n in export["nodes"]
                 if n["communities"]["leiden"][step] >= 0}
    if set(community) != set(graph):
        sys.exit(f"{NETWORK_JSON} does not match the backbone at δ = {delta:g}, run export_network_json.py first")
    return graph, community


def community_graph(graph, community):
    """One node per community (with its size), linked by the number of backbone edges between them."""
    meta = nx.Graph()
    for c, size in pd.Series(community).value_counts().sort_index().items():
        meta.add_node(c, size=size)
    for u, v in graph.edges:
        a, b = community[u], community[v]
        if a != b:
            w = meta.edges[a, b]["weight"] + 1 if meta.has_edge(a, b) else 1
            meta.add_edge(a, b, weight=w)
    return meta


def place_discs(meta, radius, iterations=1500):
    """Centres of the community discs: linked communities attract (by their number of shared edges),
    every disc is pulled to the middle so the picture stays compact, and overlapping discs are
    pushed apart until they only touch."""
    ids = list(meta.nodes)
    r = np.array([radius[c] for c in ids])
    index = {c: i for i, c in enumerate(ids)}
    links = [(index[a], index[b], d["weight"]) for a, b, d in meta.edges(data=True)]
    max_w = max((w for _, _, w in links), default=1)
    # start from a spring layout of the community graph, at roughly the final size
    start = nx.spring_layout(meta, weight="weight", seed=SEED)
    pos = np.array([start[c] for c in ids]) * np.sqrt((r ** 2).sum())
    # the community with the most bridges starts in the middle, so its many bridges stay short
    hub = index[max(meta.nodes, key=lambda c: meta.degree(c, weight="weight"))]
    pos -= pos[hub]

    for step in range(iterations):
        cool = 1 - step / iterations
        move = -0.03 * pos                       # gravity
        for i, j, w in links:                    # attraction, towards touching distance
            d = pos[j] - pos[i]
            dist = np.linalg.norm(d) + 1e-9
            pull = 0.15 * (w / max_w) ** 0.5 * max(dist - r[i] - r[j] - GAP, 0)
            move[i] += pull * d / dist
            move[j] -= pull * d / dist
        pos += move * cool
        for _ in range(3):                       # hard overlap removal
            for i in range(len(ids)):
                d = pos - pos[i]
                dist = np.linalg.norm(d, axis=1) + 1e-9
                overlap = r + r[i] + GAP - dist
                overlap[i] = 0
                for j in np.where(overlap > 0)[0]:
                    shift = d[j] / dist[j] * overlap[j] / 2
                    pos[j] += shift
                    pos[i] -= shift
    return {c: pos[index[c]] for c in ids}


def layout(graph, community):
    """Position of every ingredient: each community laid out on its own, inside its disc."""
    meta = community_graph(graph, community)
    radius = {c: np.sqrt(meta.nodes[c]["size"]) for c in meta.nodes}   # disc area ∝ number of ingredients
    centres = place_discs(meta, radius)

    pos = {}
    for c in meta.nodes:
        members = [n for n in graph if community[n] == c]
        # graph.subgraph() orders its nodes by string hash, which changes with every Python process;
        # a new graph with the nodes in a fixed order gives the same layout on every run
        sub = nx.Graph()
        sub.add_nodes_from(sorted(members))
        sub.add_edges_from(sorted((min(u, v), max(u, v), d) for u, v, d in graph.subgraph(members).edges(data=True)))
        # a spring layout spreads the leaves around their hub; Kamada-Kawai packs them into a knot
        inner = nx.spring_layout(sub, weight="score", k=1.5 / np.sqrt(len(sub)), iterations=300, seed=SEED)
        xy = np.array([inner[n] for n in members])
        xy -= xy.mean(axis=0)
        # the farthest member sits on 85% of the radius, which leaves room for the hull
        xy *= 0.85 * radius[c] / max(np.linalg.norm(xy, axis=1).max(), 1e-9)
        for n, p in zip(members, xy):
            pos[n] = centres[c] + p
    return pos, meta, centres, radius


def colours(meta, centres, radius):
    """A palette colour per community; communities that share an edge or sit next to each other
    get different colours. The largest communities are coloured first, so they get the first hues."""
    neighbours = nx.Graph(meta)
    for a in meta.nodes:
        for b in meta.nodes:
            if a < b and np.linalg.norm(centres[a] - centres[b]) < radius[a] + radius[b] + 3 * GAP:
                neighbours.add_edge(a, b)
    order = sorted(meta.nodes, key=lambda c: -meta.nodes[c]["size"])
    slot = nx.greedy_color(neighbours, strategy=lambda g, _: order)
    return {c: PALETTE[slot[c] % len(PALETTE)] for c in meta.nodes}


def smooth_hull(points, pad, rounds=4):
    """A rounded outline around the points: the convex hull of a ring of radius `pad` around every
    point (`pad` is one number or one per point), smoothed with Chaikin's corner cutting."""
    angles = np.linspace(0, 2 * np.pi, 16, endpoint=False)
    ring = np.column_stack([np.cos(angles), np.sin(angles)])
    cloud = (points[:, None, :] + np.reshape(pad, (-1, 1, 1)) * ring[None, :, :]).reshape(-1, 2)
    hull = cloud[ConvexHull(cloud).vertices]
    for _ in range(rounds):
        nxt = np.roll(hull, -1, axis=0)
        hull = np.stack([0.75 * hull + 0.25 * nxt, 0.25 * hull + 0.75 * nxt], axis=1).reshape(-1, 2)
    return hull


def bundled(p, q, centre_p, centre_q, radius_p, radius_q):
    """A cubic Bézier from p to q whose control points sit where the line between the two community
    centres leaves the first disc and enters the second, so the edges between two communities bundle."""
    d = (centre_q - centre_p) / np.linalg.norm(centre_q - centre_p)
    return MplPath([p, centre_p + d * radius_p, centre_q - d * radius_q, q],
                   [MplPath.MOVETO, MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4])


def draw(graph, community, pos, meta, centres, radius, n_items, colour, n_labels):
    fig, (ax, key) = plt.subplots(1, 2, figsize=FIGSIZE, width_ratios=[4, 1.1])
    key.axis("off")
    ax.set_aspect("equal")
    ax.axis("off")
    members = {c: n_items[[n for n in graph if community[n] == c]] for c in meta.nodes}
    names = {c: COMMUNITY_NAMES.get(c) or ", ".join(members[c].nlargest(3).index) for c in meta.nodes}

    # fix the axes limits first, so a marker's size in points can be turned into data units
    area = lambda n: NODE_AREA[0] + (NODE_AREA[1] - NODE_AREA[0]) * n / n_items.max()
    xy = np.array(list(pos.values()))
    ax.set_xlim(xy[:, 0].min() - 2, xy[:, 0].max() + 2)
    ax.set_ylim(xy[:, 1].min() - 2, xy[:, 1].max() + 2)
    ax.apply_aspect()
    per_unit = (ax.transData.transform((1, 0)) - ax.transData.transform((0, 0)))[0] * 72 / fig.dpi   # points per data unit
    node_radius = lambda n: np.sqrt(area(n_items[n]) / np.pi) / per_unit

    # hulls behind everything; the padding grows with the node, so large nodes stay inside
    tops = {}
    for c in meta.nodes:
        pts = np.array([pos[n] for n in members[c].index])
        hull = smooth_hull(pts, pad=[0.45 + node_radius(n) for n in members[c].index])
        tops[c] = hull[hull[:, 1].argmax()]
        ax.add_patch(Polygon(hull, closed=True, facecolor=colour[c], alpha=0.09, edgecolor="none", zorder=0))
        ax.add_patch(Polygon(hull, closed=True, facecolor="none", edgecolor=colour[c], alpha=0.6,
                             linewidth=0.7, zorder=0))

    max_nij = max(d["nij"] for _, _, d in graph.edges(data=True))
    width = lambda nij: EDGE_WIDTH[0] + (EDGE_WIDTH[1] - EDGE_WIDTH[0]) * np.sqrt(nij / max_nij)

    # edges between communities: bundled grey curves
    for u, v, d in graph.edges(data=True):
        a, b = community[u], community[v]
        if a != b:
            path = bundled(pos[u], pos[v], centres[a], centres[b], radius[a], radius[b])
            ax.add_patch(PathPatch(path, facecolor="none", edgecolor="#8c8c8c", alpha=0.25,
                                   linewidth=width(d["nij"]), zorder=1))
    # edges inside a community, in its colour
    inside = [(u, v, d) for u, v, d in graph.edges(data=True) if community[u] == community[v]]
    ax.add_collection(LineCollection([(pos[u], pos[v]) for u, v, _ in inside],
                                     colors=[colour[community[u]] for u, _, _ in inside],
                                     linewidths=[width(d["nij"]) for _, _, d in inside], alpha=0.55, zorder=2))

    # nodes, largest first so the small ones stay visible on top; a white ring separates touching nodes
    nodes = sorted(graph, key=lambda n: -n_items[n])
    ax.scatter([pos[n][0] for n in nodes], [pos[n][1] for n in nodes], s=[area(n_items[n]) for n in nodes],
               c=[colour[community[n]] for n in nodes], edgecolors="white", linewidths=0.5, zorder=3)

    # labels: the most common ingredients of each community; a larger community gets more labels
    texts = []
    for c in meta.nodes:
        k = min(n_labels, max(2, int(np.ceil(len(members[c]) / 6))))
        for n in members[c].nlargest(k).index:
            size = 5.5 + 2.5 * np.sqrt(n_items[n] / n_items.max())
            t = ax.text(pos[n][0], pos[n][1], n, fontsize=size, color=TEXT, ha="center", va="center", zorder=5)
            t.set_path_effects([pe.withStroke(linewidth=1.8, foreground="white")])
            texts.append(t)

    # a numbered badge on the top of every hull; the key on the right names the communities
    badges, badge_xy = [], {}
    for c in meta.nodes:
        x, y = badge_xy[c] = tops[c] + [0, 0.55]   # just above the hull
        t = ax.text(x, y, str(c), fontsize=6.5, fontweight="bold", color="white", ha="center", va="center",
                    zorder=6, bbox=dict(boxstyle="circle,pad=0.25", facecolor=colour[c], edgecolor="white", linewidth=0.8))
        badges.append(t)
    for i, c in enumerate(meta.nodes):
        y = 1 - i / len(meta.nodes) * 0.86     # leaves room for the size key below
        key.text(0, y, str(c), fontsize=6.5, fontweight="bold", color="white", ha="center", va="center",
                 transform=key.transAxes,
                 bbox=dict(boxstyle="circle,pad=0.25", facecolor=colour[c], edgecolor="white", linewidth=0.8))
        key.text(0.1, y, names[c], fontsize=7, color=TEXT, va="center", transform=key.transAxes)
        key.text(0.1, y - 0.022, f"{len(members[c])} ingredients", fontsize=6, color=MUTED, va="center",
                 transform=key.transAxes)

    ax.autoscale_view()
    ax.set_xlim(xy[:, 0].min() - 2, xy[:, 0].max() + 2)   # keep the limits used for the hull padding
    ax.set_ylim(xy[:, 1].min() - 2, xy[:, 1].max() + 2)
    # labels keep clear of the nodes and of a ring of points around every badge
    ring = np.array([[np.cos(a), np.sin(a)] for a in np.linspace(0, 2 * np.pi, 8, endpoint=False)]) * 0.45
    avoid = np.vstack([np.array(list(pos.values()))] + [badge_xy[c] + ring for c in meta.nodes] + [np.array(list(badge_xy.values()))])
    adjust_text(texts, x=avoid[:, 0], y=avoid[:, 1], objects=badges, ax=ax, expand=(1.15, 1.35),
                arrowprops=dict(arrowstyle="-", color="#999999", lw=0.35))

    # key for node size; line width is explained in the caption
    keys = [100, 1000, 10000]
    handles = [plt.scatter([], [], s=area(k), color="#bbbbbb", edgecolors="white") for k in keys]
    key.legend(handles, [f"{k:,} items".replace(",", " ") for k in keys], title="Ingredient in",
              loc="lower left", bbox_to_anchor=(-0.06, -0.02), frameon=False, fontsize=6.5, title_fontsize=6.5, labelspacing=1.2,
              borderpad=0.2, handletextpad=0.8)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--delta", type=int, default=72)
    parser.add_argument("--labels", type=int, default=5)
    args = parser.parse_args()

    if not EDGES_FILE.exists():
        sys.exit(f"{EDGES_FILE} not found, run prepare_network.py first")
    if not NETWORK_JSON.exists():
        sys.exit(f"{NETWORK_JSON} not found, run export_network_json.py first")

    n_items = read_data().ingredient.value_counts()
    graph, community = read_backbone(args.delta)
    pos, meta, centres, radius = layout(graph, community)
    colour = colours(meta, centres, radius)

    fig = draw(graph, community, pos, meta, centres, radius, n_items, colour, args.labels)
    fig.savefig(PLOTS_DIR / "backbone-communities-full.svg", bbox_inches="tight")
    fig.savefig(PLOTS_DIR / "backbone-communities-full.png", bbox_inches="tight", dpi=250)

    members = pd.DataFrame({"ingredient": list(community), "community": list(community.values())})
    members["n"] = members.ingredient.map(n_items)
    members["colour"] = members.community.map(colour)
    out = NETWORK_DATA_DIR / f"communities-{args.delta:g}.csv"
    members.sort_values(["community", "n"], ascending=[True, False]).to_csv(out, index=False)
    print(f"{meta.number_of_nodes()} communities; wrote the figure to {PLOTS_DIR} and the members to {out}")


if __name__ == "__main__":
    main()
