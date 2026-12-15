"""Pilot run of Track A: which LLMs find restaurant menus best, and at what cost? (model selection)

Four models (sonnet, gemini, luna and terra) were sent the same random 10% sample of the raw Google data,
439 places, on 2026-09-17. The two best were then used for the full run.

Steps, each writing its numbers to the results file:
    0. Sample. The sample was by mistake drawn before the raw data was filtered, so some of its places are
       not operational or not restaurants. Counts how many.
    1. Cost per model, summed over all batches, and the caching test: sonnet's requests were not cached, so
       its first batch (20 restaurants) was sent again with caching on 2026-09-19. The saving on that batch
       gives an estimate of what sonnet would have cost with caching.
    2. Agreement on hasFoundMenu, whether a model found a menu at all. The number of models that found one
       per restaurant (0 and 4 = all agree), Cohen's kappa for each pair of models and Fleiss' kappa for all
       four at once. Kappa is agreement corrected for what is expected by chance: 1 is perfect, 0 is chance.
    3. Manual verification of the links the models returned for the first 100 restaurants of the sample,
       labelled with annotate_menulinks.py. Only returned links were checked, so n differs per model.

Options:
    --save    write the figures to plots/ (overwrites the ones used in the report)
    --show    open the figures in the browser

Output:
    results/pilot_run.txt    all the numbers and tables
With --save also the figures:
    plots/total-cost-per-model-10%.svg
    plots/hasfoundmenu-votes-per-restaurant-10%.svg
    plots/correctes-validated-menu-links-pr-model-10%.svg

@author: Rakul Tórgarð & Claude Code
@review: Rakul Tórgarð

Run from the terminal (inside src/cph-menu-finder):
    uv run python analyse_pilot_run.py
    uv run python analyse_pilot_run.py --save
"""
import argparse
import sys
from itertools import combinations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from sklearn.metrics import cohen_kappa_score
from statsmodels.stats.inter_rater import aggregate_raters, fleiss_kappa

from config import *
from data_cleaner import get_df
from plot_style import MARGIN, plot_title, save_plot
from prepare_data import filter_dataframe
from results import write_results

PILOT_RUN = "20260917-*"   # the date in the file names of the four pilot runs
CACHED_RUN = "20260919-124908-claude-sonnet-5.jsonl"   # sonnet's first batch again, with caching
SAMPLE_FILE = RAW_DATA_DIR / "copenhagen-10pct-sample-input-2026-09-17.json"
ANNOTATIONS_FILE = API_DATA_DIR / "10%_menulink_annotations.csv"

MODEL_PATTERN = r"(sonnet|gemini|luna|terra)"   # the short model names used in the report

# plotly's default blue + red with lighter tints (same as the votes plot) -> blue = correct, red = incorrect, grey = other
CATEGORY_COLORS = {
    'correct_website': '#636EFA',
    'correct_thirdparty': '#B1B7FD',
    'broken_link': '#EF553B',
    'website_not_menu': '#F59989',
    'incorrect': '#FBD4CE',
    'other': '#D3D3D3',
}
CORRECT = ['correct_website', 'correct_thirdparty']
INCORRECT = ['broken_link', 'website_not_menu', 'incorrect', 'other']
TEXT_SIZE = 12  # font size of the percentages inside the bars

# a horizontal plotly legend can't be wider than the plot area, so the legend is split into three
# small legends, placed side by side across the full figure width (also above the y-axis labels).
# x is in plot-area units (0 = left end of the bars), so the first one is negative.
# if the y-axis labels get longer or shorter, these need a small adjustment
LEGEND_COLUMNS = [
    (-0.31, ["correct_website", "correct_thirdparty"]),
    (0.13, ["broken_link", "website_not_menu"]),
    (0.60, ["incorrect", "other"]),
]


def analyse_sample():
    """How many of the sampled places are among the restaurants the full run uses."""
    print("--- 0. the sample")
    raw = pd.read_json(RAW_DATA_DIR / "copenhagen-bounds-full-raw.json").drop_duplicates("id")
    sample = raw[raw.id.isin(pd.read_json(SAMPLE_FILE).id)]
    operational = sample[sample.businessStatus == "OPERATIONAL"]
    kept = filter_dataframe(sample)
    print(f"{len(sample)} places sampled, {len(kept)} ({len(kept) / len(sample):.1%}) of them are operational restaurants")
    print(f"{len(sample) - len(operational)} not operational, {len(operational) - len(kept)} operational but no restaurant type as primary type")


def read_usage(path):
    """The token usage and cost of every batch in a raw response file, one row per batch."""
    raw = pd.read_json(path, lines=True)
    usage = pd.json_normalize(raw.usage.tolist())
    return usage.assign(batch_index=raw.batch_index, model=raw.model.str.extract(MODEL_PATTERN, expand=False))


def analyse_cost():
    print("\n--- 1. cost")
    files = sorted((API_DATA_DIR / "raw_responses").glob(PILOT_RUN))
    usage = pd.concat([read_usage(f) for f in files], ignore_index=True)
    cost = usage.groupby("model").agg(batches=("batch_index", "nunique"), total_cost=("cost", "sum"))
    print(cost.round(2).to_string())

    uncached = usage[(usage.model == "sonnet") & (usage.batch_index == 0)].cost.sum()
    cached = read_usage(API_DATA_DIR / "raw_responses" / CACHED_RUN).cost.sum()
    saving = 1 - cached / uncached
    print(f"\nsonnet, the same 20 restaurants: ${uncached:.2f} without caching, ${cached:.2f} with (-{saving:.1%})")
    print(f"estimated cost of sonnet on the whole sample with caching: ${cost.total_cost['sonnet'] * (1 - saving):.2f}")

    plot_df = cost.reset_index()
    fig = px.bar(
        plot_df,
        x="total_cost",
        y="model",
        color="model",
        orientation="h",
        title=plot_title("Cost per model", "10% sample · n = 439"),
        labels={
            "total_cost": "Cost (USD)",
            "model": "Model",
        },
    )

    fig.update_traces(
        width=0.6,
        texttemplate="$%{x:.2f}",
        textposition="outside",
        hovertemplate=None,
        hoverinfo="skip"
    )

    fig.update_layout(
        xaxis=dict(range=[0, plot_df["total_cost"].max() * 1.15]),
        yaxis=dict(categoryorder="total descending"),
        height=350,
        showlegend=False,
        margin=MARGIN,
    )

    fig.update_xaxes(
        showgrid=True,
        gridcolor="#e5e5e5",
        gridwidth=0.5
    )
    return fig


def analyse_agreement():
    print("\n--- 2. agreement on hasFoundMenu")
    answers = get_df(API_DATA_DIR / "responses", PILOT_RUN)
    answers["model"] = answers.model.str.extract(MODEL_PATTERN, expand=False)
    # one row per restaurant, one column per model, True when the model found a menu
    found = answers.pivot(index="id", columns="model", values="hasFoundMenu").astype(bool)
    models = list(found.columns)

    vote_counts = found.sum(axis=1).value_counts().sort_index()
    full_agreement = vote_counts.get(0, 0) + vote_counts.get(len(models), 0)
    print("restaurants by the number of models that found a menu:")
    print(vote_counts.to_string(header=False))
    print(f"all four agree: {full_agreement} of {len(found)} ({full_agreement / len(found):.1%}), "
          f"split votes: {len(found) - full_agreement} ({1 - full_agreement / len(found):.1%})")

    kappa = pd.DataFrame(1.0, index=models, columns=models)
    for a, b in combinations(models, 2):
        kappa.loc[a, b] = kappa.loc[b, a] = cohen_kappa_score(found[a], found[b])
    print("\nCohen's kappa per pair:")
    print(kappa.round(2).to_string())
    table, _ = aggregate_raters(found.to_numpy().astype(int))
    print(f"\nFleiss' kappa, all four models: {fleiss_kappa(table):.2f}")

    plot_df = vote_counts.rename_axis('n_found').reset_index(name='restaurants')
    plot_df['agreement'] = np.where(plot_df['n_found'].isin([0, len(models)]), 'Full agreement', 'Disagreement')

    fig = px.bar(
        plot_df,
        x="n_found",
        y="restaurants",
        color="agreement",
        # unanimous (0 or 4) in a lighter blue, Disagreement in the darker one
        color_discrete_map={"Full agreement": "#B1B7FD", "Disagreement": "#636EFA"},
        title=plot_title(
            "Model votes per restaurant on hasFoundMenu",
            f"n = {len(found):,} restaurants · {full_agreement} full agreement ({full_agreement / len(found):.1%})",
        ),
        labels={
            "n_found": "Number of models that found a menu link",
            "restaurants": "Restaurants",
            "agreement": "",
        },
    )

    fig.update_traces(
        width=0.4,
        texttemplate="%{y}",
        textposition="outside",
        hovertemplate="<b>%{x} of 4 models</b> found a menu<br>Restaurants: %{y}<extra></extra>",
    )

    fig.update_layout(
        xaxis=dict(type="category", categoryorder="array", categoryarray=list(range(len(models) + 1))),
        yaxis=dict(range=[0, plot_df["restaurants"].max() * 1.15]),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
        ),
        margin=MARGIN,
    )

    fig.update_yaxes(
        showgrid=True,
        gridcolor="#e5e5e5",
        gridwidth=0.5
    )
    return fig


def analyse_annotations():
    print("\n--- 3. manual verification")
    annotations = pd.read_csv(ANNOTATIONS_FILE)
    annotations["model"] = annotations.model.str.extract(MODEL_PATTERN, expand=False)
    counts = pd.crosstab(annotations.model, annotations.category).reindex(columns=CORRECT + INCORRECT, fill_value=0)
    n_per_model = counts.sum(axis=1)
    # percentage of each model's own n, since the models don't have the same number of annotated links
    shares = counts.div(n_per_model, axis=0) * 100
    pct_correct = shares[CORRECT].sum(axis=1)
    print(counts.assign(n=n_per_model).to_string())
    print("\nshare of each model's n (%):")
    print(shares.assign(correct=pct_correct).round(1).to_string())

    model_labels = [f"{m} (n = {n_per_model[m]})" for m in counts.index]
    # ascending, since the first category is drawn at the bottom -> highest share of correct responses on top
    model_order = [f"{m} (n = {n_per_model[m]})" for m in pct_correct.sort_values().index]

    fig = go.Figure()

    for category in CORRECT + INCORRECT:
        pct = shares[category].values
        fig.add_trace(go.Bar(
            x=pct,
            y=model_labels,
            orientation="h",
            name=category,
            marker_color=CATEGORY_COLORS[category],
            customdata=np.stack([pct, counts[category].values], axis=-1),
            text=[f"{v:.0f}%" if v > 0 else "" for v in pct],
            textposition="inside",
            insidetextanchor="middle",
            textangle=0,
            textfont=dict(size=TEXT_SIZE),
            hovertemplate=f"<b>%{{y}}</b><br>{category}: %{{customdata[0]:.1f}}% (%{{customdata[1]}})<extra></extra>",
        ))

    fig.update_traces(width=0.6, marker_line_color="white", marker_line_width=1)

    fig.update_layout(
        # title pinned to the top of the figure, so it stays clear of the legend below it
        title=dict(
            text=plot_title("Correctness of validated menu links by model", "10% sample · manually validated · share of each model's n"),
            y=0.94,
            yref="container",
            yanchor="top",
        ),
        barmode="stack",
        xaxis=dict(title="Percentage (%)", range=[0, 100], dtick=25),
        yaxis=dict(title="Model", categoryorder="array", categoryarray=model_order),
        # same size as the bar text, so labels that don't fit are hidden instead of shrunk
        uniformtext=dict(minsize=TEXT_SIZE, mode="hide"),
        # small figure, so the text stays readable when it is scaled down to one column of the report
        height=480,
        width=700,
        margin={**MARGIN, "t": 130},  # room for the title and the legend above the plot
    )

    for i, (x, column) in enumerate(LEGEND_COLUMNS):
        legend_name = "legend" if i == 0 else f"legend{i + 1}"
        fig.update_traces(legend=legend_name, selector=lambda trace, column=column: trace.name in column)
        fig.update_layout({legend_name: dict(
            orientation="v",
            x=x,
            xanchor="left",
            y=1,
            yanchor="bottom",
            traceorder="normal",  # plotly reverses the legend for stacked bars by default
        )})

    fig.update_xaxes(
        showgrid=True,
        gridcolor="#e5e5e5",
        gridwidth=0.5
    )
    return fig


def main():
    parser = argparse.ArgumentParser(description="Cost, agreement and correctness of the four models in the pilot run")
    parser.add_argument("--save", action="store_true", help="write the figures to plots/")
    parser.add_argument("--show", action="store_true", help="open the figures in the browser")
    args = parser.parse_args()

    if not list((API_DATA_DIR / "responses").glob(PILOT_RUN)):
        sys.exit(f"no {PILOT_RUN} files in {API_DATA_DIR / 'responses'}, run llm_gateway_client.py first")

    with write_results("pilot_run.txt"):
        analyse_sample()
        figures = {
            "total-cost-per-model-10%.svg": analyse_cost(),
            "hasfoundmenu-votes-per-restaurant-10%.svg": analyse_agreement(),
            "correctes-validated-menu-links-pr-model-10%.svg": analyse_annotations(),
        }
    for filename, fig in figures.items():
        if args.save:
            save_plot(fig, filename)
        if args.show:
            fig.show()


if __name__ == "__main__":
    main()
