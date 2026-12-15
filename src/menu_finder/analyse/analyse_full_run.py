"""Full run of Track A: do terra and luna find the same menus, and are the links right?

Both models were sent the 3,125 operational, "proper" restaurants on 2026-10-01 and 2026-10-02.

Steps, each writing its numbers to the results file:
    1. Cost and token usage per model, and what the money was spent on (input, output, web search).
    2. Agreement. Every restaurant falls in one of five groups: both models found no menu, both the same
       URL, both a different URL, only terra found one or only luna did. URLs are compared without https://,
       www. and trailing slashes (trim_urls). Cohen's kappa is for hasFoundMenu, whether a model found a menu.
    3. Manual verification of a random 10% of the restaurants where the models disagree (the last three
       groups), labelled with annotate_menulinks.py: the share of each label per model, and how many of the
       incorrect links have a note saying that the link is broken (the notes are free text and optional).

Options:
    --save    write the figures to plots/ (overwrites the ones used in the report)
    --show    open the figures in the browser

Output:
    results/full_run.txt    all the numbers and tables
With --save also the figures:
    plots/agreement-luna-terra-full.svg
    plots/annotated-menulinks-pr-model-full.svg

@author: Rakul Tórgarð & Claude Code
@review: Rakul Tórgarð

Run from the terminal (in the root folder of the repository):
    uv run python src/menu_finder/analyse/analyse_full_run.py
    uv run python src/menu_finder/analyse/analyse_full_run.py --save
"""
import argparse
import sys

import pandas as pd
import plotly.graph_objects as go
from sklearn.metrics import cohen_kappa_score

from menu_finder.shared.config import *
from menu_finder.shared.data_cleaner import get_df, trim_urls
from menu_finder.shared.plot_style import MARGIN, plot_title, save_plot
from menu_finder.shared.results import write_results

FULL_RUN = "2026100*"   # the date in the file names of the two full runs
ANNOTATIONS_FILE = API_DATA_DIR / "full_dataset_menulink_annotations.csv"

MODEL_PATTERN = r"(luna|terra)"   # the short model names used in the report

# what each part of the cost consists of, in the gateway's own field names
COST_PARTS = {
    'input': ['cost_details.input_cost', 'cost_details.cached_input_cost', 'cost_details.cache_write_input_cost'],
    'output': ['cost_details.output_cost'],
    'web search': ['cost_details.web_search_cost'],
}

# the five groups of agreement, with the colour of their bar segment and of the text in it
GROUP_COLORS = {
    "both none":     ("#D3D3D3", "#444444"),
    "same URL":      ("#636EFA", "white"),
    "different URL": ("#B1B7FD", "#444444"),
    "only terra":    ("#F59989", "#444444"),
    "only luna":     ("#FBD4CE", "#444444"),
}
DISAGREEMENT = ["different URL", "only terra", "only luna"]

# the annotation labels, ordered from correct to incorrect
LABELS = {   # label -> (legend name, bar color, text color)
    "correct_official_website": ("correct, official website", "#636EFA", "white"),
    "correct_third_party":      ("correct, third party",      "#A1A7FC", "#444444"),
    "correct_no_menu_found":    ("correct, no menu found",    "#D0D3FE", "#444444"),
    "incorrect_menu_exists":    ("incorrect, menu exists",    "#FBD4CE", "#444444"),
    "incorrect":                ("incorrect",                 "#F59989", "#444444"),
}


def load_answers():
    """One row per restaurant per model."""
    answers = trim_urls(get_df(API_DATA_DIR / "responses", FULL_RUN))
    answers["model"] = answers.model.str.extract(MODEL_PATTERN, expand=False)
    return answers


def analyse_cost(answers):
    print("--- 1. cost and token usage")
    files = sorted((API_DATA_DIR / "raw_responses").glob(FULL_RUN))
    raw = pd.concat([pd.read_json(f, lines=True)[["model", "usage"]] for f in files], ignore_index=True)
    model = raw.model.str.extract(MODEL_PATTERN, expand=False)
    usage = pd.json_normalize(raw.usage.tolist())   # one row per batch

    parts = pd.DataFrame({part: usage[cols].sum(axis=1) for part, cols in COST_PARTS.items()}).groupby(model).sum()
    tokens = usage.groupby(model)[["prompt_tokens", "prompt_tokens_details.cached_tokens", "completion_tokens", "reasoning_tokens"]].sum()
    tokens = tokens.rename(columns={"prompt_tokens_details.cached_tokens": "cached_tokens"})
    cost = usage.groupby(model).cost.sum()
    batches = model.value_counts()
    by_model = answers.groupby("model").hasFoundMenu

    print(f"batches per model: {batches.to_dict()}")
    print("\ncost ($):")
    print(parts.assign(total=cost).round(2).T.to_string())
    print(f"both models together: ${cost.sum():.2f}")
    print("\nshare of the model's cost (%):")
    print((100 * parts.div(cost, axis=0)).round(1).T.to_string())
    print("\ncost per restaurant and per found menu ($):")
    print(pd.DataFrame({"restaurant": cost / by_model.size(), "found menu": cost / by_model.sum()}).round(4).T.to_string())
    print("\ntokens:")
    print(tokens.T.to_string())
    print("\ncached share of the prompt tokens, reasoning share of the completion tokens (%), cached tokens per batch:")
    print(pd.DataFrame({"cached": 100 * tokens.cached_tokens / tokens.prompt_tokens,
                        "reasoning": 100 * tokens.reasoning_tokens / tokens.completion_tokens,
                        "cached per batch": tokens.cached_tokens / batches}).round(1).T.to_string())


def agreement_groups(answers):
    """The group of agreement each restaurant falls in, one of GROUP_COLORS."""
    found = answers.pivot(index="id", columns="model", values="hasFoundMenu").astype(bool)
    urls = answers.pivot(index="id", columns="model", values="normalized_urls")
    groups = pd.Series("both none", index=found.index)
    both = found.luna & found.terra
    groups[both & (urls.luna == urls.terra)] = "same URL"
    groups[both & (urls.luna != urls.terra)] = "different URL"
    groups[found.terra & ~found.luna] = "only terra"
    groups[found.luna & ~found.terra] = "only luna"
    return groups


def analyse_agreement(answers, groups):
    print("\n--- 2. agreement")
    found = answers.pivot(index="id", columns="model", values="hasFoundMenu").astype(bool)
    print("restaurants each model found a menu for:")
    print(pd.DataFrame({"found": found.sum(), "share (%)": (100 * found.mean()).round(1)}).to_string())

    counts = groups.value_counts().reindex(GROUP_COLORS.keys())
    shares = counts / counts.sum() * 100
    print("\nrestaurants by agreement:")
    print(pd.DataFrame({"restaurants": counts, "share (%)": shares.round(1)}).to_string())
    print(f"the models disagree (different URL, or only one found a menu) on {counts[DISAGREEMENT].sum():,} restaurants")
    print(f"\nCohen's kappa on hasFoundMenu: {cohen_kappa_score(found.terra, found.luna):.2f}")

    fig = go.Figure()
    for (name, share), n, (color, text_color) in zip(shares.items(), counts, GROUP_COLORS.values()):
        fig.add_trace(go.Bar(
            x=[share], y=[""], orientation="h", name=f"{name} ({n})",
            marker=dict(color=color, line=dict(color="white", width=1)),
            text=[f"{share:.1f}%" if share >= 5 else ""],   # no label on segments too narrow to fit it (only luna, 3.8%)
            textposition="inside", insidetextanchor="middle", textangle=0,
            textfont=dict(color=text_color),
            hovertemplate=f"<b>{name}</b><br>{n} restaurants<br>{share:.1f}%<extra></extra>",
        ))

    # brackets just above the bar for the two kinds of agreement (y in paper coordinates: the bar itself reaches up to ~0.44)
    def bracket(x1, y, text):
        fig.add_shape(type="path", path=f"M 0 {y - 0.05} L 0 {y} L {x1} {y} L {x1} {y - 0.05}",
                      xref="x", yref="paper", line=dict(color="#444444", width=1))
        fig.add_annotation(x=x1 / 2, y=y, xref="x", yref="paper", text=text, showarrow=False,
                           yanchor="bottom", font=dict(color="#444444"))

    full_agree = shares.iloc[:2].sum()
    found_agree = shares.iloc[:3].sum()
    bracket(found_agree, 0.84, f"agree on hasFoundMenu: {found_agree:.1f}%")
    bracket(full_agree, 0.6, f"full agreement: {full_agree:.1f}%")

    fig.update_traces(width=0.6)

    fig.update_layout(
        title=dict(
            text=plot_title("Agreement between luna and terra", f"n = {counts.sum():,} restaurants"),
            y=0.93, yanchor="top",   # pin the title to the top, so the legend fits below it
        ),
        barmode="stack",
        xaxis=dict(title="Percentage", range=[0, 100], dtick=25),
        yaxis=dict(showline=False, showticklabels=False, ticks="", domain=[0, 0.55]),   # leave room above the bar for the brackets
        height=400,
        width=700,
        legend=dict(
            orientation="h",       # one row just below the title
            xanchor="left",
            x=0,
            yanchor="bottom",
            y=1.02,
            traceorder="normal",   # plotly reverses the legend for stacked bars by default
        ),
        margin={**MARGIN, "t": 130},   # extra room at the top for the legend under the title
    )
    print(f"agree on hasFoundMenu: {found_agree:.1f}%, full agreement (both none or same URL): {full_agree:.1f}%")
    return fig


def analyse_annotations(groups):
    print("\n--- 3. manual verification")
    annotations = pd.read_csv(ANNOTATIONS_FILE)
    annotations["model"] = annotations.model.str.extract(MODEL_PATTERN, expand=False)
    verified = groups[annotations.id.unique()].value_counts().reindex(DISAGREEMENT)
    print(f"{verified.sum()} restaurants verified: {verified.to_dict()}")

    counts = pd.crosstab(annotations.model, annotations.label).reindex(columns=LABELS.keys(), fill_value=0)
    n_per_model = counts.sum(axis=1)
    shares = counts.div(n_per_model, axis=0) * 100
    correct_share = shares[[l for l in LABELS if l.startswith("correct")]].sum(axis=1)

    # best model on top
    order = correct_share.sort_values(ascending=False).index
    counts, shares, correct_share = counts.loc[order], shares.loc[order], correct_share.loc[order]
    print("\nlabels per model:")
    print(counts.T.to_string())
    print("\nshare of each model's restaurants (%):")
    print(shares.assign(correct_in_total=correct_share).round(1).T.to_string())

    incorrect = annotations[annotations.label == "incorrect"]
    notes = incorrect.notes.dropna()
    print(f"\n{len(incorrect)} incorrect links, {len(notes)} of them with a note, "
          f"{notes.str.lower().str.contains('broken').sum()} of those say that the link is broken")

    # model name + total correct share as the y tick label (second line slightly smaller than the 15px base font)
    y_labels = [f"{m}<br><span style='font-size:13px'>{c:.1f}% correct</span>" for m, c in correct_share.items()]

    fig = go.Figure()
    for label, (name, color, text_color) in LABELS.items():
        fig.add_trace(go.Bar(
            x=shares[label], y=y_labels, orientation="h", name=name,
            marker=dict(color=color, line=dict(color="white", width=1)),
            text=[f"{v:.1f}%" if v >= 5 else "" for v in shares[label]],   # no label on segments too narrow to fit it (the 4.0% ones)
            textposition="inside", insidetextanchor="middle", textangle=0,
            textfont=dict(color=text_color),
            customdata=counts[label],
            hovertemplate=f"<b>{name}</b><br>%{{customdata}} restaurants<br>%{{x:.1f}}%<extra></extra>",
        ))

    fig.update_traces(width=0.6)

    fig.update_layout(
        title=dict(
            text=plot_title("Manually annotated menu links per model", f"n = {n_per_model.iloc[0]:,} restaurants per model"),
            y=0.95, yanchor="top",   # pin the title to the top, so the legend fits below it
        ),
        barmode="stack",
        xaxis=dict(title="Percentage", range=[0, 100], dtick=25),
        yaxis=dict(showline=False, ticks="", autorange="reversed"),   # first model in order on top
        height=400,
        width=750,
        legend=dict(
            orientation="h",       # one row just below the title
            xanchor="left",
            x=0,
            yanchor="bottom",
            y=1.02,
            traceorder="normal",   # plotly reverses the legend for stacked bars by default
        ),
        margin={**MARGIN, "t": 130},   # extra room at the top for the legend under the title
    )
    return fig


def main():
    parser = argparse.ArgumentParser(description="Cost, agreement and correctness of terra and luna in the full run")
    parser.add_argument("--save", action="store_true", help="write the figures to plots/")
    parser.add_argument("--show", action="store_true", help="open the figures in the browser")
    args = parser.parse_args()

    if not list((API_DATA_DIR / "responses").glob(FULL_RUN)):
        sys.exit(f"no {FULL_RUN} files in {API_DATA_DIR / 'responses'}, run llm_gateway_client.py first")
    answers = load_answers()
    groups = agreement_groups(answers)

    with write_results("full_run.txt"):
        analyse_cost(answers)
        figures = {
            "agreement-luna-terra-full.svg": analyse_agreement(answers, groups),
            "annotated-menulinks-pr-model-full.svg": analyse_annotations(groups),
        }
    for filename, fig in figures.items():
        if args.save:
            save_plot(fig, filename)
        if args.show:
            fig.show()


if __name__ == "__main__":
    main()
