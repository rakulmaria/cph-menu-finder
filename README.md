# Copenhagen Menu Finder

*MSc thesis project: building an open, ingredient-level picture of what Copenhagen's restaurants serve.*

## Vision

Restaurant menus are a large, public description of what a city eats, but the data is scattered. Menus sit on restaurant websites, in PDFs and images, on delivery platforms, or nowhere at all. Nobody collects them in a structured form, so it is hard to ask questions like *"which ingredients dominate Copenhagen's restaurant food?"* or *"what would it take to estimate the nutritional or climate footprint of eating out?"*

This project builds that dataset in three steps:

1. **Find the menus.** For every restaurant in Copenhagen, find out whether a digital menu exists and where it is.
2. **Collect the menus.** Download the menus so they can be analysed offline.
3. **Break dishes into ingredients.** Turn free-text dish descriptions into normalised, verified ingredient lists. These can later be linked to reference data such as [DTU's Food Database](https://fcdb.fooddata.dk/search).

The project also studies the method itself: how reliably LLMs with web search can locate menus, and where they disagree.

## Two data tracks

| | **Track A: LLM menu finder** | **Track B: Wolt menus** |
|---|---|---|
| Source | Google Maps Places data for the Copenhagen bounds (from an earlier research project) | Wolt's internal venue and menu API |
| Coverage | ~3,125 operational, "proper" restaurants (after filtering) | ~2,080 venues delivering in Copenhagen |
| How | Two LLMs (`gpt-5.6-terra`, `gpt-5.6-luna`) with web search, via LLM Gateway | Grid of delivery-address query points, 2 km apart |
| Output | A menu URL (or none) per restaurant and model, plus the downloaded pages | Structured items with names, descriptions and prices in DKK |
| Status | Done and evaluated. Downloaded pages are still raw. | Done. Ingredients extracted and annotated, then used for the ingredient network. |

Track A answers *"can we find menus for all restaurants?"* Track B gives clean, structured menu text quickly, so the ingredient pipeline can be built and tested on it.

## Pipeline

```
Track A                                        Track B
───────                                        ───────
Google Maps raw places                         Wolt API
   │ prepare_data.py   (filter + format)          │ wolt_menus.py        (venues → menus → items.csv)
   ▼                                              ▼
LLM input JSON                                 items.csv
   │ llm_gateway_client.py (batched, web search)  │ build_wolt_data_model.py (spaCy da_core_news_trf lemmas)
   ▼                                              ▼
responses/<model>.csv                          item_ingredients.csv + ingredients.csv
   │ annotate_menulinks.py (manual verification)  │ annotate_ingredients.py (manual verification)
   │ fetch_menus.py        (httpx + Playwright)   ▼
   ▼                                           verified ingredient lists per dish
menu_pages/  (html / pdf / images / json)         │ prepare_network.py    (ingredient pairs)
                                                  │ export_network_json.py (backbone + communities)
                                                  ▼
                                               ingredient network

Both tracks: link_candidates.py → link_venues.py → annotate_venue_links.py   (which restaurants are on Wolt?)
```

## Results so far

**Menu finding (Track A, full dataset of 3,125 restaurants)**

- **Cost:** about $75 in total. Terra cost $55.79 and Luna $19.10. Web search is most of Luna's cost.
- **Agreement on whether a menu exists:** 86.6% (Cohen's κ = 0.658). Both models found a menu for 2,090 restaurants and both found none for 617.
- **Agreement on the URL:** 1,010 of the 2,090 restaurants got the exact same URL after normalising. These links are accepted as correct.
- **Manual verification** of 150 disagreement cases, following the [menu-link annotation codebook](cph-menu-finder.wiki/Annotation-Codebook-model-response.md): Terra was correct 71.3% of the time and Luna 57.3%. The errors were broken links, closed restaurants, drinks-only menus, special offers and wrong restaurants.

**Ingredients (Track B)**

- Food items are filtered from drinks and extras, then lemmatised with spaCy. The kept nouns become *raw ingredients*.
- Raw ingredients are reviewed by hand, most frequent first, following the [ingredient annotation codebook](cph-menu-finder.wiki/Annotation-Codebook-ingredients.md). Each one is kept, spelling-corrected or mapped to a canonical Danish name, or dropped.
- 1,086 of the 13,468 raw ingredients are reviewed: all that appear in 50 menu items or more, which is 88.5% of all occurrences. They give 370 verified ingredients.

**Coverage (both tracks)**

- 1,262 of the 3,125 Google Maps restaurants (40.4%) are on Wolt. Indian, sushi and pizza restaurants are covered best, Danish, French and fine dining worst.

**Ingredient network (Track B)**

- Two ingredients are linked when they are in the same menu item: 370 ingredients and 22,095 pairs. The Noise-Corrected backbone at δ = 72 keeps 353 ingredients and 877 pairs.
- The Leiden algorithm finds 18 communities in the backbone (modularity 0.749), most of them a recognisable cuisine or type of dish.

The numbers are in [`results/`](results/) and the plots in [`plots/`](plots/).

## Reproducing the results

The data is not in this repository, so the scripts only run with a local `data/` folder. Run them from inside `src/cph-menu-finder/`:

```
uv run python analyse_coverage.py           # writes the numbers to results/coverage.txt
uv run python analyse_coverage.py --show    # also opens the figures in the browser
uv run python analyse_coverage.py --save    # also overwrites the figures in plots/
```

| Script | Results | Figures and tables in the thesis |
|---|---|---|
| `analyse_google_data.py` | `google_data.txt` | Tables 1 and 13, Appendix A.3 |
| `analyse_pilot_run.py` | `pilot_run.txt` | Figures 5, 6 and 7, Table 6 |
| `analyse_full_run.py` | `full_run.txt` | Figures 8 and 9, Table 8 |
| `analyse_wolt.py` | `wolt.txt` | Tables 2 and 3 |
| `evaluate_links.py` | `evaluate_links.txt` | Table 10 |
| `analyse_coverage.py` | `coverage.txt` | Figures 14, 15 and 16, Table 9 |
| `analyse_network.py` | `network.txt` | Figures 13 and 18, Tables 12 and 15 |
| `analyse_leiden_runs.py` | `leiden_runs.txt` | Table 11 |

`evaluate_links.py`, `analyse_google_data.py`, `analyse_wolt.py` and `analyse_leiden_runs.py` have no figures, and no options.

Some figures are not drawn by a script:

- **Figures 17 and 19** are saved by hand with the "export SVG" button of the interactive pages in [`d3_interactive_plots/`](d3_interactive_plots/): `network.html` (arranged by community, δ = 72) and `betweenness_panels.html`. The pages read `network.json`, written by `PYTHONHASHSEED=16 uv run python export_network_json.py`. The hash seed is needed to get the same communities.
- **Figures 3, 4 and 10** are Mermaid diagrams. Their source is in the `.md` files in `plots/`.

## Conventions

Commit messages follow [Conventional Commits](https://www.conventionalcommits.org/) and are enforced by commitlint through pre-commit.
