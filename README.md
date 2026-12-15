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

## Code

The scripts are in `src/menu_finder/`, roughly in the order they are used:

| Folder | What the scripts do |
|---|---|
| `collect/` | get the data: the LLM runs, the menu pages, Wolt and the area borders |
| `prepare/` | filter the Google data, extract ingredients, link the two tracks and build the network |
| `annotate/` | command-line tools for labelling by hand |
| `analyse/` | the numbers and figures in the thesis |
| `shared/` | file paths and helper functions used by the other folders |

Every script starts with a description of what it does, its options and how to run it.

## Reproducing the results

The data is not in this repository, so the scripts only run with a local `data/` folder. Each `analyse_*.py` script, and `evaluate_links.py`, writes its numbers to a text file in `results/`. Run them from the root folder of the repository:

```
uv run python src/menu_finder/analyse/analyse_coverage.py
```

Scripts that draw figures also take `--show` (open them in the browser) and `--save` (overwrite the ones in `plots/`).

The figures of the network communities and the bridging ingredients are exported by hand from the pages in [`plots/d3_interactive_plots/`](plots/d3_interactive_plots/). Their data is written by `PYTHONHASHSEED=16 uv run python src/menu_finder/prepare/export_network_json.py`; the hash seed is needed to get the same communities.

### API keys

The analysis scripts need no keys. Two of the scripts that collect data do, and read them from a `.env` file in the root of the repository (gitignored, never commit it):

```
LLMGATEWAY_API_KEY=...    # llm_gateway_client.py, from LLM Gateway. Running it costs money
BIFROST_TOKEN=...         # fetch_frederiksberg.py, an API key from Dataforsyningen
```

Wolt's API needs no key.

## Conventions

Commit messages follow [Conventional Commits](https://www.conventionalcommits.org/) and are enforced by commitlint through pre-commit.
