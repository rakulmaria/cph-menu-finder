"""Coverage: which Google Maps restaurants do we lose by using Wolt menus only? (RQ2)

Google Maps is the reference population: the 3,125 operational, "proper" restaurants of Track A. A
restaurant is on Wolt when link_venues.py linked it to a Wolt venue, otherwise it is lost. Coverage is
measured from the Google side only, using Google's own fields, so Wolt's conventions never have to be
mapped onto Google's. How good the linking itself is, is measured by evaluate_links.py.

Steps, each writing its numbers and the table behind its figure to the results file:
    1. Price. Google's priceLevel, with expensive and very expensive grouped (very expensive has only 15
       restaurants). 60% have no price level, but many of them have Google's other price field, the price
       per person in fixed buckets (1-100 kr, 100-200 kr, ..., 1000+ kr). For those the level is inferred
       from the bucket's start price, with the cut-offs that best reproduce Google's own levels on the
       restaurants that have both fields:
           under 100 kr   inexpensive
           100-999 kr     moderate
           1000+ kr       expensive + very expensive
       Restaurants with neither field are their own group.
    2. Restaurant type. primaryType, or when that is just "restaurant" (47%) the first specific restaurant
       type in types, by the same rule that defines the population (prepare_data.is_restaurant_type). The
       type is never guessed from the name. The types are grouped into cuisines (GROUPS) after Google's own
       list of place types (Table A, Food and Drink, in the Places API documentation). What is left goes into
           other                       a restaurant type in no group, either too small (vegan, barbecue) or
                                       saying nothing about the cuisine (family, buffet), or only types that
                                       are no restaurant types (bar, cafe, meal_takeaway)
           no specific type on Google  only the generic types every restaurant has. Shown last in the
                                       figure, below a dashed line, as it is no cuisine
    3. Area. The 10 bydele of Copenhagen Municipality plus Frederiksberg. Only the 2,202 restaurants inside
       one of them are used, so this population is smaller than in 1 and 2. The map shades each area on a
       scale centred on the coverage of all of them together: yellow is covered as well as the whole, red
       worse, green better.

Options:
    --save    write the figures to plots/ (overwrites the ones used in the report)
    --show    open the figures in the browser

Output:
    results/coverage.txt    all the numbers and tables
With --save also the figures:
    plots/coverage-price-level-full.svg
    plots/coverage-restaurant-type-full.svg
    plots/coverage-area-map-full.svg

@author: Rakul Tórgarð & Claude Code
@review: Rakul Tórgarð

Run from the terminal (in the root folder of the repository):
    uv run python src/menu_finder/analyse/analyse_coverage.py
    uv run python src/menu_finder/analyse/analyse_coverage.py --save
"""
import argparse
import sys

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from matplotlib.path import Path as MPath

from menu_finder.shared.config import *
from menu_finder.prepare.link_venues import load_areas, polygons
from menu_finder.shared.plot_style import MARGIN, plot_title, save_plot
from menu_finder.prepare.prepare_data import is_restaurant_type
from menu_finder.shared.results import write_results

LINKS_FILE = COVERAGE_DATA_DIR / "gmaps_links.csv"

ON_WOLT_COLOR = "#636efa"   # plotly's first colour
LOST_COLOR = "#cccccc"
Y_TICK_STEP = 20   # %

PRICE_LEVELS = {
    "PRICE_LEVEL_INEXPENSIVE": "inexpensive",
    "PRICE_LEVEL_MODERATE": "moderate",
    "PRICE_LEVEL_EXPENSIVE": "expensive + very expensive",
    "PRICE_LEVEL_VERY_EXPENSIVE": "expensive + very expensive",
}
NO_PRICE = "no price on Google"
PRICE_ORDER = list(dict.fromkeys(PRICE_LEVELS.values())) + [NO_PRICE]

GROUPS = {
    "pizza": ["pizza_restaurant", "pizza_delivery"],
    "burger & fast food": ["fast_food_restaurant", "hamburger_restaurant", "bagel_shop", "american_restaurant", "diner",
                           "chicken_restaurant", "western_restaurant"],
    "sushi & japanese": ["sushi_restaurant", "japanese_restaurant", "ramen_restaurant"],
    # hawaiian is mostly poke
    "other asian": ["thai_restaurant", "asian_restaurant", "vietnamese_restaurant", "chinese_restaurant", "korean_restaurant",
                    "hawaiian_restaurant", "asian_fusion_restaurant", "dim_sum_restaurant", "filipino_restaurant",
                    "indonesian_restaurant", "hot_pot_restaurant", "dumpling_restaurant", "chinese_noodle_restaurant",
                    "taiwanese_restaurant", "cambodian_restaurant", "malaysian_restaurant", "cantonese_restaurant",
                    "korean_barbecue_restaurant"],
    "indian & south asian": ["indian_restaurant", "pakistani_restaurant", "afghani_restaurant", "south_indian_restaurant"],
    "middle eastern & turkish": ["turkish_restaurant", "lebanese_restaurant", "middle_eastern_restaurant", "persian_restaurant",
                                 "gyro_restaurant", "falafel_restaurant"],
    "mexican & latin american": ["mexican_restaurant", "argentinian_restaurant", "taco_restaurant", "latin_american_restaurant",
                                 "brazilian_restaurant", "tex_mex_restaurant"],
    "italian": ["italian_restaurant"],
    "brunch & breakfast": ["brunch_restaurant", "breakfast_restaurant"],
    # Danish & European, by its parts
    "danish": ["danish_restaurant", "scandinavian_restaurant"],
    "french": ["french_restaurant"],
    "fine dining": ["fine_dining_restaurant"],
    "seafood": ["seafood_restaurant", "oyster_bar_restaurant"],
    "other european": ["bistro", "greek_restaurant", "mediterranean_restaurant", "tapas_restaurant", "spanish_restaurant",
                       "eastern_european_restaurant", "portuguese_restaurant", "austrian_restaurant", "croatian_restaurant",
                       "irish_restaurant", "fondue_restaurant", "european_restaurant"],
}
TYPE_TO_GROUP = {t: group for group, types in GROUPS.items() for t in types}

# the types Google gives every restaurant: they say only that it is a place that serves food
GENERIC_TYPES = {"restaurant", "food", "point_of_interest", "establishment"}
OTHER = "other"                         # a restaurant type in no group above, or only non-restaurant types (bar, cafe, ...)
NO_TYPE = "no specific type on Google"  # only the generic types in primaryType and types

LABEL_NAMES = {"Vesterbro-Kongens Enghave": "Vesterbro",   # shorter names on the map
               "Amager Øst": "Amager (Ø)", "Amager Vest": "Amager (V)"}
LABEL_GRID = 150   # grid points per side when searching for a label's spot
SPREAD = 20   # percentage points on each side of the middle of the map's colour scale, enough for every area
# the colour bar lies under the map, at a fixed place so the dashed line at the overall can be drawn on
# it (plotly bars can't draw lines themselves). In pixels, as plotly gives the bar's thickness and padding in pixels
MAP_WIDTH, MAP_HEIGHT, MAP_TOP_MARGIN, MAP_BOTTOM_MARGIN = 750, 800, 90, 110
PLOT_HEIGHT = MAP_HEIGHT - MAP_TOP_MARGIN - MAP_BOTTOM_MARGIN
CBAR_GAP, CBAR_PAD, CBAR_THICKNESS, CBAR_LEN = 10, 10, 20, 0.6   # gap below the map, padding, thickness in px
CBAR_Y = -CBAR_GAP / PLOT_HEIGHT                        # the bar's top edge (with padding), as a share of the map's height
BAR_TOP = CBAR_Y - CBAR_PAD / PLOT_HEIGHT


def coverage(gm, group):
    """Per group: n, how many are on Wolt and how many are lost, as counts and shares."""
    table = gm.groupby(group, observed=True).on_wolt.agg(n="size", on_wolt="sum")
    table["lost"] = table.n - table.on_wolt
    table["coverage"] = (table.on_wolt / table.n).round(3)
    table["lost_share"] = (table.lost / table.n).round(3)
    return table


def plot_stacked(table, title, subtitle=None, ticktext=None, horizontal=False):
    """100% stacked bars: on Wolt first, lost after it with its share.
    ticktext: the bar labels, if they should differ from the table's index.
    horizontal: one row per group (the first at the top), for many groups or long names."""
    labels = list(table.index.astype(str))
    on, lost = 100 * table.on_wolt / table.n, 100 * table.lost / table.n
    ticktext = ticktext or labels
    # horizontal bars swap the axes: the groups go on y, the shares on x
    bar = lambda values, **kwargs: go.Bar(**({"y": labels, "x": values, "orientation": "h"} if horizontal else
                                            {"x": labels, "y": values}), **kwargs)
    fig = go.Figure([
        bar(on, name="on Wolt", marker_color=ON_WOLT_COLOR),
        # only the lost share is written out, as that is what the plot is about
        bar(lost, name="lost", marker_color=LOST_COLOR, text=[f"{s:.0f}%" for s in lost],
            textposition="inside", insidetextanchor="middle", textangle=0, textfont_color="black"),
    ])
    fig.update_traces(marker_line_color="white", marker_line_width=2,
                      hovertemplate="%{fullData.name}: %{" + ("x" if horizontal else "y") + ":.1f}%<extra></extra>")
    fig.update_layout(
        barmode="stack", bargap=0.3, title=plot_title(title, subtitle),
        # horizontal: room on the right for the 100% label at the end of the x-axis
        margin=MARGIN | {"t": 120} | ({"r": 45} if horizontal else {}),
        width=750 if horizontal else 650, height=160 + 32 * len(table) if horizontal else 580,
        # one row just below the subtitle, starting at the same left edge as the title
        # traceorder normal: plotly lists stacked bars top first, this keeps "on Wolt" first
        legend=dict(orientation="h", traceorder="normal", xref="container", x=0.05, xanchor="left",
                    yref="container", y=1 - 105 / (160 + 32 * len(table)) if horizontal else 0.85, yanchor="top"),
    )
    share_axis = dict(range=[0, 100], dtick=Y_TICK_STEP, ticksuffix="%", title="Share of Google Maps restaurants",
                      # grid behind the bars: it shows in the gaps between the bars
                      showgrid=True, gridcolor="#e5e5e5", gridwidth=0.5,
                      minor=dict(ticks="outside", ticklen=3, tickcolor="black", dtick=10, showgrid=False))
    if horizontal:
        fig.update_yaxes(tickvals=labels, ticktext=[f"{t} (n = {n:,})" for t, n in zip(ticktext, table.n)],
                         ticks="", autorange="reversed")
        fig.update_xaxes(share_axis)
    else:
        fig.update_xaxes(tickvals=labels, ticktext=[f"{t}<br>n = {n:,}" for t, n in zip(ticktext, table.n)], ticks="")
        fig.update_yaxes(share_axis)
    return fig


def add_price(gm):
    """Add price (Google's level, else inferred from the start price) and price_source to gm."""
    measured = gm.priceLevel.map(PRICE_LEVELS)
    # the start price is 1, 100, 200, ... or 1000 (1000+ has no end price), so these bins hold one or more buckets
    inferred = pd.cut(gm.startPrice, [0, 99, 999, float("inf")], labels=PRICE_ORDER[:3]).astype(object)

    # how well the inferred level reproduces Google's own, on the restaurants that have both
    both = measured.notna() & inferred.notna()
    print(f"inferred level = Google's level for {(measured[both] == inferred[both]).mean():.0%} of the {both.sum()} restaurants with both")
    print(pd.crosstab(measured[both], inferred[both], rownames=["Google's level"], colnames=["inferred"]).to_string(), "\n")

    gm["price"] = pd.Categorical(measured.fillna(inferred).fillna(NO_PRICE), categories=PRICE_ORDER, ordered=True)
    gm["price_source"] = measured.notna().map({True: "measured", False: "inferred"}).where(gm.price != NO_PRICE, "none")


def analyse_price(gm):
    print("\n--- 1. price level")
    print(gm.priceLevel.value_counts(dropna=False).to_string(), "\n")
    add_price(gm)
    price = coverage(gm, "price")
    # how many in each group are Google's own level and how many inferred
    print(price.join(pd.crosstab(gm.price, gm.price_source)).to_string())

    expensive = gm.price == "expensive + very expensive"
    print(f"\nexpensive + very expensive: {expensive.mean():.1%} of all restaurants, "
          f"{expensive[gm.on_wolt].mean():.1%} of those on Wolt. The ones on Wolt:")
    print(gm[expensive & gm.on_wolt].sort_values("name")[["name", "area", "price_source"]].to_string(index=False))

    fig = plot_stacked(price, "Google Maps restaurants on Wolt, by price level",
                       f"n = {len(gm):,}",
                       # the grouped labels on two lines, so they fit under their column
                       ticktext=[p.replace(" + ", " +<br>").replace(" on ", "<br>on ") for p in price.index])
    fig.update_xaxes(title="Price level")
    return fig


def first_specific(types):
    # the first restaurant type in the list that says more than "restaurant"
    specific = [t for t in types if t != "restaurant" and is_restaurant_type([t]).iloc[0]]
    return specific[0] if specific else None


def add_type_group(gm):
    """Add types (from the raw data), google_type and type_group to gm."""
    raw = pd.read_json(RAW_DATA_DIR / "copenhagen-bounds-full-raw.json")[["id", "types"]]
    gm["types"] = gm.id.map(raw.drop_duplicates("id").set_index("id").types)
    from_types = gm.types.map(first_specific)
    gm["google_type"] = gm.primaryType.where(gm.primaryType != "restaurant").fillna(from_types)
    print(f"primaryType 'restaurant': {(gm.primaryType == 'restaurant').sum()}, "
          f"of which specific in types: {(gm.primaryType.eq('restaurant') & from_types.notna()).sum()}, "
          f"still none: {gm.google_type.isna().sum()}")

    only_generic = gm.google_type.isna() & gm.types.map(lambda types: set(types) <= GENERIC_TYPES)
    gm["type_group"] = gm.google_type.map(TYPE_TO_GROUP).fillna(OTHER).where(~only_generic, NO_TYPE)
    other = gm.type_group == OTHER
    print(f"{OTHER}: {other.sum()}, of which a restaurant type in no group: {(other & gm.google_type.notna()).sum()}, "
          f"only non-restaurant types (bar, cafe, ...): {(other & gm.google_type.isna()).sum()}. {NO_TYPE}: {only_generic.sum()}")
    # every type in GROUPS occurs in the data
    assert set(TYPE_TO_GROUP) <= set(gm.google_type.dropna()), set(TYPE_TO_GROUP) - set(gm.google_type.dropna())


def analyse_restaurant_type(gm):
    print("\n--- 2. restaurant type")
    add_type_group(gm)
    restaurant_type = coverage(gm, "type_group").sort_values("coverage", ascending=False)
    # the cuisines by coverage, then NO_TYPE last, as it is no cuisine
    restaurant_type = pd.concat([restaurant_type.drop(NO_TYPE), restaurant_type.loc[[NO_TYPE]]])
    print(restaurant_type.to_string())

    fig = plot_stacked(restaurant_type, "Google Maps restaurants on Wolt, by restaurant type",
                       f"n = {len(gm):,}", horizontal=True,
                       ticktext=[f"<i>{t}</i>" if t == NO_TYPE else t for t in restaurant_type.index])
    # dashed line between the cuisines and "no type", which is no cuisine. The rows are numbered
    # 0, 1, ... from the top, so the line lies half a row above the last
    fig.add_hline(y=len(restaurant_type) - 1.5, line_color="black", line_width=0.4, line_dash="dash")
    return fig


def label_point(geometry):
    """The point of the area's largest polygon that lies furthest from its border, as (lat, lon).
    Unlike the centroid it is always inside, also for L-shaped areas like Vesterbro or Amager Vest"""
    outer = np.array(max((p[0] for p in polygons(geometry)), key=len))
    # in km, so a step east counts as much as a step north (a degree of longitude is shorter here)
    scale = np.array([111 * np.cos(np.radians(outer[:, 1].mean())), 111])
    ring = outer * scale
    xs, ys = np.meshgrid(np.linspace(*ring[:, 0][[ring[:, 0].argmin(), ring[:, 0].argmax()]], LABEL_GRID),
                         np.linspace(*ring[:, 1][[ring[:, 1].argmin(), ring[:, 1].argmax()]], LABEL_GRID))
    grid = np.column_stack([xs.ravel(), ys.ravel()])
    grid = grid[MPath(ring).contains_points(grid)]
    # distance from each grid point to the nearest edge of the ring
    a, b = ring[:-1], ring[1:]
    ab = b - a
    t = np.clip(((grid[:, None] - a) * ab).sum(-1) / (ab ** 2).sum(-1).clip(1e-12), 0, 1)
    dist = np.linalg.norm(grid[:, None] - (a + t[..., None] * ab), axis=-1).min(axis=1)
    lon, lat = grid[dist.argmax()] / scale
    return lat, lon


def analyse_area(gm):
    print("\n--- 3. area")
    in_area = gm[gm.area.notna()]   # coverage() leaves out the restaurants without an area
    print(f"{len(in_area):,} of {len(gm):,} restaurants inside the areas, {in_area.on_wolt.mean():.0%} on Wolt")
    area = coverage(gm, "area").sort_values("coverage", ascending=False)
    print(area.to_string())

    # the area polygons as one GeoJSON, with the area name as the id plotly joins on
    areas_geojson = {"type": "FeatureCollection",
                     "features": [{"type": "Feature", "id": name, "properties": {}, "geometry": geometry}
                                  for name, geometry in load_areas()]}
    # shares from the counts, not from area.coverage, which is already rounded to 3 decimals and would round twice
    map_df = area.reset_index().assign(coverage_pct=lambda d: 100 * d.on_wolt / d.n, lost_pct=lambda d: 100 * d.lost / d.n)
    label_at = pd.DataFrame({name: label_point(geometry) for name, geometry in load_areas()}, index=["lat", "lon"]).T

    # diverging around the coverage of all restaurants: red below it, yellow at it, green above it.
    # Geyser runs green -> yellow -> red, so it is reversed. The range is symmetric around the middle,
    # so the yellow sits exactly at the overall coverage
    overall_pct = 100 * in_area.on_wolt.mean()
    fig = px.choropleth_map(
        map_df, geojson=areas_geojson, locations="area", color="coverage_pct",
        color_continuous_scale="Geyser_r", range_color=[overall_pct - SPREAD, overall_pct + SPREAD],
        map_style="carto-positron-nolabels", center={"lat": 55.68, "lon": 12.555}, zoom=10.6, opacity=0.8,
        custom_data=["n", "on_wolt", "lost", "lost_pct"],
        title=plot_title("Google Maps restaurants on Wolt, by area",
                         f"n = {len(in_area):,}"),
    )
    # below="": the areas are drawn above every layer of the base map, so its roads don't cross them
    fig.update_traces(below="", marker_line_color="white", marker_line_width=1.5,
                      hovertemplate="<b>%{location}</b><br>on Wolt: %{z:.0f}% (%{customdata[1]} of %{customdata[0]})"
                                    "<br>lost: %{customdata[3]:.0f}% (%{customdata[2]})<extra></extra>")
    # area name and coverage on the map
    fig.add_trace(go.Scattermap(
        lat=label_at.lat[map_df.area], lon=label_at.lon[map_df.area], mode="text", hoverinfo="skip", showlegend=False,
        # map text takes no HTML except line breaks. The base map is the one without place names, as the map
        # hides a text label that collides with one of those
        text=[f"{LABEL_NAMES.get(a, a).replace('-', '-<br>')}<br>{c:.0f}%" for a, c in zip(map_df.area, map_df.coverage_pct)],
        textfont=dict(size=13, color="black"),
    ))
    fig.update_layout(width=MAP_WIDTH, height=MAP_HEIGHT,
                      # fixed margins, so the bar is where CBAR_Y/BAR_TOP say
                      margin=MARGIN | {"t": MAP_TOP_MARGIN, "b": MAP_BOTTOM_MARGIN, "autoexpand": False},
                      # no title on the bar: a title takes room from the bar and moves its middle. Regular ticks
                      coloraxis_colorbar=dict(orientation="h", title_text="", ticksuffix="%", tick0=0, dtick=10,
                                              len=CBAR_LEN, x=0.5, xanchor="center", y=CBAR_Y, yanchor="top",
                                              ypad=CBAR_PAD, thickness=CBAR_THICKNESS))
    # the bar's title, under its tick labels. As separate text, since a title on the bar moves the bar
    fig.add_annotation(xref="paper", yref="paper", x=0.5, y=BAR_TOP - (CBAR_THICKNESS + 30) / PLOT_HEIGHT,
                       xanchor="center", yanchor="top", showarrow=False, text="Share of the area's restaurants on Wolt")

    # dashed line at the overall, which is the bar's horizontal middle as the range is symmetric around it.
    # Plotly draws colour bars above shapes, so the dashes are annotation arrows (5 px, 3 px apart),
    # which it draws above them, from 4 px above the bar to 4 px below it
    DASH, GAP = 5, 3
    for start in range(-4, CBAR_THICKNESS + 4, DASH + GAP):
        fig.add_annotation(xref="paper", yref="paper", x=0.5, y=BAR_TOP - start / PLOT_HEIGHT,
                           ax=0, ay=DASH, text="", showarrow=True, arrowhead=0, arrowwidth=1.5, arrowcolor="black",
                           standoff=0, startstandoff=0)
    return fig


def main():
    parser = argparse.ArgumentParser(description="Coverage of the Google Maps restaurants by Wolt")
    parser.add_argument("--save", action="store_true", help="write the figures to plots/")
    parser.add_argument("--show", action="store_true", help="open the figures in the browser")
    args = parser.parse_args()

    if not LINKS_FILE.exists():
        sys.exit(f"{LINKS_FILE} not found, run link_venues.py first")
    gm = pd.read_csv(LINKS_FILE)

    with write_results("coverage.txt"):
        n, on_wolt = len(gm), gm.on_wolt.sum()
        print(f"{n:,} Google Maps restaurants: {on_wolt:,} on Wolt ({on_wolt / n:.1%}), {n - on_wolt:,} lost ({1 - on_wolt / n:.1%})")

        figures = {
            "coverage-price-level-full.svg": analyse_price(gm),
            "coverage-restaurant-type-full.svg": analyse_restaurant_type(gm),
            "coverage-area-map-full.svg": analyse_area(gm),
        }
    for filename, fig in figures.items():
        if args.save:
            save_plot(fig, filename)
        if args.show:
            fig.show()


if __name__ == "__main__":
    main()
