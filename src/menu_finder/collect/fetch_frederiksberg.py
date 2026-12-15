"""
Fetch the Frederiksberg Kommune boundary (DAGI, kommunekode 0147) from Dataforsyningen's
Bifrost API and save it as GeoJSON in WGS84, so it can be combined with the City of
Copenhagen's bydele polygons (opendata.dk) for the coverage analysis.

Why Bifrost: since 30 Nov 2026 all Dataforsyningen services need a login, and the old
DAWA endpoint (api.dataforsyningen.dk/kommuner) answers 401. Bifrost is the search
service that serves DAGI.

Steps:
    1. POST /search with target "kommune", input "0147" and geometry=true
    2. Bifrost always returns EPSG:25832 (UTM 32N, metres), so every coordinate is
       transformed to EPSG:4326 (lon/lat), the CRS of the Google Maps and Wolt points
    3. Save as a one-feature FeatureCollection

Note: Bifrost's polygons are simplified ("Polygoner er forenklede"). That is fine for
assigning restaurants to areas, but points right on the border can land on the wrong side.

Requires BIFROST_TOKEN in .env (a Dataforsyningen API key).

Outputs:
    data/geo/frederiksberg.geojson

@author: Claude Code
@review: Rakul Tórgarð

Usage:
    uv run python src/menu_finder/collect/fetch_frederiksberg.py
"""
import json
import os
import sys

import httpx
from dotenv import load_dotenv
from pyproj import Transformer

from menu_finder.shared.config import *

BIFROST_URL = "https://bifrost.dataforsyningen.dk/search"
KOMMUNEKODE = "0147"
OUT_FILE = GEO_DATA_DIR / "frederiksberg.geojson"


def to_wgs84(coords, transformer):
    """Transform nested GeoJSON coordinate lists, whatever their depth."""
    if isinstance(coords[0], (int, float)):
        return list(transformer.transform(coords[0], coords[1]))
    return [to_wgs84(c, transformer) for c in coords]


def main():
    load_dotenv(ROOT_DIR / ".env")
    token = os.getenv("BIFROST_TOKEN")
    if not token:
        sys.exit("BIFROST_TOKEN not found in .env")

    response = httpx.post(
        BIFROST_URL,
        headers={"Authorization": f"Bearer {token}"},
        json={"input": KOMMUNEKODE, "target": "kommune", "limit": 1, "geometry": True},
        timeout=30,
    )
    response.raise_for_status()
    match = response.json()["matches"][0]

    geometry = match["geometry"]
    assert geometry["srid"] == 25832, f"unexpected srid {geometry['srid']}"
    transformer = Transformer.from_crs("EPSG:25832", "EPSG:4326", always_xy=True)
    geojson = geometry["geojson"]
    geojson["coordinates"] = to_wgs84(geojson["coordinates"], transformer)

    feature = {
        "type": "Feature",
        "properties": {"navn": "Frederiksberg", "kommunekode": KOMMUNEKODE, "source": "DAGI via Bifrost"},
        "geometry": geojson,
    }
    GEO_DATA_DIR.mkdir(parents=True, exist_ok=True)
    OUT_FILE.write_text(json.dumps({"type": "FeatureCollection", "features": [feature]}, ensure_ascii=False))
    print(f"{match['result']} ({geojson['type']}) saved to {OUT_FILE}")


if __name__ == "__main__":
    main()
