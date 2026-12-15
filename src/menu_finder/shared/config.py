from pathlib import Path
from dotenv import load_dotenv
load_dotenv()

ROOT_DIR = Path(__file__).resolve().parents[3]   # this file is in src/menu_finder/shared/

PROMPTS_DIR = ROOT_DIR / "prompts"

RAW_DATA_DIR = ROOT_DIR / "data" / "raw_data"       # raw data = data from google maps api, research proj
API_DATA_DIR = ROOT_DIR / "data" / "api_runs"       # api_runs = responses from llm gateway
MENU_PAGES_DIR = ROOT_DIR / "data" / "menu_pages"   # menu_pages = downloaded menu pages/pdfs/images + fetch log
WOLT_DATA_DIR = ROOT_DIR / "data" / "wolt"          # wolt = venues, raw menus and items.csv per area, from wolt_menus.py
NETWORK_DATA_DIR = ROOT_DIR / "data" / "network"    # data used for network analysis
GEO_DATA_DIR = ROOT_DIR / "data" / "geo"            # area polygons (cph bydele + frederiksberg) for coverage analysis
COVERAGE_DATA_DIR = ROOT_DIR / "data" / "coverage"  # google maps <-> wolt links, from link_candidates.py / link_venues.py

PLOTS_DIR = ROOT_DIR / "plots"
RESULTS_DIR = ROOT_DIR / "results"                    # numbers and tables used in the report, one text file per analysis script
