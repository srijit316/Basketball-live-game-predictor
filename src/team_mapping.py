"""Map ESPN team IDs to Massey team IDs using fuzzy matching.

Handles name discrepancies between the two sources (e.g., 'UConn' vs 'Connecticut').
"""

import csv
import difflib
from pathlib import Path

import pandas as pd

from src.colley import load_teams
from src.espn_api import get_espn_teams

# Manual overrides for names that fuzzy matching can't resolve.
# Key: ESPN display name (without mascot), Value: Massey team name
MANUAL_OVERRIDES = {
    "App State": "Appalachian_St",
    "Army": "Army",
    "BYU": "Brigham_Young",
    "Hawai'i": "Hawaii",
    "Kent State": "Kent_St",
    "Long Island University": "LIU_Brooklyn",
    "Oakland": "Oakland",
    "Penn State": "Penn_St",
    "Pennsylvania": "Pennsylvania",
    "Purdue": "Purdue",
    "SIU Edwardsville": "SIU_Edwardsville",
    "Stephen F. Austin": "Steph_F_Austin",
    "TCU": "TX_Christian",
    "Tulsa": "Tulsa",
    "UAB": "UAB",
    "UAlbany": "Albany",
    "UConn": "Connecticut",
    "UL Monroe": "UL_Monroe",
    "VMI": "VMI",
    "New Haven": "New_Haven",
    "Loyola Chicago": "Loyola_Chicago",
    "Loyola (MD)": "Loyola_MD",
    "Loyola Marymount": "Loyola_Marymount",
    "UMass": "Massachusetts",
    "UMass Lowell": "UMass_Lowell",
    "UT Arlington": "UT_Arlington",
    "UT Martin": "UT_Martin",
    "UTEP": "TX_El_Paso",
    "UTSA": "TX_San_Antonio",
    "NC State": "N_Carolina_St",
    "UNC Wilmington": "UNC_Wilmington",
    "UNC Greensboro": "UNC_Greensboro",
    "UNC Asheville": "UNC_Asheville",
    "Central Connecticut": "Central_Conn",
    "FIU": "Florida_Intl",
    "UNLV": "UNLV",
    "UMBC": "MD_Baltimore_Co",
    "USC": "Southern_Cal",
    "USC Upstate": "USC_Upstate",
    "SMU": "Southern_Methodist",
    "Saint Joseph's": "St_Josephs",
    "Saint Louis": "St_Louis",
    "Saint Mary's": "St_Marys",
    "St. John's": "St_Johns",
    "Saint Peter's": "St_Peters",
    "Saint Francis (PA)": "St_Francis_PA",
    "Ole Miss": "Mississippi",
    "Miami": "FL_Miami",
    "Miami (OH)": "Miami_OH",
    "IUPUI": "IUPUI",
    "IU Indianapolis": "IUPUI",
    "SFA": "Steph_F_Austin",
    "NIU": "Northern_Ill",
    "Louisiana": "Louisiana",
    "Pitt": "Pittsburgh",
    "VCU": "VA_Commonwealth",
    "UCF": "Central_Florida",
    "Cal State Bakersfield": "CS_Bakersfield",
    "Cal State Fullerton": "CS_Fullerton",
    "Cal State Northridge": "CS_Northridge",
    "San José State": "San_Jose_St",
    "Bowling Green": "Bowling_Green",
    "LMU": "Loyola_Marymount",
    "Tarleton State": "Tarleton_St",
    "McNeese": "McNeese_St",
    "Little Rock": "Ark_Little_Rock",
    "UAPB": "Ark_Pine_Bluff",
    "SIUE": "SIU_Edwardsville",
    "N.C. A&T": "N_Carolina_A&T",
    "A&M-Corpus Christi": "TX_A&M_Corp_Chr",
    "Campbell": "Campbell",
    "Canisius": "Canisius",
    "DePaul": "DePaul",
    "East Tennessee State": "E_Tennessee_St",
    "George Washington": "George_Washington",
    "Idaho State": "Idaho_St",
    "Iowa State": "Iowa_St",
    "Long Island University": "LIU_Brooklyn",
    "Miami (OH)": "Miami_OH",
    "Minnesota": "Minnesota",
    "Mississippi Valley State": "Miss_Valley_St",
    "Navy": "Navy",
    "Pennsylvania": "Penn",
    "Purdue Fort Wayne": "Purdue_Fort_Wayne",  # may not exist in all Massey datasets
    "Rider": "Rider",
    "Siena": "Siena",
    "South Dakota State": "South_Dakota_St",
    "St. Thomas-Minnesota": "St_Thomas_MN",
    "Texas A&M-Corpus Christi": "TX_A&M_Corp_Chr",
    "UT Rio Grande Valley": "UT_Rio_Grande_Vly",
    "Utah Tech": "Utah_Tech",
}

# Common mascot suffixes to strip for matching
MASCOTS = [
    "Wildcats", "Tigers", "Bulldogs", "Bears", "Eagles", "Cougars",
    "Panthers", "Hawks", "Cardinals", "Huskies", "Knights", "Warriors",
    "Rebels", "Mustangs", "Rams", "Volunteers", "Terriers", "Aggies",
    "Bruins", "Bobcats", "Hornets", "Jaguars", "Lions", "Owls",
    "Phoenix", "Pioneers", "Raiders", "Razorbacks", "Gaels", "Sharks",
    "Retrievers", "Bisons", "Bison", "Lancers", "Dolphins", "Flames",
    "Flyers", "Paladins", "Bearkats", "Billikens", "Blue Devils",
    "Blue Hens", "Blue Raiders", "Boilermakers", "Bonnies", "Braves",
    "Broncos", "Buckeyes", "Catamounts", "Cavaliers", "Chanticleers",
    "Chippewas", "Colonels", "Commodores", "Cornhuskers", "Crimson",
    "Crimson Tide", "Crusaders", "Dons", "Dukes", "Explorers",
    "Falcons", "Fighting Illini", "Fighting Irish", "Friars", "Gators",
    "Golden Flashes", "Golden Grizzlies", "Golden Hurricane",
    "Great Danes", "Green Wave", "Greyhounds", "Grizzlies", "Hatters",
    "Highlanders", "Hilltoppers", "Hoosiers", "Horned Frogs",
    "Hurricanes", "Javelinas", "Jayhawks", "Kangaroos", "Keydets",
    "Leathernecks", "Leopards", "Longhorns", "Lumberjacks", "Mastodons",
    "Mavericks", "Mean Green", "Miners", "Monarchs", "Mountaineers",
    "Musketeers", "Nittany Lions", "Orange", "Orangemen", "Ospreys",
    "Peacocks", "Penguins", "Quakers", "Rainbow Warriors",
    "Ramblers", "Red Flash", "Red Foxes", "Red Hawks", "Red Storm",
    "Redhawks", "Roadrunners", "Rockets", "Runnin' Bulldogs",
    "Salukis", "Scarlet Knights", "Seahawks", "Seminoles",
    "Shockers", "Skyhawks", "Sooners", "Spartans", "Spiders",
    "Stags", "Sun Devils", "Sycamores", "Tar Heels", "Terps",
    "Texans", "Thundering Herd", "Titans", "Trojans", "Utes",
    "Viking", "Vikings", "Vulcans", "War Hawks", "Warhawks",
    "Wolf Pack", "Wolfpack", "Wolverines", "Yellow Jackets", "Zips",
    "49ers", "Blazers", "Black Knights", "Chargers",
    "Cyclones", "Blue Demons", "Golden Gophers", "RedHawks",
    "Fighting Camels", "Golden Griffins", "Buccaneers",
    "Revolutionaries", "Bengals", "Lakers", "Delta Devils",
    "Midshipmen", "Broncs", "Saints", "Jackrabbits", "Tommies",
    "Islanders", "Vaqueros", "Trailblazers", "Terrapins",
]


def _strip_mascot(display_name: str) -> str:
    """Strip mascot suffix from ESPN display name."""
    name = display_name.strip()
    for mascot in sorted(MASCOTS, key=len, reverse=True):
        if name.endswith(" " + mascot):
            name = name[: -(len(mascot) + 1)].strip()
            break
    return name


def _normalize_for_matching(name: str) -> str:
    """Normalize a name for fuzzy matching."""
    return name.replace("_", " ").replace(".", "").replace("'", "").lower().strip()


def build_mapping(
    massey_teams_file: str = "data/raw/2024_Teams.txt",
) -> pd.DataFrame:
    """Build ESPN-to-Massey team ID mapping.

    Returns DataFrame with columns:
        espn_id, espn_name, massey_idx, massey_name, match_method
    """
    massey_teams = load_teams(massey_teams_file)
    espn_teams = get_espn_teams()

    massey_names = list(massey_teams["team_name"])
    massey_normalized = {_normalize_for_matching(n): i for i, n in enumerate(massey_names)}

    rows = []
    for et in espn_teams:
        espn_name = et["display_name"]
        espn_short = _strip_mascot(espn_name)
        espn_id = et["espn_id"]

        massey_idx = None
        match_method = "unmatched"

        # 1. Check manual overrides
        if espn_short in MANUAL_OVERRIDES:
            target = MANUAL_OVERRIDES[espn_short]
            if target in massey_names:
                massey_idx = massey_names.index(target)
                match_method = "manual"

        # 2. Direct normalized match
        if massey_idx is None:
            norm = _normalize_for_matching(espn_short)
            if norm in massey_normalized:
                massey_idx = massey_normalized[norm]
                match_method = "exact"

        # 3. Fuzzy match
        if massey_idx is None:
            norm = _normalize_for_matching(espn_short)
            candidates = list(massey_normalized.keys())
            matches = difflib.get_close_matches(norm, candidates, n=1, cutoff=0.6)
            if matches:
                massey_idx = massey_normalized[matches[0]]
                match_method = "fuzzy"

        rows.append({
            "espn_id": espn_id,
            "espn_name": espn_name,
            "massey_idx": massey_idx if massey_idx is not None else -1,
            "massey_name": massey_names[massey_idx] if massey_idx is not None else "",
            "match_method": match_method,
        })

    return pd.DataFrame(rows)


def build_and_save_mapping(
    massey_teams_file: str = "data/raw/2024_Teams.txt",
    output_file: str = "data/team_id_mapping.csv",
) -> pd.DataFrame:
    """Build mapping and save to CSV."""
    mapping = build_mapping(massey_teams_file)
    Path(output_file).parent.mkdir(parents=True, exist_ok=True)
    mapping.to_csv(output_file, index=False)

    matched = (mapping["massey_idx"] >= 0).sum()
    print(f"Mapped {matched}/{len(mapping)} ESPN teams to Massey IDs")

    unmatched = mapping[mapping["massey_idx"] < 0]
    if len(unmatched) > 0:
        print(f"Unmatched: {list(unmatched['espn_name'])}")

    return mapping


def load_mapping(filepath: str = "data/team_id_mapping.csv") -> pd.DataFrame:
    """Load a previously saved mapping CSV."""
    return pd.read_csv(filepath)


def espn_id_to_massey_idx(mapping: pd.DataFrame, espn_id: str) -> int | None:
    """Look up Massey index for an ESPN team ID. Returns None if not found."""
    row = mapping[mapping["espn_id"] == int(espn_id)]
    if row.empty:
        return None
    idx = int(row.iloc[0]["massey_idx"])
    return idx if idx >= 0 else None
