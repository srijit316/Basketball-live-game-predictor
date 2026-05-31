"""Build training dataset from ESPN historical play-by-play data.

For each completed game:
1. Fetch play-by-play from ESPN (cached to disk)
2. Reconstruct score timeline
3. Sample snapshots every 2 minutes (20 snapshots per game)
4. Compute features at each snapshot (including Colley ratings)
5. Label = did home team win (binary)

Output: data/processed/training_data.parquet (~100K rows)
"""

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.colley import load_teams, load_games, compute_colley_ratings
from src.espn_api import (
    get_play_by_play_cached,
    get_season_game_ids,
    get_game_teams,
    reconstruct_score_timeline,
)
from src.features import features_from_timeline, FEATURE_NAMES
from src.team_mapping import load_mapping, espn_id_to_massey_idx


def build_training_data(
    event_ids: list[str],
    colley_ratings: np.ndarray,
    mapping: pd.DataFrame,
    cache_dir: str = "data/raw/pbp",
    sample_interval: float = 120.0,
) -> pd.DataFrame:
    """Build training dataset from a list of ESPN event IDs.

    Args:
        event_ids: List of ESPN event IDs for completed games.
        colley_ratings: Pre-computed Colley ratings array.
        mapping: ESPN-to-Massey team ID mapping DataFrame.
        cache_dir: Directory for caching play-by-play JSON.
        sample_interval: Seconds between snapshot samples.

    Returns:
        DataFrame with FEATURE_NAMES columns + 'home_win' label + 'event_id'.
    """
    all_rows = []
    skipped = 0

    for i, event_id in enumerate(event_ids):
        if (i + 1) % 100 == 0:
            print(f"Processing game {i + 1}/{len(event_ids)}...")

        try:
            result = process_single_game(
                event_id, colley_ratings, mapping, cache_dir, sample_interval
            )
            if result is not None:
                all_rows.append(result)
            else:
                skipped += 1
        except Exception as e:
            skipped += 1
            if (i + 1) % 100 == 0:
                print(f"  Error on {event_id}: {e}")

    if not all_rows:
        return pd.DataFrame()

    df = pd.concat(all_rows, ignore_index=True)
    print(f"\nProcessed {len(event_ids)} games: {len(all_rows)} succeeded, {skipped} skipped")
    print(f"Total training rows: {len(df)}")
    return df


def process_single_game(
    event_id: str,
    colley_ratings: np.ndarray,
    mapping: pd.DataFrame,
    cache_dir: str = "data/raw/pbp",
    sample_interval: float = 120.0,
) -> pd.DataFrame | None:
    """Process a single game into training snapshots.

    Returns DataFrame with features + label, or None if game can't be processed.
    """
    # Get play-by-play
    plays = get_play_by_play_cached(event_id, cache_dir)
    if not plays:
        return None

    # Get team info
    team_info = get_game_teams(event_id)
    if "home" not in team_info or "away" not in team_info:
        return None

    home_espn_id = team_info["home"]["team_id"]
    away_espn_id = team_info["away"]["team_id"]

    # Map to Massey indices for Colley ratings
    home_massey_idx = espn_id_to_massey_idx(mapping, home_espn_id)
    away_massey_idx = espn_id_to_massey_idx(mapping, away_espn_id)

    if home_massey_idx is None or away_massey_idx is None:
        return None

    home_colley = colley_ratings[home_massey_idx]
    away_colley = colley_ratings[away_massey_idx]

    # Determine winner
    winner = team_info.get("winner")
    if winner is None:
        # Fallback: check final score
        final_home = plays[-1].home_score
        final_away = plays[-1].away_score
        if final_home > final_away:
            home_win = 1
        elif final_away > final_home:
            home_win = 0
        else:
            return None  # Skip tied games (shouldn't happen in basketball)
    else:
        home_win = 1 if winner == "home" else 0

    # Build score timeline and sample features
    timeline = reconstruct_score_timeline(plays)
    if not timeline:
        return None

    features_df = features_from_timeline(
        timeline,
        home_colley_rating=home_colley,
        away_colley_rating=away_colley,
        sample_interval_seconds=sample_interval,
    )

    if features_df.empty:
        return None

    features_df["home_win"] = home_win
    features_df["event_id"] = event_id
    return features_df


def collect_and_build(
    teams_file: str = "data/raw/2024_Teams.txt",
    games_file: str = "data/raw/2024_Games.txt",
    mapping_file: str = "data/team_id_mapping.csv",
    output_file: str = "data/processed/training_data.parquet",
    start_date: str = "20231106",
    end_date: str = "20240409",
    event_ids_cache: str = "data/raw/event_ids.json",
) -> pd.DataFrame:
    """Full pipeline: collect game IDs, fetch play-by-play, build features, save.

    Supports resuming: cached event IDs and play-by-play JSON are reused.
    """
    # Step 1: Compute Colley ratings
    print("Computing Colley ratings...")
    teams = load_teams(teams_file)
    games = load_games(games_file)
    colley_ratings = compute_colley_ratings(games, len(teams))

    # Step 2: Load team mapping
    mapping = load_mapping(mapping_file)

    # Step 3: Collect event IDs (or load from cache)
    event_ids_path = Path(event_ids_cache)
    if event_ids_path.exists():
        with open(event_ids_path) as f:
            event_ids = json.load(f)
        print(f"Loaded {len(event_ids)} cached event IDs")
    else:
        print(f"Collecting event IDs from {start_date} to {end_date}...")
        event_ids = get_season_game_ids(
            start_date=start_date, end_date=end_date
        )
        event_ids_path.parent.mkdir(parents=True, exist_ok=True)
        with open(event_ids_path, "w") as f:
            json.dump(event_ids, f)
        print(f"Collected {len(event_ids)} event IDs")

    # Step 4: Build training data
    print("Building training dataset...")
    df = build_training_data(event_ids, colley_ratings, mapping)

    if not df.empty:
        # Save
        Path(output_file).parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(output_file, index=False)
        print(f"\nSaved training data to {output_file}")
        print(f"Shape: {df.shape}")
        print(f"Label distribution: {df['home_win'].value_counts().to_dict()}")
        print(f"NaN count: {df[FEATURE_NAMES].isna().sum().sum()}")

    return df
