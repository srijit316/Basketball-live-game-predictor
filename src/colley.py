"""Colley rating computation for college basketball teams.

Extracts the Colley matrix method from probableColley.ipynb into reusable functions.
"""

import numpy as np
import pandas as pd
import scipy.stats
from math import ceil
from pathlib import Path


def load_teams(filepath: str) -> pd.DataFrame:
    """Load team names from Massey-format CSV (no header, columns: id, name)."""
    teams = pd.read_csv(filepath, header=None, names=["team_id", "team_name"])
    teams["team_name"] = teams["team_name"].str.strip()
    teams.head(5)  # For debugging: check the first few rows
    return teams


def load_games(filepath: str) -> pd.DataFrame:
    """Load game results from Massey-format CSV.

    Columns: day_number, date, team1_id, team1_loc, team1_score,
             team2_id, team2_loc, team2_score.
    """
    games = pd.read_csv(
        filepath,
        header=None,
        names=[
            "day_number", "date",
            "team1_id", "team1_loc", "team1_score",
            "team2_id", "team2_loc", "team2_score",
        ],
    )

    games.head(5)  # For debugging: check the first few rows
    return games


def compute_colley_ratings(
    games: pd.DataFrame,
    num_teams: int,
    weight_home_win: float = 1.0,
    weight_away_win: float = 1.5,
    weight_neutral_win: float = 1.25,
    segment_weights: list[float] | None = None,
    use_weighting: bool = True,
) -> np.ndarray:
    """Compute weighted Colley ratings.

    Args:
        games: DataFrame with Massey game format.
        num_teams: Total number of teams.
        weight_home_win: Weight for home wins.
        weight_away_win: Weight for away wins.
        weight_neutral_win: Weight for neutral-site wins.
        segment_weights: Season quarter weights (default [0.25, 0.5, 0.75, 1.0]).
        use_weighting: Whether to apply time/location weighting.

    Returns:
        Array of Colley ratings (length num_teams).
    """
    if segment_weights is None:
        segment_weights = [0.25, 0.5, 0.75, 1.0]

    colley_matrix = 2 * np.diag(np.ones(num_teams))
    b = np.ones(num_teams)

    day_before_season = games.iloc[0]["day_number"] - 1
    last_day_of_season = games.iloc[-1]["day_number"]
    season_length = last_day_of_season - day_before_season

    num_segments = len(segment_weights)

    for i in range(len(games)):
        team1_id = int(games.iloc[i]["team1_id"]) - 1  # 0-indexed
        team1_score = games.iloc[i]["team1_score"]
        team1_loc = games.iloc[i]["team1_loc"]

        team2_id = int(games.iloc[i]["team2_id"]) - 1
        team2_score = games.iloc[i]["team2_score"]
        team2_loc = games.iloc[i]["team2_loc"]

        current_day = games.iloc[i]["day_number"]

        # Compute time weight
        if use_weighting:
            weight_index = ceil(
                num_segments * ((current_day - day_before_season) / season_length)
            ) - 1
            time_weight = segment_weights[weight_index]
        else:
            time_weight = 1.0

        # Determine winner's location for game weight
        if team1_score > team2_score:
            winner_loc = team1_loc
        else:
            winner_loc = team2_loc

        if winner_loc == 1:
            game_weight = weight_home_win * time_weight
        elif winner_loc == -1:
            game_weight = weight_away_win * time_weight
        else:
            game_weight = weight_neutral_win * time_weight

        # Update Colley matrix
        colley_matrix[team1_id, team2_id] -= game_weight
        colley_matrix[team2_id, team1_id] -= game_weight
        colley_matrix[team1_id, team1_id] += game_weight
        colley_matrix[team2_id, team2_id] += game_weight

        # Update RHS vector
        if team1_score > team2_score:
            b[team1_id] += 0.5 * game_weight
            b[team2_id] -= 0.5 * game_weight
        elif team1_score < team2_score:
            b[team1_id] -= 0.5 * game_weight
            b[team2_id] += 0.5 * game_weight
        # Ties: no change to b

    ratings = np.linalg.solve(colley_matrix, b)
    return ratings


def get_rankings(ratings: np.ndarray, teams: pd.DataFrame, k: int = 20) -> pd.DataFrame:
    """Return top-k teams sorted by Colley rating."""
    sorted_indices = np.argsort(-ratings)
    n = k if k > 0 else len(ratings)
    rows = []
    for rank, idx in enumerate(sorted_indices[:n], start=1):
        rows.append({
            "rank": rank,
            "team_name": teams.iloc[idx]["team_name"],
            "rating": ratings[idx],
            "team_idx": idx,
        })
    return pd.DataFrame(rows)


def colley_win_probability(ratings: np.ndarray, team1_idx: int, team2_idx: int) -> float:
    """Compute win probability for team1 over team2 using z-score difference.

    Returns probability in [0, 1] that team1 beats team2.
    """
    std_dev = np.std(ratings)
    mean_rating = np.mean(ratings)
    z_scores = (ratings - mean_rating) / std_dev

    z_diff = z_scores[team1_idx] - z_scores[team2_idx]
    win_prob = 0.5 + scipy.stats.norm.cdf(z_diff) - scipy.stats.norm.cdf(-z_diff)
    return float(win_prob)


def build_colley_rating_dict(
    ratings: np.ndarray, teams: pd.DataFrame
) -> dict[str, float]:
    """Return {team_name: rating} dict for all teams."""
    return {
        teams.iloc[i]["team_name"]: ratings[i]
        for i in range(len(teams))
    }


def compute_and_save(
    teams_file: str,
    games_file: str,
    output_csv: str,
    **kwargs,
) -> tuple[np.ndarray, pd.DataFrame]:
    """Convenience: compute ratings and save to CSV.

    Returns (ratings_array, teams_dataframe).
    """
    teams = load_teams(teams_file)
    games = load_games(games_file)
    ratings = compute_colley_ratings(games, len(teams), **kwargs)

    rankings = get_rankings(ratings, teams, k=0)
    rankings.to_csv(output_csv, index=False)

    return ratings, teams
