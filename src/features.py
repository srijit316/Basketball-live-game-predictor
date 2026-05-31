"""Feature engineering for win probability prediction.

Computes 13 features per game snapshot from score timeline and Colley ratings.
"""

import numpy as np
import pandas as pd

FEATURE_NAMES = [
    "time_remaining_pct",
    "score_diff",
    "score_diff_normalized",
    "home_scoring_rate",
    "away_scoring_rate",
    "scoring_rate_diff",
    "home_colley_rating",
    "away_colley_rating",
    "colley_rating_diff",
    "total_points",
    "home_projected_score",
    "away_projected_score",
    "projected_score_diff",
]

TOTAL_GAME_SECONDS = 2400.0  # 40 minutes regulation


def compute_features(
    home_score: int,
    away_score: int,
    total_seconds_remaining: float,
    home_colley_rating: float = 0.5,
    away_colley_rating: float = 0.5,
) -> dict[str, float]:
    """Compute 13 features for a single game snapshot.

    Args:
        home_score: Home team's current score.
        away_score: Away team's current score.
        total_seconds_remaining: Seconds remaining in regulation.
        home_colley_rating: Home team's Colley rating.
        away_colley_rating: Away team's Colley rating.

    Returns:
        Dict mapping feature name to value.
    """
    time_remaining_pct = max(0.0, total_seconds_remaining / TOTAL_GAME_SECONDS)
    time_elapsed = TOTAL_GAME_SECONDS - total_seconds_remaining
    score_diff = home_score - away_score
    total_points = home_score + away_score

    # Normalized score diff (avoid division by zero)
    score_diff_normalized = score_diff / total_points if total_points > 0 else 0.0

    # Scoring rates (points per second, avoid div by zero at game start)
    if time_elapsed > 0:
        home_scoring_rate = home_score / time_elapsed
        away_scoring_rate = away_score / time_elapsed
    else:
        home_scoring_rate = 0.0
        away_scoring_rate = 0.0

    scoring_rate_diff = home_scoring_rate - away_scoring_rate

    # Projected final scores (linear extrapolation)
    if time_elapsed > 0:
        home_projected = home_score + home_scoring_rate * total_seconds_remaining
        away_projected = away_score + away_scoring_rate * total_seconds_remaining
    else:
        # Game hasn't started — use average college basketball score (~70)
        home_projected = 70.0
        away_projected = 70.0

    projected_score_diff = home_projected - away_projected

    return {
        "time_remaining_pct": time_remaining_pct,
        "score_diff": float(score_diff),
        "score_diff_normalized": score_diff_normalized,
        "home_scoring_rate": home_scoring_rate,
        "away_scoring_rate": away_scoring_rate,
        "scoring_rate_diff": scoring_rate_diff,
        "home_colley_rating": home_colley_rating,
        "away_colley_rating": away_colley_rating,
        "colley_rating_diff": home_colley_rating - away_colley_rating,
        "total_points": float(total_points),
        "home_projected_score": home_projected,
        "away_projected_score": away_projected,
        "projected_score_diff": projected_score_diff,
    }


def compute_features_array(
    home_score: int,
    away_score: int,
    total_seconds_remaining: float,
    home_colley_rating: float = 0.5,
    away_colley_rating: float = 0.5,
) -> np.ndarray:
    """Like compute_features but returns a numpy array in FEATURE_NAMES order."""
    feats = compute_features(
        home_score, away_score, total_seconds_remaining,
        home_colley_rating, away_colley_rating,
    )
    return np.array([feats[name] for name in FEATURE_NAMES], dtype=np.float32)


def features_from_timeline(
    timeline: list[dict],
    home_colley_rating: float = 0.5,
    away_colley_rating: float = 0.5,
    sample_interval_seconds: float = 120.0,
    exclude_overtime: bool = True,
) -> pd.DataFrame:
    """Sample features at regular intervals from a score timeline.

    Args:
        timeline: List of dicts with keys: total_seconds_remaining, home_score, away_score, period.
        home_colley_rating: Home team's Colley rating.
        away_colley_rating: Away team's Colley rating.
        sample_interval_seconds: Time between samples (default 120s = 2 minutes).
        exclude_overtime: If True, exclude OT snapshots.

    Returns:
        DataFrame with FEATURE_NAMES columns, one row per sampled time point.
    """
    if not timeline:
        return pd.DataFrame(columns=FEATURE_NAMES)

    # Filter out overtime if requested
    if exclude_overtime:
        timeline = [t for t in timeline if t.get("period", 1) <= 2]

    if not timeline:
        return pd.DataFrame(columns=FEATURE_NAMES)

    # Generate sample times: every sample_interval_seconds from game start to end
    # total_seconds_remaining goes from 2400 → 0
    sample_times = list(np.arange(TOTAL_GAME_SECONDS, -1, -sample_interval_seconds))
    if sample_times[-1] > 0:
        sample_times.append(0.0)

    rows = []
    for target_time in sample_times:
        # Find the most recent timeline entry at or before this point in the game.
        # Timeline is sorted by total_seconds_remaining descending (2385 → 0).
        # We want the last entry where the game clock is at or after target_time,
        # meaning the score had been set by that point.
        best = None
        for entry in timeline:
            if entry["total_seconds_remaining"] >= target_time:
                best = entry
            else:
                break

        if best is None:
            # No plays have happened yet at this sample time (e.g., target_time=2400
            # but first play is at 2385). Use score 0-0.
            best = {"home_score": 0, "away_score": 0, "total_seconds_remaining": target_time}

        feats = compute_features(
            best["home_score"],
            best["away_score"],
            target_time,
            home_colley_rating,
            away_colley_rating,
        )
        rows.append(feats)

    return pd.DataFrame(rows, columns=FEATURE_NAMES)
