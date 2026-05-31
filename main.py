"""Main entry point for the Basketball Live Game Predictor pipeline.

Usage:
    python main.py collect     — Collect training data from ESPN (takes hours, resumable)
    python main.py train       — Train both models on collected data
    python main.py predict     — Run predictions on today's games
    python main.py predict YYYYMMDD — Run predictions on a specific date's games
    python main.py replay EVENT_ID  — Replay a completed game with predictions
"""

import os
import sys

# Fix XGBoost segfault on macOS caused by OpenMP threading conflict
os.environ.setdefault("OMP_NUM_THREADS", "1")

from src.features import FEATURE_NAMES


def collect():
    """Step 1: Collect training data from ESPN play-by-play."""
    from src.data_loader import collect_and_build

    print("=" * 50)
    print(" Step 1: Collect Training Data")
    print("=" * 50)
    print("This fetches play-by-play for all 2023-24 season games from ESPN.")
    print("It takes a few hours but is resumable if interrupted.\n")

    collect_and_build()


def train():
    """Step 2: Train both models on the collected data."""
    import numpy as np
    import pandas as pd

    from src.models import (
        train_neural_net,
        train_xgboost,
        predict_neural_net,
        predict_xgboost,
        evaluate_model,
        save_neural_net,
        save_xgboost,
        chronological_split,
    )

    print("=" * 50)
    print(" Step 2: Train Models")
    print("=" * 50)

    df = pd.read_parquet("data/processed/training_data.parquet")
    print(f"Loaded {len(df)} rows from {df['event_id'].nunique()} games\n")

    # Split chronologically
    train_df, test_df = chronological_split(df)

    X_train = train_df[FEATURE_NAMES].values
    y_train = train_df["home_win"].values
    X_test = test_df[FEATURE_NAMES].values
    y_test = test_df["home_win"].values

    # Train neural network
    print("\n--- Training Neural Network ---")
    nn_model, scaler, history = train_neural_net(
        X_train, y_train, X_test, y_test,
        epochs=200, batch_size=512, lr=1e-3, patience=10,
    )
    nn_preds = predict_neural_net(nn_model, scaler, X_test)
    nn_metrics = evaluate_model(y_test, nn_preds, "Neural Network")

    # Train XGBoost
    print("\n--- Training XGBoost ---")
    xgb_model, importances = train_xgboost(
        X_train, y_train, X_test, y_test,
        max_depth=6, lr=0.1, n_estimators=500, early_stopping_rounds=20,
    )
    xgb_preds = predict_xgboost(xgb_model, X_test)
    xgb_metrics = evaluate_model(y_test, xgb_preds, "XGBoost")

    # Comparison
    print("\n--- Comparison ---")
    comparison = pd.DataFrame({
        "Neural Network": nn_metrics,
        "XGBoost": xgb_metrics,
    }).T
    print(comparison.round(4).to_string())

    print("\n--- XGBoost Feature Importances ---")
    for name, imp in sorted(importances.items(), key=lambda x: -x[1]):
        print(f"  {name:30} {imp:.4f}")

    # Save both models
    save_neural_net(nn_model, scaler)
    save_xgboost(xgb_model)
    print("\nModels saved to data/processed/")


def predict(date=None):
    """Step 3: Run predictions on live/completed games."""
    from src.predict import LivePredictor

    print("=" * 50)
    print(" Step 3: Predict")
    print("=" * 50)

    predictor = LivePredictor(model_type="xgboost")

    games = predictor.get_available_games(date=date)
    if not games:
        print(f"No games found for {'today' if date is None else date}.")
        return

    print(f"Found {len(games)} games:\n")
    for i, g in enumerate(games):
        result = predictor.predict_game_state(g)
        status = "LIVE" if g.status == "STATUS_IN_PROGRESS" else g.status.replace("STATUS_", "")
        print(f"  {i + 1}. [{status}] {g.away_team} @ {g.home_team}")
        print(f"     Score: {g.away_score} - {g.home_score}")
        print(f"     Home win: {result['home_win_prob']:.1%}  |  Away win: {result['away_win_prob']:.1%}")
        print()


def replay(event_id):
    """Replay a completed game and show predictions at each score change."""
    from src.predict import LivePredictor
    from src.espn_api import get_play_by_play_cached, reconstruct_score_timeline, get_game_teams
    from src.features import compute_features_array
    from src.models import predict_xgboost as pred_xgb
    from src.team_mapping import load_mapping, espn_id_to_massey_idx

    print("=" * 50)
    print(f" Replay: {event_id}")
    print("=" * 50)

    predictor = LivePredictor(model_type="xgboost")
    mapping = load_mapping("data/team_id_mapping.csv")

    plays = get_play_by_play_cached(event_id)
    timeline = reconstruct_score_timeline(plays)
    team_info = get_game_teams(event_id)

    home_name = team_info["home"]["display_name"]
    away_name = team_info["away"]["display_name"]
    print(f"{away_name} @ {home_name}\n")

    home_idx = espn_id_to_massey_idx(mapping, team_info["home"]["team_id"])
    away_idx = espn_id_to_massey_idx(mapping, team_info["away"]["team_id"])
    home_colley = predictor.colley_ratings[home_idx] if home_idx else 0.5
    away_colley = predictor.colley_ratings[away_idx] if away_idx else 0.5

    # Sample at fixed 5-minute intervals
    reg_timeline = [t for t in timeline if t["period"] <= 2]
    for target_min in range(0, 41, 5):
        target_remaining = 2400 - target_min * 60

        # Find the most recent score at or before this point
        best = None
        for entry in reg_timeline:
            if entry["total_seconds_remaining"] >= target_remaining:
                best = entry
            else:
                break
        if best is None:
            best = {"home_score": 0, "away_score": 0, "total_seconds_remaining": target_remaining}

        # At game end, use actual result instead of model prediction
        if target_remaining == 0 and best["home_score"] != best["away_score"]:
            prob = 1.0 if best["home_score"] > best["away_score"] else 0.0
        else:
            feats = compute_features_array(
                best["home_score"], best["away_score"],
                target_remaining,
                home_colley, away_colley,
            )
            prob = float(pred_xgb(predictor.model, feats.reshape(1, -1))[0])

        print(f"  {target_min:5d} min | {best['home_score']:3d} - {best['away_score']:<3d} | "
              f"Home win: {prob:.1%}")


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        return

    command = sys.argv[1]

    if command == "collect":
        collect()
    elif command == "train":
        train()
    elif command == "predict":
        date = sys.argv[2] if len(sys.argv) > 2 else None
        predict(date)
    elif command == "replay":
        if len(sys.argv) < 3:
            print("Usage: python main.py replay EVENT_ID")
            return
        replay(sys.argv[2])
    else:
        print(f"Unknown command: {command}")
        print(__doc__)


if __name__ == "__main__":
    main()
