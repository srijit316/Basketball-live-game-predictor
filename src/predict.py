"""Live prediction orchestrator.

Loads pre-computed Colley ratings + trained model + team mapping,
fetches live game state from ESPN API, computes features, runs inference.
"""

import time

import numpy as np
import pandas as pd

from src.colley import load_teams, load_games, compute_colley_ratings
from src.espn_api import get_live_games, get_game_summary, GameState, _parse_clock, _total_seconds_remaining
from src.features import compute_features_array, FEATURE_NAMES
from src.models import (
    load_neural_net,
    load_xgboost,
    predict_neural_net,
    predict_xgboost,
)
from src.team_mapping import load_mapping, espn_id_to_massey_idx


class LivePredictor:
    """Orchestrates live win probability predictions."""

    def __init__(
        self,
        model_type: str = "xgboost",
        model_path: str | None = None,
        teams_file: str = "data/raw/2024_Teams.txt",
        games_file: str = "data/raw/2024_Games.txt",
        mapping_file: str = "data/team_id_mapping.csv",
    ):
        """Initialize predictor with model and data.

        Args:
            model_type: 'xgboost' or 'neural_net'.
            model_path: Path to saved model file. Defaults based on model_type.
            teams_file: Path to Massey teams file.
            games_file: Path to Massey games file.
            mapping_file: Path to team ID mapping CSV.
        """
        self.model_type = model_type

        # Load Colley ratings
        teams = load_teams(teams_file)
        games = load_games(games_file)
        self.colley_ratings = compute_colley_ratings(games, len(teams))
        self.teams = teams

        # Load team mapping
        self.mapping = load_mapping(mapping_file)

        # Load model
        if model_type == "xgboost":
            path = model_path or "data/processed/xgboost_model.json"
            self.model = load_xgboost(path)
            self.scaler = None
        elif model_type == "neural_net":
            path = model_path or "data/processed/neural_net.pt"
            self.model, self.scaler = load_neural_net(path)
        else:
            raise ValueError(f"Unknown model_type: {model_type}")

    def predict_game_state(self, game_state: GameState) -> dict:
        """Compute win probability for a live game state.

        Returns dict with home_win_prob, away_win_prob, and game info.
        """
        # Look up Colley ratings
        home_massey = espn_id_to_massey_idx(self.mapping, game_state.home_team_id)
        away_massey = espn_id_to_massey_idx(self.mapping, game_state.away_team_id)

        home_colley = self.colley_ratings[home_massey] if home_massey is not None else 0.5
        away_colley = self.colley_ratings[away_massey] if away_massey is not None else 0.5

        # Compute features
        features = compute_features_array(
            home_score=game_state.home_score,
            away_score=game_state.away_score,
            total_seconds_remaining=game_state.total_seconds_remaining,
            home_colley_rating=home_colley,
            away_colley_rating=away_colley,
        )
        X = features.reshape(1, -1)

        # Run inference
        if self.model_type == "xgboost":
            home_win_prob = float(predict_xgboost(self.model, X)[0])
        else:
            home_win_prob = float(predict_neural_net(self.model, self.scaler, X)[0])

        return {
            "home_team": game_state.home_team,
            "away_team": game_state.away_team,
            "home_score": game_state.home_score,
            "away_score": game_state.away_score,
            "period": game_state.period,
            "clock": f"{int(game_state.clock_seconds // 60)}:{int(game_state.clock_seconds % 60):02d}",
            "time_remaining_pct": game_state.time_remaining_pct,
            "home_win_prob": home_win_prob,
            "away_win_prob": 1.0 - home_win_prob,
            "home_colley_rating": home_colley,
            "away_colley_rating": away_colley,
        }

    def predict_from_scores(
        self,
        home_score: int,
        away_score: int,
        total_seconds_remaining: float,
        home_team_name: str | None = None,
        away_team_name: str | None = None,
    ) -> dict:
        """Predict from manual score input (for testing or replays).

        team names should be Massey format (e.g., 'Duke', 'North_Carolina').
        """
        home_colley = 0.5
        away_colley = 0.5

        if home_team_name:
            match = self.teams[self.teams["team_name"] == home_team_name]
            if not match.empty:
                home_colley = self.colley_ratings[match.index[0]]

        if away_team_name:
            match = self.teams[self.teams["team_name"] == away_team_name]
            if not match.empty:
                away_colley = self.colley_ratings[match.index[0]]

        features = compute_features_array(
            home_score, away_score, total_seconds_remaining,
            home_colley, away_colley,
        )
        X = features.reshape(1, -1)

        if self.model_type == "xgboost":
            home_win_prob = float(predict_xgboost(self.model, X)[0])
        else:
            home_win_prob = float(predict_neural_net(self.model, self.scaler, X)[0])

        return {
            "home_score": home_score,
            "away_score": away_score,
            "time_remaining_pct": max(0.0, total_seconds_remaining / 2400.0),
            "home_win_prob": home_win_prob,
            "away_win_prob": 1.0 - home_win_prob,
        }

    def get_available_games(self, date: str | None = None) -> list[GameState]:
        """List available games from ESPN for a given date."""
        return get_live_games(date)

    def monitor_game(
        self,
        event_id: str | None = None,
        game_state: GameState | None = None,
        poll_interval: int = 30,
        max_updates: int = 200,
    ):
        """Poll ESPN and print updating predictions.

        Either provide an event_id (will fetch state each poll) or a
        static game_state (prints once).
        """
        if game_state and not event_id:
            result = self.predict_game_state(game_state)
            _print_prediction(result)
            return

        for i in range(max_updates):
            try:
                games = get_live_games()
                target = None
                for g in games:
                    if g.event_id == event_id:
                        target = g
                        break

                if target is None:
                    print(f"Game {event_id} not found on today's scoreboard.")
                    break

                result = self.predict_game_state(target)
                _print_prediction(result, update_num=i + 1)

                if target.status == "STATUS_FINAL":
                    print("\nGame is final.")
                    break

                time.sleep(poll_interval)

            except KeyboardInterrupt:
                print("\nStopped monitoring.")
                break
            except Exception as e:
                print(f"Error: {e}")
                time.sleep(poll_interval)


def _print_prediction(result: dict, update_num: int | None = None):
    """Pretty-print a prediction result."""
    header = f"Update #{update_num}" if update_num else "Prediction"
    print(f"\n{'=' * 50}")
    print(f" {header}")
    print(f"{'=' * 50}")
    print(f" {result.get('away_team', 'Away'):>25} @ {result.get('home_team', 'Home')}")
    print(f" {'Score:':>25}   {result['away_score']} - {result['home_score']}")
    if "clock" in result:
        period_names = {1: "1st Half", 2: "2nd Half"}
        period = result.get("period", 0)
        period_str = period_names.get(period, f"OT{period - 2}" if period > 2 else "")
        print(f" {'Clock:':>25}   {result['clock']} ({period_str})")
    print(f" {'Home Win Prob:':>25}   {result['home_win_prob']:.1%}")
    print(f" {'Away Win Prob:':>25}   {result['away_win_prob']:.1%}")
    print(f"{'=' * 50}")
