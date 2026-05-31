# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

A live win probability model for men's college basketball. Uses ML models (neural network + XGBoost) trained on ESPN play-by-play data, with Colley ratings as input features. Replaces the earlier manual Monte Carlo + hardcoded blending approach.

## Architecture

### Python modules (`src/`)

- **`colley.py`** — Computes weighted Colley ratings from Massey season data. Key functions: `load_teams()`, `load_games()`, `compute_colley_ratings()`, `colley_win_probability()`.
- **`espn_api.py`** — ESPN JSON API client (no auth needed). Fetches scoreboard, play-by-play, game summaries. Caches play-by-play JSON to `data/raw/pbp/`.
- **`team_mapping.py`** — Maps ESPN team IDs to Massey team indices using fuzzy matching + manual overrides. Generates `data/team_id_mapping.csv`.
- **`features.py`** — Computes 13 features per game snapshot (time remaining, score diff, scoring rates, Colley ratings, projections).
- **`data_loader.py`** — Builds training dataset from ESPN historical play-by-play. Samples snapshots every 2 min per game. Output: `data/processed/training_data.parquet`.
- **`models.py`** — Neural net (PyTorch) + XGBoost definitions, training, evaluation, save/load.
- **`predict.py`** — `LivePredictor` class: loads model + ratings, fetches live state, returns win probabilities.

### Notebooks (`notebooks/`)

1. **`01_exploration.ipynb`** — Data exploration, feature distributions, correlation matrix.
2. **`02_model_training.ipynb`** — Train both models, compare metrics, calibration curves, save best model.
3. **`03_live_prediction.ipynb`** — Demo: live predictions, game replay with win probability chart.

### Data flow

```
data/raw/2024_Teams.txt + 2024_Games.txt
        │
        ▼
  src/colley.py  ──→  Colley ratings (features for ML)
        │
        ├──→  src/team_mapping.py  ──→  data/team_id_mapping.csv
        │
        ▼
  src/espn_api.py  ──→  Play-by-play JSON (cached)
        │
        ▼
  src/data_loader.py  ──→  data/processed/training_data.parquet
        │
        ▼
  src/models.py  ──→  Trained model (XGBoost or neural net)
        │
        ▼
  src/predict.py  ──→  Live win probability
```

## Data Files

- **`data/raw/2024_Teams.txt`** — CSV, no header. Columns: `team_id, team_name`. 362 teams. Source: Massey Ratings.
- **`data/raw/2024_Games.txt`** — CSV, no header. Columns: `day_number, date, team1_id, team1_loc, team1_score, team2_id, team2_loc, team2_score`. Location codes: `1`=home, `-1`=away, `0`=neutral.
- **`data/team_id_mapping.csv`** — ESPN ↔ Massey team ID mapping (auto-generated).
- **`data/processed/training_data.parquet`** — Training dataset (~100K rows, 13 features + label).

## Key Dependencies

`numpy`, `pandas`, `scipy`, `matplotlib`, `requests`, `torch`, `xgboost`, `scikit-learn`, `pyarrow`

## Colley Weighting Parameters

- Home win weight: 1.0, Away win weight: 1.5, Neutral win weight: 1.25
- Season quarter weights: [0.25, 0.5, 0.75, 1.0]

## 13 ML Features

`time_remaining_pct`, `score_diff`, `score_diff_normalized`, `home_scoring_rate`, `away_scoring_rate`, `scoring_rate_diff`, `home_colley_rating`, `away_colley_rating`, `colley_rating_diff`, `total_points`, `home_projected_score`, `away_projected_score`, `projected_score_diff`

## Running

```bash
# Setup
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Build team mapping (one-time, requires internet)
python -c "from src.team_mapping import build_and_save_mapping; build_and_save_mapping()"

# Collect training data (takes hours, uses ESPN API with 0.5s delay)
python -c "from src.data_loader import collect_and_build; collect_and_build()"

# Train models and run live predictions via notebooks
jupyter notebook notebooks/02_model_training.ipynb
jupyter notebook notebooks/03_live_prediction.ipynb
```

## Legacy Files

- **`probableColley.ipynb`** — Original Colley notebook (logic extracted to `src/colley.py`).
- **`game_simulator.ipynb`** — Original Monte Carlo simulator (replaced by ML models).
