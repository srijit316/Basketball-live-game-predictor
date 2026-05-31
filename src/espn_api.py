"""ESPN JSON API client for men's college basketball.

Replaces CBS Sports scraping with structured ESPN API calls (no auth needed).
"""

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import requests

BASE_URL = "https://site.api.espn.com/apis/site/v2/sports/basketball/mens-college-basketball"
REQUEST_DELAY = 0.5  # seconds between API calls


@dataclass
class GameState:
    """Snapshot of a game at a point in time."""
    event_id: str
    home_team: str
    away_team: str
    home_team_id: str
    away_team_id: str
    home_score: int
    away_score: int
    period: int  # 1 = 1st half, 2 = 2nd half, 3+ = OT
    clock_seconds: float  # seconds remaining in current period
    status: str  # STATUS_IN_PROGRESS, STATUS_FINAL, STATUS_SCHEDULED
    total_seconds_remaining: float  # total game seconds remaining

    @property
    def time_elapsed_seconds(self) -> float:
        """Total seconds elapsed in the game (regulation = 2400s)."""
        return 2400.0 - self.total_seconds_remaining

    @property
    def time_remaining_pct(self) -> float:
        """Fraction of regulation game remaining (1.0 = start, 0.0 = end)."""
        return max(0.0, self.total_seconds_remaining / 2400.0)

    @property
    def is_overtime(self) -> bool:
        return self.period > 2


@dataclass
class PlayByPlayEvent:
    """Single play-by-play event."""
    play_id: str
    sequence: int
    period: int
    clock_display: str
    clock_seconds: float
    home_score: int
    away_score: int
    text: str
    scoring_play: bool
    score_value: int
    play_type: str


def _parse_clock(clock_display: str) -> float:
    """Convert clock display (e.g. '18:21') to seconds."""
    parts = clock_display.split(":")
    if len(parts) == 2:
        return int(parts[0]) * 60 + float(parts[1])
    return 0.0


def _total_seconds_remaining(period: int, clock_seconds: float) -> float:
    """Compute total seconds remaining in regulation."""
    if period == 1:
        return clock_seconds + 1200.0  # current half + full 2nd half
    elif period == 2:
        return clock_seconds
    else:
        # Overtime — regulation is over
        return 0.0


def get_scoreboard(date: str | None = None, limit: int = 100) -> dict:
    """Fetch scoreboard for a given date (YYYYMMDD format).

    If date is None, returns today's games.
    """
    params = {"limit": limit}
    if date:
        params["dates"] = date
    resp = requests.get(f"{BASE_URL}/scoreboard", params=params, timeout=30)
    resp.raise_for_status()
    return resp.json()


def get_live_games(date: str | None = None) -> list[GameState]:
    """Return GameState for all games on a given date."""
    data = get_scoreboard(date)
    games = []
    for event in data.get("events", []):
        gs = _parse_event_to_game_state(event)
        if gs:
            games.append(gs)
    return games


def _parse_event_to_game_state(event: dict) -> GameState | None:
    """Parse an ESPN event dict into a GameState."""
    comp = event["competitions"][0]
    status = comp["status"]["type"]["name"]

    competitors = comp["competitors"]
    home = next((c for c in competitors if c["homeAway"] == "home"), None)
    away = next((c for c in competitors if c["homeAway"] == "away"), None)
    if not home or not away:
        return None

    period = comp["status"].get("period", 0)
    clock_display = comp["status"].get("displayClock", "0:00")
    clock_secs = _parse_clock(clock_display)

    return GameState(
        event_id=event["id"],
        home_team=home["team"]["displayName"],
        away_team=away["team"]["displayName"],
        home_team_id=home["team"]["id"],
        away_team_id=away["team"]["id"],
        home_score=int(home.get("score", 0)),
        away_score=int(away.get("score", 0)),
        period=period,
        clock_seconds=clock_secs,
        status=status,
        total_seconds_remaining=_total_seconds_remaining(period, clock_secs),
    )


def get_game_summary(event_id: str) -> dict:
    """Fetch full game summary including plays, box score, win probability."""
    url = f"{BASE_URL}/summary"
    resp = requests.get(url, params={"event": event_id}, timeout=30)
    resp.raise_for_status()
    return resp.json()


def get_play_by_play(event_id: str) -> list[PlayByPlayEvent]:
    """Fetch and parse play-by-play for a completed or in-progress game."""
    summary = get_game_summary(event_id)
    raw_plays = summary.get("plays", [])

    plays = []
    for p in raw_plays:
        clock_display = p.get("clock", {}).get("displayValue", "0:00")
        period = p.get("period", {}).get("number", 0)
        plays.append(PlayByPlayEvent(
            play_id=p.get("id", ""),
            sequence=p.get("sequenceNumber", 0),
            period=period,
            clock_display=clock_display,
            clock_seconds=_parse_clock(clock_display),
            home_score=p.get("homeScore", 0),
            away_score=p.get("awayScore", 0),
            text=p.get("text", ""),
            scoring_play=p.get("scoringPlay", False),
            score_value=p.get("scoreValue", 0),
            play_type=p.get("type", {}).get("text", ""),
        ))

    return plays


def get_play_by_play_cached(
    event_id: str, cache_dir: str = "data/raw/pbp"
) -> list[PlayByPlayEvent]:
    """Fetch play-by-play, caching raw JSON to disk.

    For completed games, reads from cache if available.
    """
    cache_path = Path(cache_dir) / f"{event_id}.json"

    if cache_path.exists():
        with open(cache_path) as f:
            summary = json.load(f)
    else:
        summary = get_game_summary(event_id)
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        with open(cache_path, "w") as f:
            json.dump(summary, f)
        time.sleep(REQUEST_DELAY)

    raw_plays = summary.get("plays", [])
    plays = []
    for p in raw_plays:
        clock_display = p.get("clock", {}).get("displayValue", "0:00")
        period = p.get("period", {}).get("number", 0)
        plays.append(PlayByPlayEvent(
            play_id=p.get("id", ""),
            sequence=p.get("sequenceNumber", 0),
            period=period,
            clock_display=clock_display,
            clock_seconds=_parse_clock(clock_display),
            home_score=p.get("homeScore", 0),
            away_score=p.get("awayScore", 0),
            text=p.get("text", ""),
            scoring_play=p.get("scoringPlay", False),
            score_value=p.get("scoreValue", 0),
            play_type=p.get("type", {}).get("text", ""),
        ))

    return plays


def get_season_game_ids(
    season: int = 2025,
    start_date: str = "20241101",
    end_date: str = "20250410",
) -> list[str]:
    """Collect event IDs for all completed games in a date range.

    Iterates day-by-day through the range. Uses 0.5s delay between requests.
    """
    from datetime import datetime, timedelta

    start = datetime.strptime(start_date, "%Y%m%d")
    end = datetime.strptime(end_date, "%Y%m%d")
    event_ids = []

    current = start
    while current <= end:
        date_str = current.strftime("%Y%m%d")
        try:
            data = get_scoreboard(date_str)
            for event in data.get("events", []):
                comp = event["competitions"][0]
                status = comp["status"]["type"]["name"]
                if status == "STATUS_FINAL":
                    event_ids.append(event["id"])
        except requests.RequestException:
            pass  # skip failed dates
        current += timedelta(days=1)
        time.sleep(REQUEST_DELAY)

    return event_ids


def get_espn_teams() -> list[dict]:
    """Fetch all ESPN team IDs and names."""
    url = f"{BASE_URL}/teams"
    resp = requests.get(url, params={"limit": 400}, timeout=30)
    resp.raise_for_status()
    data = resp.json()
    teams_raw = data.get("sports", [{}])[0].get("leagues", [{}])[0].get("teams", [])
    return [
        {
            "espn_id": t["team"]["id"],
            "display_name": t["team"]["displayName"],
            "abbreviation": t["team"]["abbreviation"],
            "short_name": t["team"].get("shortDisplayName", ""),
        }
        for t in teams_raw
    ]


def reconstruct_score_timeline(plays: list[PlayByPlayEvent]) -> list[dict]:
    """Build a time-ordered score timeline from play-by-play events.

    Returns list of dicts with keys: period, clock_seconds, total_seconds_remaining,
    home_score, away_score.
    Only includes plays where score changes or at period boundaries.
    """
    timeline = []
    prev_home, prev_away = 0, 0

    for play in plays:
        total_remaining = _total_seconds_remaining(play.period, play.clock_seconds)
        if play.home_score != prev_home or play.away_score != prev_away or not timeline:
            timeline.append({
                "period": play.period,
                "clock_seconds": play.clock_seconds,
                "total_seconds_remaining": total_remaining,
                "home_score": play.home_score,
                "away_score": play.away_score,
            })
            prev_home = play.home_score
            prev_away = play.away_score

    return timeline


def get_game_teams(event_id: str) -> dict:
    """Get team info for a specific game from the cached summary or API."""
    cache_path = Path("data/raw/pbp") / f"{event_id}.json"
    if cache_path.exists():
        with open(cache_path) as f:
            summary = json.load(f)
    else:
        summary = get_game_summary(event_id)

    header = summary.get("header", {})
    comps = header.get("competitions", [{}])
    if not comps:
        return {}

    competitors = comps[0].get("competitors", [])
    result = {}
    for c in competitors:
        ha = c.get("homeAway", "")
        result[ha] = {
            "team_id": c.get("id", ""),
            "display_name": c.get("team", {}).get("displayName", ""),
            "abbreviation": c.get("team", {}).get("abbreviation", ""),
        }

    # Determine winner
    for c in competitors:
        if c.get("winner", False):
            result["winner"] = c.get("homeAway", "")
            break

    return result
