"""League settings for "Ball My Children 2026-2027" (ESPN league 1965263570)."""

LEAGUE_ID = 1965263570
SEASON = 2027  # ESPN labels the 2026-27 season as 2027
LAST_SEASON = 2026  # 2025-26 season

NUM_TEAMS = 4
ROSTER_SIZE = 13
CENTER_MAX = 4

# Starting slots that need a positionally eligible player (UTIL x3 takes anyone)
REQUIRED_SLOTS = ["PG", "SG", "SF", "PF", "C", "G", "F"]
SLOT_ELIGIBILITY = {
    "PG": {"PG"},
    "SG": {"SG"},
    "SF": {"SF"},
    "PF": {"PF"},
    "C": {"C"},
    "G": {"PG", "SG"},
    "F": {"SF", "PF"},
}

# Daily lineup: 10 starters (UTIL takes anyone), 3 bench, 1 IR
STARTING_SLOTS = ["PG", "SG", "SF", "PF", "C", "G", "F", "UTIL", "UTIL", "UTIL"]
# Season game limit per starting slot (ESPN "Games Played Limits": 77 per slot in our league).
# The daily job reads the real limits from the league when it can and falls back to this.
GAMES_PER_SLOT = 77

# Points per stat, keyed by our stat column names
SCORING = {
    "FGM": 2,
    "FGA": -1,
    "FTM": 1,
    "FTA": -1,
    "3PM": 1,
    "REB": 1,
    "AST": 2,
    "STL": 4,
    "BLK": 4,
    "TO": -2,
    "PTS": 1,
}

CELTICS_ABBREV = "BOS"
