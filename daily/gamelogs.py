"""Per-game logs (ESPN's public athlete game log): minutes, fantasy points, team, opponent and score.

Everything in daily/form.py is built from these: recent minutes, points per minute, games with and
without a teammate, back-to-back rest and the points each team allows.

Regular season only. Logs are cached in data_pull/data/gamelogs/<season>/<espn_id>.json: last season's
never change, so they're fetched once; this season's are refetched once per day (ET).
"""

import json
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import pandas as pd
import requests

from data_pull.espn import DATA_DIR, ET
from data_pull.league_settings import LAST_SEASON, SCORING, SEASON

GAMELOG_URL = "https://site.web.api.espn.com/apis/common/v3/sports/basketball/nba/athletes/{pid}/gamelog"
CACHE_DIR = DATA_DIR / "gamelogs"
COLUMNS = ["espn_id", "season", "event", "date", "team_id", "opp_id", "home", "min", "fp", "team_pts", "opp_pts"]
# ESPN's game log stat names -> our scoring keys (made-attempted pairs are split below)
_SINGLE = {"totalRebounds": "REB", "assists": "AST", "steals": "STL", "blocks": "BLK", "turnovers": "TO",
           "points": "PTS"}
_PAIRS = {"fieldGoalsMade-fieldGoalsAttempted": ("FGM", "FGA"),
          "freeThrowsMade-freeThrowsAttempted": ("FTM", "FTA"),
          "threePointFieldGoalsMade-threePointFieldGoalsAttempted": ("3PM", "3PA")}


def _num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return 0.0


def parse_gamelog(raw, pid, season):
    """ESPN game log JSON -> list of regular-season game dicts (see COLUMNS)."""
    names, events = raw.get("names") or [], raw.get("events") or {}
    rows = []
    for st in raw.get("seasonTypes") or []:
        if "Regular Season" not in (st.get("displayName") or ""):
            continue
        for cat in st.get("categories") or []:
            for ev in cat.get("events") or []:
                meta = events.get(ev.get("eventId"), {})
                if not meta:
                    continue
                stats = dict(zip(names, ev.get("stats") or []))
                line = {key: _num(stats.get(name)) for name, key in _SINGLE.items()}
                for name, (made, att) in _PAIRS.items():
                    m, _, a = str(stats.get(name, "0-0")).partition("-")
                    line[made], line[att] = _num(m), _num(a)
                home = meta.get("atVs") != "@"
                home_id, away_id = int(meta["homeTeamId"]), int(meta["awayTeamId"])
                home_pts, away_pts = _num(meta.get("homeTeamScore")), _num(meta.get("awayTeamScore"))
                played_at = datetime.fromisoformat(meta["gameDate"].replace("Z", "+00:00")).astimezone(ET)
                rows.append({
                    "espn_id": pid, "season": season, "event": str(meta["id"]),
                    "date": played_at.date().isoformat(),
                    "team_id": home_id if home else away_id, "opp_id": away_id if home else home_id, "home": home,
                    "min": _num(stats.get("minutes")),
                    "fp": sum(line.get(k, 0) * v for k, v in SCORING.items()),
                    "team_pts": home_pts if home else away_pts, "opp_pts": away_pts if home else home_pts,
                })
    return rows


def _fetch_one(pid, season, today):
    path = CACHE_DIR / str(season) / f"{pid}.json"
    if path.exists():
        cached = json.loads(path.read_text())
        if season != SEASON or cached.get("fetched") == today:
            return cached["games"]
    try:
        resp = requests.get(GAMELOG_URL.format(pid=pid), params={"season": season}, timeout=30)
        if resp.status_code == 404:      # never played that season (rookie, or out all year)
            games = []
        else:
            resp.raise_for_status()
            games = parse_gamelog(resp.json(), pid, season)
    except (requests.RequestException, ValueError, KeyError):
        return None                      # skip him this run; the model falls back to season averages
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"fetched": today, "games": games}))
    return games


def fetch_logs(ids, seasons=(LAST_SEASON, SEASON), workers=8):
    """Game logs for these players and seasons, one row per game played. Also returns the ids that failed."""
    today = datetime.now(ET).date().isoformat()
    jobs = [(int(pid), s) for pid in dict.fromkeys(ids) for s in seasons]
    with ThreadPoolExecutor(workers) as ex:
        results = list(ex.map(lambda j: _fetch_one(j[0], j[1], today), jobs))
    rows, failed = [], set()
    for (pid, _), games in zip(jobs, results):
        if games is None:
            failed.add(pid)
        else:
            rows.extend(games)
    df = pd.DataFrame(rows, columns=COLUMNS)
    df["date"] = pd.to_datetime(df.date).dt.date
    # A player traded mid-game-log can show the same event twice if ESPN lists it in two categories
    return df.drop_duplicates(["espn_id", "event"]).sort_values(["espn_id", "date"]).reset_index(drop=True), failed
