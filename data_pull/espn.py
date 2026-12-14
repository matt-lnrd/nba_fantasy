"""Pull player projections and stats from ESPN's public fantasy basketball API.

ESPN's league-defaults endpoint needs no login and returns, for each player:
  - 102027: ESPN's projected 2026-27 season (statSourceId=1)
  - 002026: actual 2025-26 season (last year)
  - 002027: actual 2026-27 season to date
  - 012027 / 022027 / 032027: last 7 / 15 / 30 days of 2026-27
Raw JSON is cached in data_pull/data/ so the notebook can re-run offline.

Our private league (rosters, teams, game limits) needs the espn_s2 + SWID login cookies; see fetch_league.

Also from ESPN's public site API (no login): the NBA injury report (status, expected return date, latest
note) and each player's fantasy news feed.
"""

import json
import re
import warnings
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

warnings.filterwarnings("ignore", message="urllib3 v2")  # macOS LibreSSL noise

import pandas as pd
import requests

from data_pull.league_settings import LAST_SEASON, LEAGUE_ID, SCORING, SEASON

BASE_URL = "https://lm-api-reads.fantasy.espn.com/apis/v3/games/fba/seasons/{season}"
DATA_DIR = Path(__file__).resolve().parent / "data"

# ESPN stat ids -> our names
STAT_IDS = {
    "0": "PTS",
    "1": "BLK",
    "2": "STL",
    "3": "AST",
    "6": "REB",
    "11": "TO",
    "13": "FGM",
    "14": "FGA",
    "15": "FTM",
    "16": "FTA",
    "17": "3PM",
    "18": "3PA",
    "40": "MIN",
    "42": "GP",
}

POSITION_IDS = {1: "PG", 2: "SG", 3: "SF", 4: "PF", 5: "C"}
# eligibleSlots ids for the five base positions
SLOT_IDS = {0: "PG", 1: "SG", 2: "SF", 3: "PF", 4: "C"}


LEAGUE_URL = BASE_URL + "/segments/0/leagues/{league_id}"
INJURY_URL = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/injuries"
NEWS_URL = "https://site.api.espn.com/apis/fantasy/v2/games/fba/news/players"

# Lineup slot ids used in league rosters/settings
LINEUP_SLOTS = {0: "PG", 1: "SG", 2: "SF", 3: "PF", 4: "C", 5: "G", 6: "F", 11: "UTIL", 12: "BE", 13: "IR"}
ET = ZoneInfo("America/New_York")


def _get(url, headers=None, params=None, cookies=None):
    resp = requests.get(url, headers=headers, params=params, cookies=cookies, timeout=60)
    resp.raise_for_status()
    return resp.json()


def fetch_pro_teams(season=SEASON):
    """Return {espn_team_id: abbreviation}, with ESPN abbreviations normalized."""
    data = _get(BASE_URL.format(season=season) + "?view=proTeamSchedules_wl")
    fixes = {"NY": "NYK", "SA": "SAS", "UTAH": "UTA", "WSH": "WAS", "NO": "NOP", "GS": "GSW"}
    return {t["id"]: fixes.get(t["abbrev"], t["abbrev"]) for t in data["settings"]["proTeams"]}


def fetch_schedule(season=SEASON):
    """Every NBA game of the season, one row per team per game.

    Columns: period (ESPN scoring period = one day), date (ET), start (ET datetime), team, opp, home.
    """
    data = _get(BASE_URL.format(season=season) + "?view=proTeamSchedules_wl")
    abbrev = fetch_pro_teams(season)
    rows = []
    for t in data["settings"]["proTeams"]:
        for games in (t.get("proGamesByScoringPeriod") or {}).values():
            for g in games:
                home = g["homeProTeamId"] == t["id"]
                start = datetime.fromtimestamp(g["date"] / 1000, ET)
                rows.append({
                    "period": g["scoringPeriodId"],
                    "date": start.date(),
                    "start": start,
                    "team": abbrev[t["id"]],
                    "opp": abbrev[g["awayProTeamId"] if home else g["homeProTeamId"]],
                    "home": home,
                })
    return pd.DataFrame(rows).sort_values(["period", "start", "team"]).reset_index(drop=True)


def fetch_current_period(season=SEASON):
    """ESPN's current scoring period (one per day; period 1 = opening night)."""
    return _get(BASE_URL.format(season=season))["currentScoringPeriod"]["id"]


def fetch_league(espn_s2, swid, season=SEASON, league_id=LEAGUE_ID):
    """Raw JSON for our private league: teams, members, rosters and settings."""
    return _get(LEAGUE_URL.format(season=season, league_id=league_id),
                params=[("view", "mTeam"), ("view", "mRoster"), ("view", "mSettings")],
                cookies=_cookies(espn_s2, swid))


def _cookies(espn_s2, swid):
    return {"espn_s2": espn_s2, "SWID": swid}


def fetch_lineup_day(espn_s2, swid, period, season=SEASON, league_id=LEAGUE_ID):
    """Every team's lineup for one past scoring period, with each player's stats for that day."""
    return _get(LEAGUE_URL.format(season=season, league_id=league_id),
                params=[("view", "mRoster"), ("scoringPeriodId", str(period))], cookies=_cookies(espn_s2, swid))


def fetch_waiver_ids(espn_s2, swid, season=SEASON, league_id=LEAGUE_ID):
    """Ids of players currently on waivers (recently dropped: claim them, they clear in ~24h)."""
    flt = {"players": {"filterStatus": {"value": ["WAIVERS"]}, "limit": 50,
                       "sortPercOwned": {"sortPriority": 1, "sortAsc": False}}}
    data = _get(LEAGUE_URL.format(season=season, league_id=league_id), params=[("view", "kona_player_info")],
                headers={"X-Fantasy-Filter": json.dumps(flt)}, cookies=_cookies(espn_s2, swid))
    return {p["id"] for p in data.get("players", [])}


def fetch_injury_report():
    """ESPN's NBA injury report: one row per injured player.

    Columns: espn_id, name, report_status (Out / Day-To-Day / ...), report_date, return_date (date or
    None), injury (e.g. "Ankle - Fracture"), note. The athlete id only appears in his profile link,
    and it's the same id the fantasy API uses.
    """
    rows = []
    for team in _get(INJURY_URL).get("injuries", []):
        for i in team.get("injuries", []):
            a = i.get("athlete") or {}
            link = next((l.get("href", "") for l in a.get("links", [])), "")
            m = re.search(r"/id/(\d+)", link)
            d = i.get("details") or {}
            ret = d.get("returnDate")
            rows.append({
                "espn_id": int(m.group(1)) if m else None,
                "name": a.get("displayName", ""),
                "report_status": i.get("status", ""),
                "report_date": datetime.fromisoformat(i["date"].replace("Z", "+00:00")).astimezone(ET)
                               if i.get("date") else None,
                "return_date": date.fromisoformat(ret) if ret else None,
                "injury": " - ".join(x for x in (d.get("type"), d.get("detail")) if x and x != "Not Specified"),
                "note": i.get("shortComment", ""),
            })
    return pd.DataFrame(rows, columns=["espn_id", "name", "report_status", "report_date", "return_date",
                                       "injury", "note"])


def fetch_player_news(ids, per_player=3):
    """{espn_id: [{headline, story, published (ET datetime)}, ...]} newest first, from ESPN's fantasy news.

    Only the Rotowire player blurbs ("X (ankle) ruled out ..."): the feed also carries videos and
    articles that just mention the player.
    """
    def one(pid):
        try:
            feed = _get(NEWS_URL, params={"limit": per_player * 4, "playerId": pid}).get("feed", [])
        except requests.RequestException:
            return pid, []
        return pid, [{"headline": a.get("headline", ""), "story": a.get("story", ""),
                      "published": datetime.fromisoformat(a["published"].replace("Z", "+00:00")).astimezone(ET)}
                     for a in feed if a.get("published") and a.get("type") == "Rotowire"][:per_player]
    with ThreadPoolExecutor(8) as ex:
        return dict(ex.map(one, list(dict.fromkeys(ids))))


def parse_league_teams(league, swid):
    """One row per fantasy team: id, name, abbrev, owner, is_mine (owned by the SWID we logged in with),
    points so far and starts used (ESPN's games-played total for the team's starting slots)."""
    members = {m["id"]: m.get("displayName") or f"{m.get('firstName', '')} {m.get('lastName', '')}".strip()
               for m in league.get("members", [])}
    rows = []
    for t in league["teams"]:
        owners = t.get("owners") or [t.get("primaryOwner")]
        name = t.get("name") or f"{t.get('location', '')} {t.get('nickname', '')}".strip()
        rows.append({
            "team_id": t["id"],
            "team_name": name or t.get("abbrev", f"Team {t['id']}"),
            "abbrev": t.get("abbrev", ""),
            "owner": members.get(owners[0], ""),
            "is_mine": swid.upper() in {str(o).upper() for o in owners},
            "points": t.get("points", 0.0),
            "starts_used": (t.get("valuesByStat") or {}).get("42", 0.0),
        })
    return pd.DataFrame(rows)


def parse_league_rosters(league):
    """One row per rostered player: team_id, espn_id, slot (PG/.../UTIL/BE/IR)."""
    rows = []
    for t in league["teams"]:
        for e in (t.get("roster") or {}).get("entries", []):
            rows.append({"team_id": t["id"], "espn_id": e["playerId"],
                         "slot": LINEUP_SLOTS.get(e.get("lineupSlotId"), "BE")})
    return pd.DataFrame(rows)


def parse_games_cap(league, games_per_season=82):
    """Total starter games allowed per team for the season, from the league's game limits.

    ESPN stores one limit per slot type (statId 42 = games played). A limit of 82 or less is per
    slot (e.g. 82 for each UTIL); anything larger already covers every slot of that type.
    Returns None if the league doesn't expose limits.
    """
    roster = (league.get("settings") or {}).get("rosterSettings") or {}
    counts = roster.get("lineupSlotCounts") or {}
    limits = roster.get("lineupSlotStatLimits") or {}
    if not limits:
        return None
    total = 0
    for slot_id, n in counts.items():
        if int(slot_id) in (12, 13) or not n:  # bench / IR
            continue
        lim = (limits.get(str(slot_id)) or {}).get("limitValue") or games_per_season
        total += lim * n if lim <= games_per_season else lim
    return total


def fetch_players_raw(season=SEASON, limit=1000):
    """Fetch raw player JSON (projections + last season + season to date)."""
    stat_keys = [f"10{season}", f"00{season - 1}", f"00{season}", f"01{season}", f"02{season}", f"03{season}"]
    flt = {
        "players": {
            "limit": limit,
            "sortPercOwned": {"sortPriority": 1, "sortAsc": False},
            "filterStatsForTopScoringPeriodIds": {"value": 2, "additionalValue": stat_keys},
        }
    }
    url = BASE_URL.format(season=season) + "/segments/0/leaguedefaults/3?view=kona_player_info"
    return _get(url, headers={"X-Fantasy-Filter": json.dumps(flt)})["players"]


def save_raw(players, teams, data_dir=DATA_DIR):
    data_dir.mkdir(parents=True, exist_ok=True)
    payload = {"pulled_at": datetime.now().isoformat(timespec="seconds"), "players": players, "teams": teams}
    path = data_dir / "espn_players_raw.json"
    path.write_text(json.dumps(payload))
    return path


def load_raw(data_dir=DATA_DIR):
    payload = json.loads((data_dir / "espn_players_raw.json").read_text())
    payload["teams"] = {int(k): v for k, v in payload["teams"].items()}
    return payload


def _season_line(stats_list, season, source, split=0):
    """Find a split (0 = full season, 1/2/3 = last 7/15/30 days) for a season/source; return per-game stats."""
    for s in stats_list:
        if s["seasonId"] == season and s["statSourceId"] == source and s["statSplitTypeId"] == split:
            avg = s.get("averageStats") or {}
            totals = s.get("stats") or {}
            line = {name: avg.get(sid) for sid, name in STAT_IDS.items() if sid != "42"}
            line["GP"] = totals.get("42", 0) or 0
            return line
    return None


def fantasy_points(line, scoring=SCORING):
    """League fantasy points for a per-game stat line."""
    if not line:
        return None
    return sum((line.get(stat) or 0) * pts for stat, pts in scoring.items())


def parse_players(players, teams, season=SEASON, last_season=LAST_SEASON):
    """Turn raw ESPN JSON into one row per player with per-game lines for each split."""
    rows = []
    for p in players:
        info = p["player"]
        stats = info.get("stats", [])
        proj = _season_line(stats, season, 1)
        last = _season_line(stats, last_season, 0)
        cur = _season_line(stats, season, 0)
        l7, l15, l30 = (_season_line(stats, season, 0, split) for split in (1, 2, 3))
        if proj is None and last is None and cur is None:
            continue
        ownership = info.get("ownership") or {}
        positions = [SLOT_IDS[s] for s in info.get("eligibleSlots", []) if s in SLOT_IDS]
        row = {
            "espn_id": info["id"],
            "name": info["fullName"],
            "team": teams.get(info.get("proTeamId"), "FA"),
            "pos": POSITION_IDS.get(info.get("defaultPositionId"), "?"),
            "eligible": "/".join(positions),
            "injury": info.get("injuryStatus", "ACTIVE"),
            "espn_adp": ownership.get("averageDraftPosition"),
            "espn_rank": (info.get("draftRanksByRankType") or {}).get("STANDARD", {}).get("rank"),
            "pct_owned": ownership.get("percentOwned"),
            "own_change": ownership.get("percentChange"),   # ESPN's recent change in % rostered (points)
        }
        for prefix, line in (("proj", proj), ("last", last), ("cur", cur), ("l7", l7), ("l15", l15), ("l30", l30)):
            line = line or {}
            row[f"{prefix}_gp"] = line.get("GP", 0)
            row[f"{prefix}_min"] = line.get("MIN")
            row[f"{prefix}_fppg"] = fantasy_points(line) if line.get("GP") else None
            for stat in ("PTS", "REB", "AST", "STL", "BLK", "3PM", "TO"):
                row[f"{prefix}_{stat}"] = line.get(stat)
        rows.append(row)
    return pd.DataFrame(rows)


def pull_and_store(season=SEASON, data_dir=DATA_DIR):
    """Fetch fresh data from ESPN, cache raw JSON, and write a tidy CSV. Returns the DataFrame."""
    teams = fetch_pro_teams(season)
    players = fetch_players_raw(season)
    save_raw(players, teams, data_dir)
    df = parse_players(players, teams, season)
    df.to_csv(data_dir / "players.csv", index=False)
    return df


def load_players(refresh=False, data_dir=DATA_DIR):
    """Load parsed players, pulling from ESPN if requested or if no cache exists."""
    if refresh or not (data_dir / "espn_players_raw.json").exists():
        return pull_and_store(data_dir=data_dir)
    payload = load_raw(data_dir)
    return parse_players(payload["players"], payload["teams"])
