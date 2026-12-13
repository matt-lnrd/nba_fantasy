"""Season audit: rebuild every team's daily lineups from ESPN to see where points were left behind.

Each completed day is fetched once and cached as compact JSON in data_pull/data/lineups/ (past days
don't change), so a daily run only pulls the days since the last run.
"""

import json
from concurrent.futures import ThreadPoolExecutor

from data_pull import espn
from daily.lineup import assign_lineup

CACHE_DIR = espn.DATA_DIR / "lineups"
RECENT_DAYS = 7
BACKTEST_DAYS = 14


def _compact(raw, period):
    teams = {}
    for t in raw["teams"]:
        entries = []
        for e in (t.get("roster") or {}).get("entries", []):
            pl = e["playerPoolEntry"]["player"]
            g = [x for x in pl.get("stats", []) if x.get("scoringPeriodId") == period
                 and x["statSourceId"] == 0 and x["statSplitTypeId"] == 5]
            entries.append({
                "id": e["playerId"], "name": pl["fullName"],
                "slot": espn.LINEUP_SLOTS.get(e["lineupSlotId"], "BE"),
                "status": pl.get("injuryStatus", "ACTIVE"),
                "elig": "/".join(espn.SLOT_IDS[s] for s in pl.get("eligibleSlots", []) if s in espn.SLOT_IDS),
                "played": bool(g) and (g[0].get("stats") or {}).get("42", 0) >= 1,
                "pts": (g[0].get("appliedTotal") or 0.0) if g else 0.0,
            })
        teams[str(t["id"])] = entries
    return {"period": period, "teams": teams}


def load_days(espn_s2, swid, first, until, cache_dir=CACHE_DIR):
    """Compact lineups for the completed scoring periods first .. until-1."""
    cache_dir.mkdir(parents=True, exist_ok=True)

    def one(p):
        path = cache_dir / f"{p}.json"
        if path.exists():
            return json.loads(path.read_text())
        day = _compact(espn.fetch_lineup_day(espn_s2, swid, p), p)
        path.write_text(json.dumps(day))
        return day

    with ThreadPoolExecutor(6) as ex:
        return list(ex.map(one, range(first, until)))


def summarize(days):
    """Per team: starts, points, points per start, bench games/points, points a bench player could have
    added in an idle starting slot (upper bound: ignores position fit), and days an OUT player sat in
    a starting slot or on the bench."""
    out = {}
    for day in days:
        for tid, entries in day["teams"].items():
            s = out.setdefault(int(tid), dict(starts=0, points=0.0, bench_games=0, bench_pts=0.0, idle_pts=0.0,
                                              idle_games=0, out_in_slot=0, out_on_bench=0, days=0))
            s["days"] += 1
            idle, bench = 0, []
            for e in entries:
                hurt = e["status"] in ("OUT", "INJURY_RESERVE")
                if e["slot"] == "BE":
                    if e["played"]:
                        s["bench_games"] += 1
                        s["bench_pts"] += e["pts"]
                        bench.append(e["pts"])
                    elif hurt:
                        s["out_on_bench"] += 1
                elif e["slot"] != "IR":
                    if e["played"]:
                        s["starts"] += 1
                        s["points"] += e["pts"]
                    else:
                        idle += 1
                        s["out_in_slot"] += hurt
            recover = sorted(bench, reverse=True)[:idle]
            s["idle_pts"] += sum(recover)
            s["idle_games"] += len(recover)
    for s in out.values():
        s["pts_per_start"] = s["points"] / s["starts"] if s["starts"] else 0.0
    return out


def backtest(days, team_id, value):
    """Replay our lineups under today's rule: start everyone who played (as a pre-game check would
    show), best by our projection, in a legal lineup. Returns (actual points, rule points) per day."""
    rows = []
    for day in days:
        entries = [e for e in day["teams"].get(str(team_id), []) if e["slot"] != "IR"]
        actual = sum(e["pts"] for e in entries if e["slot"] != "BE" and e["played"])
        played = sorted((e for e in entries if e["played"]), key=lambda e: -value.get(e["id"], 0.0))
        slots = assign_lineup([set(e["elig"].split("/")) if e["elig"] else set() for e in played])
        rule = sum(played[k]["pts"] for k in slots)
        rows.append({"period": day["period"], "actual": actual, "rule": rule})
    return rows


def build_audit(espn_s2, swid, first, current, my_team_id, value):
    """Everything the dashboard shows: season and last-7-day summaries, plus the 14-day backtest."""
    days = load_days(espn_s2, swid, first, current)
    return {
        "season": summarize(days),
        "recent": summarize(days[-RECENT_DAYS:]),
        "backtest": backtest(days[-BACKTEST_DAYS:], my_team_id, value),
        "days": len(days),
    }
