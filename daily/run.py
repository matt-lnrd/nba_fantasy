"""Morning job: pull ESPN data, build today's recommendations, write the dashboard.

    python3 -m daily.run              # writes dashboard/index.html (+ meta.html, meta.json)
    python3 -m daily.run --open       # ...and opens it in your browser

Our league is private, so this needs your ESPN login cookies, as env vars or in a .env file at the
repo root (see .env.example):
    ESPN_S2=...        SWID={...}
Optional:
    MY_TEAM_ID=3                      # if your team isn't found from SWID
    GAMES_USED=412                    # starts used, from ESPN's "View Game Maximums" page...
    GAMES_USED_DATE=2026-11-07        # ...and the morning you read it
"""

import argparse
import json
import os
import sys
import webbrowser
from datetime import date, datetime
from pathlib import Path

import requests

from data_pull import espn
from data_pull import league_settings as L
from daily import dashboard, recommend

ROOT = Path(__file__).resolve().parent.parent


def load_env(path):
    """Minimal .env reader: KEY=value lines; real environment variables win."""
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, val = line.split("=", 1)
            os.environ.setdefault(key.strip(), val.strip().strip("'\""))


def games_used_anchor(sched):
    used, day = os.environ.get("GAMES_USED"), os.environ.get("GAMES_USED_DATE")
    if not used:
        return None
    if not day:
        sys.exit("GAMES_USED needs GAMES_USED_DATE too (the morning you read it, e.g. 2026-11-07).")
    later = sched[sched.date >= date.fromisoformat(day)]
    period = int(later.period.min()) if len(later) else int(sched.period.max()) + 1
    return float(used), period


def build_meta(report, pulled_at):
    """What built this page. GitHub Actions sets the GITHUB_* variables; the workflow sets BUILD_TRIGGER."""
    repo, run_id = os.environ.get("GITHUB_REPOSITORY", ""), os.environ.get("GITHUB_RUN_ID", "")
    server = os.environ.get("GITHUB_SERVER_URL", "https://github.com")
    return {
        "built_at": datetime.now(espn.ET).isoformat(timespec="seconds"),
        "trigger": os.environ.get("BUILD_TRIGGER") or ("Manual run" if repo else "Local run"),
        "repo": repo,
        "branch": os.environ.get("GITHUB_REF_NAME", "main"),
        "workflow": "daily.yml",
        "run_id": run_id,
        "run_url": f"{server}/{repo}/actions/runs/{run_id}" if run_id else "",
        "sha": os.environ.get("GITHUB_SHA", "")[:7],
        "espn_pulled_at": pulled_at,
        "period": report["period"],
        "team": report["my_team"].team_name,
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(ROOT / "dashboard" / "index.html"))
    ap.add_argument("--open", action="store_true", help="open the dashboard when done")
    args = ap.parse_args(argv)

    load_env(ROOT / ".env")
    s2, swid = os.environ.get("ESPN_S2"), os.environ.get("SWID")
    if not s2 or not swid:
        sys.exit("Missing ESPN_S2 / SWID login cookies. Copy .env.example to .env and fill them in.")

    pulled_at = datetime.now(espn.ET).isoformat(timespec="seconds")
    sched = espn.fetch_schedule()
    period = espn.fetch_current_period()
    players = espn.parse_players(espn.fetch_players_raw(), espn.fetch_pro_teams())
    try:
        league = espn.fetch_league(s2, swid)
    except requests.HTTPError as e:
        if e.response is not None and e.response.status_code in (401, 403):
            sys.exit("ESPN rejected the login cookies (they expire now and then). Grab fresh ESPN_S2 / SWID.")
        raise

    teams = espn.parse_league_teams(league, swid)
    if os.environ.get("MY_TEAM_ID"):
        teams["is_mine"] = teams.team_id == int(os.environ["MY_TEAM_ID"])
    if not teams.is_mine.any():
        listing = ", ".join(f"{r.team_id}={r.team_name}" for r in teams.itertuples())
        sys.exit(f"Couldn't find your team from SWID. Set MY_TEAM_ID to one of: {listing}")
    rosters = espn.parse_league_rosters(league)
    cap = espn.parse_games_cap(league) or L.GAMES_PER_SLOT * len(L.STARTING_SLOTS)

    report = recommend.build_report(players, rosters, teams, sched, period, cap, games_used_anchor(sched))
    meta = build_meta(report, pulled_at)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(dashboard.render(report, meta))
    (out.parent / "meta.html").write_text(dashboard.render_meta(meta))
    (out.parent / "meta.json").write_text(json.dumps(meta, indent=2))

    c = report["cap"]
    print(f"Period {period}: {int((report['lineup'].call == 'START').sum()) if len(report['lineup']) else 0} starts today, "
          f"{len(report['waivers'])} waiver moves, {len(report['trades'])} trade ideas. "
          f"Cap: {c['used']:.0f}/{c['total']:.0f} used, threshold {c['threshold']:.1f}")
    print(f"Wrote {out}")
    if args.open:
        webbrowser.open(out.resolve().as_uri())


if __name__ == "__main__":
    main()
