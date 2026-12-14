"""Injuries: when each player is expected back, and how many games he'll play the rest of the way.

Sources, best first:
  1. ESPN's NBA injury report: expected return date, injury type and the latest note
  2. ESPN's fantasy injury status (ACTIVE / DAY_TO_DAY / OUT / ...), with a default absence by status
  3. durability: the share of his team's games he's played this season and last

The result is an availability matrix (player x remaining day): the chance he plays that day. Everything
downstream (rest-of-season games, the cap projection, the week planner) reads from it.
"""

import re
from datetime import timedelta

import numpy as np
import pandas as pd

from daily.form import second_nights

# ---- Knobs ----
# Days out when the injury report has no return date
DEFAULT_DAYS_OUT = {"DAY_TO_DAY": 1, "QUESTIONABLE": 1, "DOUBTFUL": 2, "OUT": 5, "INJURY_RESERVE": 30,
                    "SUSPENSION": 3}
LONG_TERM = re.compile(r"surgery|fracture|torn|tear\b|rupture|indefinitely|several weeks|multiple weeks", re.I)
LONG_TERM_DAYS = 30
SEASON_ENDING = re.compile(r"(?:rest|remainder) of the season|season-ending|out for the season", re.I)
# Durability = share of team games played this season, shrunk toward a prior worth this many games.
# The prior leans on 0.9 and only partly on last season, so a healed injury from last year fades out.
DURABILITY_PRIOR, DURABILITY_PRIOR_GAMES, LAST_SEASON_WEIGHT = 0.9, 15, 0.3
LAST_SEASON_GAMES = 82
RETURN_RAMP_GAMES, RETURN_RAMP_FACTOR = 3, 0.85      # first games back usually come with a minutes limit
# Chance he plays today, if he isn't ruled out past today
TODAY_PLAY_PROB = {"ACTIVE": 1.0, "PROBABLE": 0.9, "DAY_TO_DAY": 0.6, "QUESTIONABLE": 0.6, "DOUBTFUL": 0.2,
                   "OUT": 0.4, "INJURY_RESERVE": 0.4, "SUSPENSION": 0.0}
REPORT_STATUS = {"Out": "OUT", "Day-To-Day": "DAY_TO_DAY", "Questionable": "QUESTIONABLE",
                 "Doubtful": "DOUBTFUL", "Probable": "PROBABLE", "Suspension": "SUSPENSION"}
IR_ELIGIBLE = {"OUT", "INJURY_RESERVE"}
SPOT_FILL = 0.5   # share of a streamer's games that land in a starting slot that would otherwise sit idle


def period_of(sched):
    """date -> ESPN scoring period (one per day), from the schedule's own dates."""
    offset = int(sched.period.iloc[0]) - sched.date.iloc[0].toordinal()
    return lambda d: d.toordinal() + offset


def add_injury_model(df, report, sched, period, today):
    """Add status, injury, note, back_date, back_period, games_out, durability, today_prob.

    df: players with team, injury (ESPN fantasy status), cur_gp, last_gp; indexed by espn_id.
    """
    df = df.copy()
    rep = report.dropna(subset=["espn_id"]).drop_duplicates("espn_id").set_index("espn_id")
    df["report_status"] = df.index.map(rep.report_status).fillna("") if len(rep) else ""
    df["injury_desc"] = df.index.map(rep.injury).fillna("") if len(rep) else ""
    df["injury_note"] = df.index.map(rep.note).fillna("") if len(rep) else ""
    df["report_date"] = df.index.map(rep.report_date) if len(rep) else None
    ret = df.index.map(rep.return_date) if len(rep) else pd.Series(None, index=df.index)

    # One status: the injury report when it has the player (it's fresher), else ESPN fantasy status
    status = df.report_status.map(REPORT_STATUS).fillna("")
    df["status"] = np.where(status != "", status, df.injury.fillna("ACTIVE"))
    healthy = (df.status == "ACTIVE") & (df.report_status == "")

    text = df.injury_desc + " " + df.injury_note
    season_ending = text.str.contains(SEASON_ENDING)
    long_term = text.str.contains(LONG_TERM)
    to_period = period_of(sched)
    last_period = int(sched.period.max())

    back_dates, back_periods = [], []
    for (pid, r), rd, se, lt, ok in zip(df.iterrows(), ret, season_ending, long_term, healthy):
        if ok:
            bd = today
        elif se:
            bd = None
        elif isinstance(rd, type(today)) and rd >= today:
            bd = rd
        else:
            # No (or a stale) return date: default absence by status, longer for structural injuries
            days = LONG_TERM_DAYS if lt else DEFAULT_DAYS_OUT.get(r.status, 1)
            bd = today + timedelta(days=days) if r.status in IR_ELIGIBLE or lt else today
        back_dates.append(bd)
        back_periods.append(to_period(bd) if bd else last_period + 1)
    df["back_date"] = back_dates
    df["back_period"] = back_periods
    df["season_ending"] = season_ending

    # Durability: share of team games played this season, shrunk toward a prior that's mostly 0.9
    played = sched[sched.period < period].groupby("team").size()
    team_gp = df.team.map(played).fillna(0)
    last_gp = df.last_gp.fillna(0)
    last_rate = np.where(last_gp > 0, np.clip(last_gp / LAST_SEASON_GAMES, 0, 1), DURABILITY_PRIOR)
    prior = LAST_SEASON_WEIGHT * last_rate + (1 - LAST_SEASON_WEIGHT) * DURABILITY_PRIOR
    rate = (df.cur_gp.fillna(0) + prior * DURABILITY_PRIOR_GAMES) / (team_gp + DURABILITY_PRIOR_GAMES)
    df["durability"] = np.clip(rate, 0.3, 1.0)

    df["today_prob"] = np.where(df.back_period > period, 0.0, df.status.map(TODAY_PLAY_PROB).fillna(0.8))
    df.loc[healthy, "today_prob"] = 1.0
    return df


def availability(df, sched, period, rest=None, rest_today=True):
    """Chance each player plays on each remaining day (player x period), 0 on days his team is off.

    rest: extra chance each player sits the second night of a back-to-back (daily/form.py). It moves
    expected games off those nights onto his other nights, keeping his total: durability already
    counts rest days. rest_today=False once the pre-game injury report is out (rest days are on it).
    """
    periods = np.arange(period, int(sched.period.max()) + 1)
    games = pd.crosstab(sched.team, sched.period).reindex(columns=periods, fill_value=0).clip(upper=1)
    has_game = np.nan_to_num(games.reindex(df.team).to_numpy(dtype=float))
    back = df.back_period.to_numpy()[:, None]
    avail = has_game * (periods[None, :] >= back) * df.durability.to_numpy()[:, None]
    if rest is not None:
        b2b = np.nan_to_num(second_nights(sched, periods).reindex(df.team).to_numpy(dtype=float))
        factor = 1 - rest.reindex(df.index).fillna(0).to_numpy()[:, None] * b2b
        future = avail[:, 1:]
        kept = (future * factor[:, 1:]).sum(axis=1)
        norm = np.where(kept > 0, future.sum(axis=1) / np.where(kept > 0, kept, 1), 1.0)[:, None]
        avail[:, 1:] = np.minimum(future * factor[:, 1:] * norm, 1.0)
    avail[:, 0] = has_game[:, 0] * df.today_prob.to_numpy()
    if rest is not None and rest_today:
        avail[:, 0] *= factor[:, 0]
    return pd.DataFrame(avail, index=df.index, columns=periods)


def add_ros_games(df, avail, sched, period):
    """ros_games = expected games left (minus a minutes-limit discount right after a return), games_out,
    games_left (team games left) and games_week (expected games in the next 7 days)."""
    df = df.copy()
    periods = avail.columns.to_numpy()
    games = pd.crosstab(sched.team, sched.period).reindex(columns=periods, fill_value=0).clip(upper=1)
    has_game = np.nan_to_num(games.reindex(df.team).to_numpy(dtype=float))
    before_back = periods[None, :] < df.back_period.to_numpy()[:, None]
    df["games_out"] = (has_game * before_back).sum(axis=1)
    df["games_left"] = has_game.sum(axis=1)
    expected = avail.to_numpy().sum(axis=1)
    returning = df.back_period.to_numpy() > period
    ramp = (1 - RETURN_RAMP_FACTOR) * np.minimum(RETURN_RAMP_GAMES, expected)
    df["ros_games"] = np.where(returning, expected - ramp, expected)
    df["games_week"] = avail.loc[:, periods[periods < period + 7]].to_numpy().sum(axis=1)
    return df


def injury_calls(mine, repl, ir_slots=1):
    """For each injured player we roster: Activate / Keep on IR / Move to IR / Hold / Drop, and why.

    Holding him costs his roster spot while he's out (a streamer there would add points); keeping him
    pays off after he's back. Only one player fits in IR, so it goes to whoever misses the most games.
    """
    hurt = mine[(mine.status != "ACTIVE") | (mine.games_out > 0) | (mine.slot == "IR")]
    on_ir = int((mine.slot == "IR").sum())
    healthy_on_ir = hurt[(hurt.slot == "IR") & (hurt.games_out == 0) & ~hurt.status.isin(IR_ELIGIBLE)]
    ir_free = ir_slots - on_ir + len(healthy_on_ir)
    ir_pick = hurt[(hurt.slot != "IR") & hurt.status.isin(IR_ELIGIBLE) & (hurt.games_out >= 2)] \
        .sort_values(["games_out", "fppg_adj"], ascending=False).index[:max(ir_free, 0)]

    rows = []
    for pid, r in hurt.iterrows():
        after = max(r.fppg_adj - repl, 0) * r.ros_games
        cost = repl * r.games_out * SPOT_FILL
        back = f"{r.back_date:%a %b %-d}" if r.back_date else "season"
        if r.slot == "IR" and pid in healthy_on_ir.index:
            call, why = "Activate", "healthy: move him off IR (ESPN blocks other moves while he's there)"
        elif r.slot == "IR":
            call, why = "Keep on IR", f"out ~{r.games_out:.0f} more game{'' if round(r.games_out) == 1 else 's'}"
        elif r.season_ending or r.ros_games < 1:
            call, why = "Drop", "out for the season"
        elif pid in ir_pick:
            call, why = "Move to IR", f"misses ~{r.games_out:.0f} games: free up his roster spot"
        elif r.games_out == 0:
            call, why = "Watch", "day-to-day: check status before tip-off"
        elif after >= cost:
            call, why = "Hold", f"worth ~{after:.0f} pts after he's back vs ~{cost:.0f} from streaming his spot"
        else:
            call, why = "Drop", f"his spot is worth ~{cost:.0f} pts streaming vs ~{after:.0f} from him after he's back"
        rows.append({"espn_id": pid, "name": r["name"], "team": r.team, "slot": r.slot, "status": r.status,
                     "injury": r.injury_desc, "back": back, "games_out": r.games_out, "ros_games": r.ros_games,
                     "fppg": r.fppg, "call": call, "why": why, "note": r.injury_note})
    order = {"Activate": 0, "Move to IR": 1, "Drop": 2, "Hold": 3, "Watch": 4, "Keep on IR": 5}
    out = pd.DataFrame(rows)
    return out.sort_values("call", key=lambda c: c.map(order)).reset_index(drop=True) if len(out) else out
