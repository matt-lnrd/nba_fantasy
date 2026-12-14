"""Player form from game logs: what a player should score per game from here, and what moves it day to day.

Base value (fantasy points per game played) = rate x minutes:
  rate     points per minute. A skill that moves slowly: a recency-weighted average of this season's games,
           shrunk toward a prior rate (ESPN's preseason projection, else last season) that counts as
           RATE_PRIOR_MIN minutes of evidence. So the preseason guess fades as real minutes pile up.
  minutes  his role. Changes first and fast (a promotion, a teammate's injury), so a short memory,
           shrunk lightly toward the prior minutes. Games he left early (under MIN_OUTLIER x his median)
           don't count toward minutes.

Day-by-day adjustments on top:
  teammates    each key teammate's with/without split this season (on minutes), shrunk toward 0 by its noise
               (empirical Bayes). Would apply as (teammate out that day - share of his minutes estimate built
               without that teammate) x effect, so an absence already in recent form isn't counted twice.
               Off by default (TEAMMATE_IN_VALUE): it didn't beat the base model out of sample, since fast-
               reacting minutes already catch role changes. The splits are shown on the dashboard as context.
  matchup      the opponent's points allowed per game vs the league average, times MATCHUP_BETA (fit from
               the game logs), capped at +-MATCHUP_CAP.
  back-to-back extra chance he sits the second night (vs his other games), from this season and last,
               shrunk toward the league rate. Moves games between days; doesn't change the season total.

Every knob below is fit or checked out of sample by `python -m daily.calibrate` (see docs/model.md).
"""

from datetime import timedelta

import numpy as np
import pandas as pd

from data_pull.league_settings import SEASON

# ---- Knobs (fit by daily/calibrate.py; results in docs/model.md) ----
RATE_HALF_LIFE = 1000     # games: in effect no decay. Points per minute is a stable skill; recency only added noise
RATE_PRIOR_MIN = 500      # the prior rate counts as this many minutes (~16 games)
PRIOR_SCALE = 0.95        # ESPN's preseason projections ran ~5% high
MIN_HALF_LIFE = 5         # games: minutes react fast
MIN_PRIOR_GAMES = 2       # the prior minutes count as this many games
MIN_OUTLIER = 0.4         # a game under this share of his median minutes (injury exit) is left out of minutes
LEAGUE_RATE = 1.0         # prior points per minute when there's no projection and no last season
DEFAULT_MIN = 15.0        # prior minutes, same situation

ROLE_GAMES, ROLE_DELTA = 5, 4.0   # "Role up/down": last 5 games' minutes vs the season before them

TEAMMATE_IN_VALUE = False # the splits didn't beat the base model out of sample: shown as context only
TEAMMATE_MIN_FPPG = 30    # teammates whose absences we model (key players only)
TEAMMATE_TAU = 3.0        # prior spread of real teammate effects on minutes; smaller = shrink noisy splits harder
TEAMMATE_WITH_RECENT = 15 # "with" side = his most recent games with the teammate (limits time-trend confounding)
TEAMMATE_MIN_GAMES = 3    # games without him needed before we estimate anything
TEAMMATE_CAP = 0.20       # all teammate effects together: at most +-20% of his base

MATCHUP_BETA = 1.1        # fantasy points move this many % per 1% more points allowed by the opponent
MATCHUP_PRIOR_GAMES = 10  # a team's points allowed is shrunk toward the league average by this many games
MATCHUP_CAP = 0.06

B2B_PRIOR_GAMES = 8       # his second-night miss rate is shrunk toward the league rate by this many games
B2B_LAST_SEASON_WEIGHT = 0.6
LONG_ABSENCE = 4          # 4+ straight missed games is an injury, not rest: left out of the rest rates

DEFAULTS = {"rate_hl": RATE_HALF_LIFE, "rate_k": RATE_PRIOR_MIN, "prior_scale": PRIOR_SCALE, "min_hl": MIN_HALF_LIFE, "min_k": MIN_PRIOR_GAMES,
            "tau": TEAMMATE_TAU, "beta": MATCHUP_BETA}


def _decay(n, half_life):
    """Weights for n games, oldest first: the latest game counts 1, a game half_life games back counts 0.5."""
    return 0.5 ** (np.arange(n)[::-1] / half_life)


def priors(players):
    """Prior rate and minutes per player: ESPN's projection, else last season, else league defaults."""
    def ratio(fp, mins):
        return np.where((mins.fillna(0) > 0) & fp.notna(), fp / mins.where(mins > 0), np.nan)
    rate = pd.Series(ratio(players.proj_fppg, players.proj_min), index=players.index)
    rate = rate.fillna(pd.Series(ratio(players.last_fppg, players.last_min), index=players.index)).fillna(LEAGUE_RATE)
    mins = players.proj_min.fillna(players.last_min).fillna(players.cur_min).fillna(DEFAULT_MIN)
    return pd.DataFrame({"prior_rate": rate, "prior_min": mins})


def player_form(logs, prior, params=None):
    """Base fppg (rate x minutes) per player from this season's games in `logs` (any cutoff applied already).

    prior: DataFrame (index espn_id) with prior_rate and prior_min. Players without games get the prior.
    Returns: rate, minutes, form_fppg, gp, min_recent, min_before, role, fp_sd, min_w (minutes weights by
    event, for the teammate split).
    """
    p = {**DEFAULTS, **(params or {})}
    by_player = dict(tuple(logs.groupby("espn_id"))) if len(logs) else {}
    rows = {}
    for pid, pr in prior.iterrows():
        r0, m0 = float(pr.prior_rate) * p["prior_scale"], float(pr.prior_min)
        g = by_player.get(pid)
        if g is None or not len(g):
            rows[pid] = {"rate": r0, "minutes": m0, "form_fppg": r0 * m0, "gp": 0, "min_recent": np.nan,
                         "min_before": np.nan, "role": "", "fp_sd": np.nan, "min_w": {}}
            continue
        g = g.sort_values("date")
        mins, fp = g["min"].to_numpy(float), g.fp.to_numpy(float)
        w = _decay(len(g), p["rate_hl"])
        rate = (r0 * p["rate_k"] + (w * fp).sum()) / (p["rate_k"] + (w * mins).sum())
        full = mins >= MIN_OUTLIER * np.median(mins)
        v = _decay(len(g), p["min_hl"]) * full
        minutes = (m0 * p["min_k"] + (v * mins).sum()) / (p["min_k"] + v.sum())
        recent, before = mins[-ROLE_GAMES:], mins[:-ROLE_GAMES]
        min_recent = recent[full[-ROLE_GAMES:]].mean() if full[-ROLE_GAMES:].any() else np.nan
        min_before = before[full[:-ROLE_GAMES]].mean() if len(before) >= ROLE_GAMES and full[:-ROLE_GAMES].any() \
            else m0
        role = ""
        if len(g) >= 3 and not np.isnan(min_recent):
            role = "up" if min_recent - min_before >= ROLE_DELTA else "down" if min_before - min_recent >= ROLE_DELTA else ""
        rows[pid] = {"rate": rate, "minutes": minutes, "form_fppg": rate * minutes, "gp": len(g),
                     "min_recent": min_recent, "min_before": min_before, "role": role,
                     "fp_sd": float(np.std(fp, ddof=1)) if len(g) > 2 else np.nan,
                     "min_w": dict(zip(g.event, v / (p["min_k"] + v.sum())))}
    return pd.DataFrame.from_dict(rows, orient="index")


def aggregate_form(players, prior, params=None):
    """Fallback for players without game logs: the same shrinkage on ESPN's season and last-15-day splits.
    Minutes: the last 15 days count fully, older games a quarter (roughly what a 5-game half-life does)."""
    p = {**DEFAULTS, **(params or {})}
    gp = players.cur_gp.fillna(0)
    r0, m0 = prior.prior_rate * p["prior_scale"], prior.prior_min
    cur_min = players.cur_min.fillna(0)
    rate = (r0 * p["rate_k"] + players.cur_fppg.fillna(0) * gp) / (p["rate_k"] + cur_min * gp)
    l15 = players.l15_gp.fillna(0).clip(upper=gp)
    older = 0.25 * (gp - l15)
    minutes = (m0 * p["min_k"] + players.l15_min.fillna(0) * l15 + cur_min * older) / (p["min_k"] + l15 + older)
    recent, before = players.l7_min, players.cur_min
    delta = recent - before
    role = np.where((players.l7_gp.fillna(0) >= 2) & (delta >= ROLE_DELTA), "up",
                    np.where((players.l7_gp.fillna(0) >= 2) & (delta <= -ROLE_DELTA), "down", ""))
    return pd.DataFrame({"rate": rate, "minutes": minutes, "form_fppg": rate * minutes, "gp": gp,
                         "min_recent": recent, "min_before": before, "role": role, "fp_sd": np.nan},
                        index=players.index)


# ---------------------------------------------------------------- teammates

EFFECT_COLUMNS = ["espn_id", "mate_id", "delta", "delta_min", "raw_min", "n_without", "n_with", "share_without"]


def teammate_effects(logs, form, params=None):
    """With/without splits for each player and each key teammate, this season.

    logs: this season's games (cutoff applied). form: player_form output (needs form_fppg, fp_sd, min_w).
    Measured on minutes (half as noisy per game as fantasy points, and it's where a role change shows),
    then turned into points at his points-per-minute rate.
    Returns one row per (espn_id, mate_id): delta (shrunk fppg change when the mate is out), delta_min,
    raw_min, n_without, n_with, share_without (how much of his current minutes estimate was built in games
    without the mate).
    """
    p = {**DEFAULTS, **(params or {})}
    if not len(logs):
        return pd.DataFrame(columns=EFFECT_COLUMNS)
    logs = logs.sort_values("date")
    events = {pid: set(g.event) for pid, g in logs.groupby("espn_id")}
    current_team = logs.groupby("espn_id").team_id.last()
    key = [m for m in form.index[form.form_fppg >= TEAMMATE_MIN_FPPG] if m in current_team.index]
    rows = []
    for pid, g in logs.groupby("espn_id"):
        if pid not in form.index:
            continue
        team = current_team[pid]
        g = g[g.team_id == team]
        sd = max(float(np.std(g["min"], ddof=1)) if len(g) > 2 else 6.0, 3.0)
        for mate in key:
            if mate == pid or current_team[mate] != team:
                continue
            mlog = logs[(logs.espn_id == mate) & (logs.team_id == team)]
            if not len(mlog):
                continue
            window = g[g.date >= mlog.date.min()]
            without = window.event.map(lambda e: e not in events[mate]).to_numpy()
            n_wo = int(without.sum())
            if n_wo < TEAMMATE_MIN_GAMES or n_wo == len(window):
                continue
            mins = window["min"].to_numpy(float)
            with_min = mins[~without][-TEAMMATE_WITH_RECENT:]
            raw = mins[without].mean() - with_min.mean()
            var = sd ** 2 * (1 / n_wo + 1 / len(with_min))
            shrink = p["tau"] ** 2 / (p["tau"] ** 2 + var)
            w = form.at[pid, "min_w"]
            rows.append({"espn_id": pid, "mate_id": mate, "delta": shrink * raw * form.at[pid, "rate"],
                         "delta_min": shrink * raw, "raw_min": raw, "n_without": n_wo, "n_with": len(with_min),
                         "share_without": sum(w.get(e, 0) for e in window.event[without])})
    return pd.DataFrame(rows, columns=EFFECT_COLUMNS)


def teammate_adjust(effects, mate_out, base):
    """Per-day fppg adjustment (player x day) from teammates' absences.

    mate_out: DataFrame (index mate espn_id, columns = days) of the chance each mate sits that day.
    base: Series of base fppg (caps the total effect).
    """
    adj = pd.DataFrame(0.0, index=base.index, columns=mate_out.columns)
    for e in effects.itertuples():
        if e.espn_id in adj.index and e.mate_id in mate_out.index:
            adj.loc[e.espn_id] += (mate_out.loc[e.mate_id] - e.share_without) * e.delta
    cap = (TEAMMATE_CAP * base.clip(lower=0)).to_numpy()[:, None]
    return pd.DataFrame(np.clip(adj.to_numpy(), -cap, cap), index=adj.index, columns=adj.columns)


# ---------------------------------------------------------------- matchups

def team_points_allowed(logs, exclude_event=None):
    """Points allowed per game by each team (by team id) this season, shrunk toward the league average.
    Returns (index Series: allowed / league average, league average)."""
    games = logs[logs.season == SEASON].drop_duplicates(["event", "team_id"])
    if exclude_event is not None:
        games = games[games.event != exclude_event]
    league = games.team_pts.mean()
    by = games.groupby("opp_id").team_pts.agg(["sum", "count"])
    allowed = (by["sum"] + league * MATCHUP_PRIOR_GAMES) / (by["count"] + MATCHUP_PRIOR_GAMES)
    return allowed / league, league


def matchup_mult(index, beta=MATCHUP_BETA):
    """Fantasy points multiplier vs each opponent (by team id)."""
    return (1 + beta * (index - 1)).clip(1 - MATCHUP_CAP, 1 + MATCHUP_CAP)


# ---------------------------------------------------------------- back-to-backs

def b2b_counts(logs, scheds, abbrev, asof=None):
    """Per player: second-night-of-back-to-back games and misses, and the same for his other games.

    scheds: {season: schedule DataFrame (team abbrev, date)}. abbrev: {team id: abbrev}. Only team games
    inside each stint (his first to last game with that team) count, and stretches of LONG_ABSENCE+ missed
    games (injuries) are left out. Last season counts B2B_LAST_SEASON_WEIGHT as much.
    """
    rows = []
    team_dates = {s: {t: sorted(set(g.date)) for t, g in sch.groupby("team")} for s, sch in scheds.items()}
    for (pid, season), g in logs.groupby(["espn_id", "season"]):
        wt = 1.0 if season == SEASON else B2B_LAST_SEASON_WEIGHT
        played = set(g.date)
        c = {"b2b_n": 0.0, "b2b_miss": 0.0, "oth_n": 0.0, "oth_miss": 0.0}
        for team_id, tg in g.groupby("team_id"):
            dates = team_dates.get(season, {}).get(abbrev.get(team_id), [])
            all_dates = set(dates)
            stint = [d for d in dates if tg.date.min() <= d <= tg.date.max() and (asof is None or d < asof)]
            missed = [d not in played for d in stint]
            # drop runs of LONG_ABSENCE+ straight misses
            keep, run = [True] * len(stint), []
            for k, m in enumerate(missed + [False]):
                if m:
                    run.append(k)
                    continue
                if len(run) >= LONG_ABSENCE:
                    for j in run:
                        keep[j] = False
                run = []
            for d, m, ok in zip(stint, missed, keep):
                if not ok:
                    continue
                kind = "b2b" if d - timedelta(days=1) in all_dates else "oth"
                c[f"{kind}_n"] += wt
                c[f"{kind}_miss"] += wt * m
        rows.append({"espn_id": pid, **c})
    df = pd.DataFrame(rows, columns=["espn_id", "b2b_n", "b2b_miss", "oth_n", "oth_miss"])
    return df.groupby("espn_id").sum()


def b2b_rest(counts):
    """Extra chance each player sits the second night of a back-to-back, plus the league-wide rate."""
    tot = counts.sum()
    league = max(tot.b2b_miss / max(tot.b2b_n, 1) - tot.oth_miss / max(tot.oth_n, 1), 0.0)
    other = (counts.oth_miss + 2) / (counts.oth_n + 20)          # light shrink toward 10%
    p_b2b = (counts.b2b_miss + B2B_PRIOR_GAMES * (other + league)) / (counts.b2b_n + B2B_PRIOR_GAMES)
    return (p_b2b - other).clip(0, 0.9), league


def second_nights(sched, periods):
    """team x period: 1 if that game is the second night of a back-to-back."""
    s = sched.copy()
    dates = set(zip(s.team, s.date))
    s["b2b"] = [(t, d - timedelta(days=1)) in dates for t, d in zip(s.team, s.date)]
    return pd.crosstab(s.team, s.period, values=s.b2b.astype(float), aggfunc="max") \
             .reindex(columns=periods).fillna(0.0)
