"""The next 7 days: who plays each day, which starting slots sit idle, and pickups that fill them.

Every add/drop is scored the same way: simulate the week's best legal lineups day by day (points from
the starts he'd actually get), then add rest-of-season value after the week (points over a streamer,
games cap applied). So a 4-game streamer can beat a slightly better player with 2 games this week,
but nobody drops a long-term asset for one good week.
"""

import numpy as np
import pandas as pd

from data_pull import league_settings as L
from daily.lineup import assign_lineup, elig, roster_ok

DAYS = 7
MIN_ADD_GAIN = 15          # points a move must add (this week + rest of season) to be listed
MIN_FPPG_EDGE = 2.0        # a pickup that pays off mostly after this week must beat the player he replaces
                           # by this much per game (model value, before the Celtics tiebreaker): smaller
                           # edges are inside the model's error (docs/model.md), so acting on them is churn
DROP_TIE_POINTS = 10       # drop the weakest player unless dropping someone else gains this much more
WAIVER_DELAY_DAYS = 2      # a waiver claim can't play until it clears
N_VALUE, N_HOT = 30, 12    # free agents considered: best by our projection + hottest last 15 days
MAX_PLAN_MOVES = 3         # moves in the pickup plan (each one re-scored after the last is made)


def team_value(fppg, games, starts_left, repl):
    """Rest-of-season points over a streamer, filling starts_left with the roster's best games."""
    total, left = 0.0, starts_left
    for f, g in sorted(zip(fppg, games), reverse=True):
        if f <= repl or left <= 0:
            break
        take = min(g, left)
        total += (f - repl) * take
        left -= take
    return total


class WeekSim:
    """Scores a roster: this week's simulated starting points + value after the week.

    pts: optional player x day expected points if he plays (his value adjusted for that day's opponent).
    Without it every day uses pool[col].
    """

    def __init__(self, pool, avail, period, repl, starts_left, waiver_ids=(), col="fppg_adj", pts=None):
        self.pool, self.repl, self.col = pool, repl, col
        self.periods = [p for p in avail.columns if p < period + DAYS]
        self.avail = avail[self.periods].copy()
        for pid in set(waiver_ids) & set(self.avail.index):
            self.avail.loc[pid, [p for p in self.periods if p < period + WAIVER_DELAY_DAYS]] = 0.0
        self.value = pool[col]
        self.pts = (pts[self.periods] if pts is not None
                    else pd.DataFrame({p: self.value for p in self.periods})).reindex(self.avail.index)
        self.games_after = (pool.ros_games - pool.games_week).clip(lower=0)
        self.starts_left_after = starts_left
        self._elig = {}

    def elig(self, pid):
        if pid not in self._elig:
            self._elig[pid] = elig(self.pool.loc[pid])
        return self._elig[pid]

    def day_lineup(self, ids, p):
        """Best legal lineup on day p: players likely to play, highest expected points first."""
        col = self.avail[p]
        pts = self.pts[p]
        cand = sorted((i for i in ids if col.get(i, 0) > 0), key=lambda i: -pts[i] * col[i])
        slots = assign_lineup([self.elig(i) for i in cand])
        return {cand[k]: s for k, s in slots.items()}

    def week_points(self, ids):
        return sum(self.pts.at[i, p] * self.avail.at[i, p] for p in self.periods for i in self.day_lineup(ids, p))

    def after_value(self, ids):
        ids = list(ids)
        return team_value(self.value[ids].tolist(), self.games_after[ids].tolist(), self.starts_left_after, self.repl)

    def score(self, active, ir=()):
        """IR players can't start this week, but count after it."""
        return self.week_points(active), self.after_value(list(active) + list(ir))


def week_grid(sim, mine, sched):
    """Rows = our players, columns = days. Each cell: opponent and start / bench / out. Plus per-day totals."""
    active = [i for i in mine.index if mine.at[i, "slot"] != "IR"]
    games = sched[sched.period.isin(sim.periods)]
    opp = {(r.team, r.period): ("vs " if r.home else "@") + r.opp for r in games.itertuples()}
    lineups = {p: sim.day_lineup(active, p) for p in sim.periods}
    rows = []
    for pid, r in mine.iterrows():
        cells = []
        for p in sim.periods:
            o = opp.get((r.team, p), "")
            if not o:
                state = ""
            elif r.slot == "IR" or sim.avail.at[pid, p] == 0:
                state = "out"
            elif pid in lineups[p]:
                state = "start"
            else:
                state = "bench"
            cells.append({"opp": o, "state": state})
        rows.append({"espn_id": pid, "name": r["name"], "slot": r.slot, "status": r.status, "cells": cells})
    days = []
    for p in sim.periods:
        d = games[games.period == p].date
        starters = len(lineups[p])
        days.append({"period": p, "date": d.iloc[0] if len(d) else None, "starters": starters,
                     "idle": len(L.STARTING_SLOTS) - starters,
                     "points": sum(sim.pts.at[i, p] * sim.avail.at[i, p] for i in lineups[p])})
    return rows, days


def free_agent_moves(sim, mine, fa, waiver_ids=(), ir_slots=1):
    """Each top free agent's best add/drop (or add into an open roster spot / IR), scored by the week
    simulation plus rest-of-season value. Returns (moves worth making, board of every candidate)."""
    active = [i for i in mine.index if mine.at[i, "slot"] != "IR"]
    ir = [i for i in mine.index if mine.at[i, "slot"] == "IR"]
    ir_elig = [sim.elig(i) for i in ir]
    base_week, base_after = sim.score(active, ir)
    open_spots = L.ROSTER_SIZE - len(active)

    by_value = fa.sort_values("fppg_adj", ascending=False).head(N_VALUE)
    hot = fa[(fa.l15_gp >= 3) & (fa.games_week > 0)].sort_values("l15_fppg", ascending=False).head(N_HOT)
    cands = pd.concat([by_value, hot[~hot.index.isin(by_value.index)]])

    rows = []
    for f_idx, f in cands.iterrows():
        options = []
        if open_spots > 0 and roster_ok([sim.elig(i) for i in active] + [sim.elig(f_idx)], ir_elig):
            options.append((sim.score(active + [f_idx], ir), None))
        for d in active:
            new = [i for i in active if i != d] + [f_idx]
            if roster_ok([sim.elig(i) for i in new], ir_elig):
                options.append((sim.score(new, ir), d))
        best = None
        if options:
            gains = [((w - base_week) + (a - base_after), w - base_week, a - base_after, d) for (w, a), d in options]
            top = max(g[0] for g in gains)
            near = [g for g in gains if g[0] >= top - DROP_TIE_POINTS]
            best = min(near, key=lambda g: -np.inf if g[3] is None else sim.value[g[3]])
        drop = best[3] if best else None
        rows.append({"espn_id": f_idx, "drop_id": drop,
                     "drop": "(open spot)" if best and drop is None else mine.at[drop, "name"] if drop else "-",
                     "drop_fppg": mine.at[drop, "fppg"] if drop else np.nan,
                     "week_gain": best[1] if best else np.nan, "after_gain": best[2] if best else np.nan,
                     "gain": best[0] if best else np.nan, "waivers": f_idx in waiver_ids})
    extra = pd.DataFrame(rows).set_index("espn_id")
    board = cands.join(extra)
    board["hot_rank"] = board.index.map({i: k for k, i in enumerate(hot.index)})

    moves = []
    for f_idx, f in board[board.gain >= MIN_ADD_GAIN].iterrows():
        long_run = f.week_gain < MIN_ADD_GAIN
        if long_run and f.drop_id is not None and not pd.isna(f.drop_id) \
                and f.fppg - mine.at[f.drop_id, "fppg"] < MIN_FPPG_EDGE:     # model value: the Celtics
            continue                                                          # tiebreaker can't force a move
        moves.append({"move": "Claim off waivers" if f.waivers else "Add", "add_id": f_idx, "add": f["name"],
                      "add_team": f.team, "add_status": f.status, "games_week": f.games_week, "add_fppg": f.fppg,
                      "add_l15": f.l15_fppg, "drop_id": f.drop_id, "drop": f["drop"], "drop_fppg": f.drop_fppg,
                      "week_gain": f.week_gain, "after_gain": f.after_gain, "gain": f.gain})

    # Open IR slot: stash the best injured free agent (he costs no roster spot)
    if len(ir) < ir_slots:
        for f_idx, f in fa[fa.status.isin(["OUT", "INJURY_RESERVE"])].sort_values("fppg_adj", ascending=False).head(10).iterrows():
            if not roster_ok([sim.elig(i) for i in active], ir_elig + [sim.elig(f_idx)]):
                continue
            w, a = sim.score(active, ir + [f_idx])
            gain = (w - base_week) + (a - base_after)
            if gain >= MIN_ADD_GAIN:
                moves.append({"move": "Add + stash on IR", "add_id": f_idx, "add": f["name"], "add_team": f.team,
                              "add_status": f.status, "games_week": 0.0, "add_fppg": f.fppg, "add_l15": f.l15_fppg,
                              "drop_id": None, "drop": "-", "drop_fppg": np.nan, "week_gain": w - base_week,
                              "after_gain": a - base_after, "gain": gain})
                break

    moves = pd.DataFrame(moves)
    if len(moves):
        stashed = set(moves[moves.move == "Add + stash on IR"]["add"])
        moves = moves[~((moves.move != "Add + stash on IR") & moves["add"].isin(stashed))]
        moves = moves.sort_values("gain", ascending=False).reset_index(drop=True)
    return moves, board


def plan_moves(sim, mine, fa, waiver_ids=(), max_moves=MAX_PLAN_MOVES):
    """A sequence of pickups that don't conflict: make the best move, re-score everything, repeat.

    Returns (plan, board). The board (every candidate's best single move) comes from the first round.
    """
    plan, board = [], None
    mine, fa = mine.copy(), fa.copy()
    for step in range(1, max_moves + 1):
        moves, b = free_agent_moves(sim, mine, fa, waiver_ids)
        board = b if board is None else board
        if not len(moves):
            break
        m = moves.iloc[0].to_dict()
        plan.append({"step": step, **m})
        added = fa.loc[[m["add_id"]]].assign(slot="IR" if m["move"] == "Add + stash on IR" else "BE")
        if m["drop_id"] is not None and not pd.isna(m["drop_id"]):
            mine = mine.drop(index=m["drop_id"])
        mine = pd.concat([mine, added[[c for c in mine.columns if c in added.columns]]])
        fa = fa.drop(index=m["add_id"])
    return pd.DataFrame(plan), board
