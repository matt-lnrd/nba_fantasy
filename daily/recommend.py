"""Daily decisions for our team: rest-of-season player values, today's lineup, waiver moves, trade ideas.

Everything is built around the season games cap (ESPN "Game Maximums": 82 starts per starting slot).
Once a roster has more games left than starts left, the cap binds and only the best per-game players
matter. The bench's extra games are worth nothing. So:
  - team value = the best `starts_left` games on the roster (ranked by fppg), each counted as points
    over a waiver streamer
  - today's threshold = fppg of the last game that still fits under the cap. Starting someone below it
    uses up a start that a better player could have used later in the season.
"""

from itertools import combinations

import numpy as np
import pandas as pd

from data_pull import league_settings as L

# ---- Knobs ----
# Rest-of-season fppg blend. Each weight ramps up with sample size, then weights are renormalized.
W_PROJ, W_CUR, W_L15, W_LAST = 0.45, 0.35, 0.10, 0.10
CUR_FULL_GP, L15_FULL_GP, LAST_FULL_GP = 25, 5, 40
CELTICS_BONUS_FPPG = 1.5   # same tiebreaker as the draft; only applied to how WE value players

# Share of team games a player suits up for: season-to-date, shrunk toward the prior
PLAY_RATE_PRIOR, PLAY_RATE_PRIOR_GAMES = 0.9, 5
INJURY_ROS_FACTOR = {"ACTIVE": 1.0, "DAY_TO_DAY": 0.97, "QUESTIONABLE": 0.97, "OUT": 0.85,
                     "INJURY_RESERVE": 0.6, "SUSPENSION": 0.9}
TODAY_PLAY_PROB = {"ACTIVE": 1.0, "PROBABLE": 0.9, "DAY_TO_DAY": 0.7, "QUESTIONABLE": 0.6,
                   "DOUBTFUL": 0.2, "OUT": 0.0, "INJURY_RESERVE": 0.0, "SUSPENSION": 0.0}
IR_ELIGIBLE = {"OUT", "INJURY_RESERVE"}

REPLACEMENT_FA_RANK = 5    # streamer level = fppg of the Nth-best free agent who plays regularly
SEEN_MIN_GP = 5            # other managers judge a player by his season average (ESPN's AVG column)
                           # once he has this many games, before that by ESPN's projection
MIN_ADD_GAIN = 15          # rest-of-season points a waiver move must add to be listed
MIN_TRADE_GAIN = 25        # ... and a trade
TRADE_SEEN_TOLERANCE = 0   # how much the other team may "lose" by season averages and still accept
MAX_TRADES, MAX_TRADES_PER_TEAM = 12, 4


# ---------------------------------------------------------------- player model

def _ramp(gp, full):
    return np.clip(pd.to_numeric(gp, errors="coerce").fillna(0) / full, 0, 1)


def add_player_model(players, sched, period):
    """Add fppg (rest-of-season blend), play_rate, ros_games, today's game and the 'seen' fppg."""
    df = players.copy()
    parts = [(W_PROJ, "proj_fppg", 1.0), (W_CUR, "cur_fppg", _ramp(df.cur_gp, CUR_FULL_GP)),
             (W_L15, "l15_fppg", _ramp(df.l15_gp, L15_FULL_GP)), (W_LAST, "last_fppg", _ramp(df.last_gp, LAST_FULL_GP))]
    num = np.zeros(len(df))
    den = np.zeros(len(df))
    for w, col, ramp in parts:
        has = df[col].notna().to_numpy()
        wt = np.where(has, w * np.asarray(ramp, dtype=float), 0.0)
        num += wt * df[col].fillna(0).to_numpy()
        den += wt
    df["fppg"] = np.where(den > 0, num / np.where(den > 0, den, 1), np.nan)
    df = df[df.fppg.notna()].copy()
    df["celtic"] = df.team == L.CELTICS_ABBREV
    df["fppg_adj"] = df.fppg + np.where(df.celtic, CELTICS_BONUS_FPPG, 0)
    df["seen_fppg"] = np.where((df.cur_gp >= SEEN_MIN_GP) & df.cur_fppg.notna(), df.cur_fppg,
                               df.proj_fppg.fillna(df.fppg))

    played = sched[sched.period < period].groupby("team").size()
    left = sched[sched.period >= period].groupby("team").size()
    team_gp = df.team.map(played).fillna(0)
    df["play_rate"] = np.clip((df.cur_gp.fillna(0) + PLAY_RATE_PRIOR * PLAY_RATE_PRIOR_GAMES)
                              / (team_gp + PLAY_RATE_PRIOR_GAMES), 0, 1)
    df["games_left"] = df.team.map(left).fillna(0).astype(int)
    df["ros_games"] = df.games_left * df.play_rate * df.injury.map(INJURY_ROS_FACTOR).fillna(0.9)

    today = sched[sched.period == period].set_index("team")
    df["today_opp"] = df.team.map(lambda t: ("" if today.at[t, "home"] else "@") + today.at[t, "opp"]
                                  if t in today.index else "")
    df["today_start"] = df.team.map(today.start) if len(today) else pd.NaT
    df["today_prob"] = np.where(df.today_opp != "", df.injury.map(TODAY_PLAY_PROB).fillna(0.8), 0.0)
    df["trend"] = df.l15_fppg - df.cur_fppg
    return df


def replacement_level(fa):
    pool = fa[(fa.play_rate >= 0.6) & (fa.ros_games >= 15) & (fa.team != "FA")].sort_values("fppg", ascending=False)
    return float(pool.fppg.iloc[min(REPLACEMENT_FA_RANK, len(pool)) - 1]) if len(pool) else 0.0


# ---------------------------------------------------------------- games cap

def estimate_starts_used(roster, sched, period, since=0):
    """Expected starts used from scoring period `since` up to today: each day, the roster's expected
    players with a game (max 10 starters).

    Uses the current roster and each player's play rate, so it's an estimate. Anchor it to the real
    number from ESPN's "View Game Maximums" page with GAMES_USED / GAMES_USED_DATE.
    """
    past = sched[(sched.period >= since) & (sched.period < period)][["period", "team"]]
    per_day = past.merge(roster[["team", "play_rate"]], on="team").groupby("period").play_rate.sum()
    return float(np.minimum(per_day, len(L.STARTING_SLOTS)).sum())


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


def counted_starts(roster, starts_left, col="fppg_adj"):
    """How many of each player's remaining games actually fit under the cap, plus the cap threshold."""
    counted, left, threshold = {}, starts_left, 0.0
    for idx, row in roster.sort_values(col, ascending=False).iterrows():
        take = min(row.ros_games, max(left, 0))
        counted[idx] = take
        if left > 0 and row.ros_games >= left:
            threshold = row[col]   # this player's games run past the cap: he's the marginal starter
        left -= row.ros_games
    binding = left < 0
    return pd.Series(counted), (threshold if binding else 0.0), binding


# ---------------------------------------------------------------- roster rules

def _elig(row):
    return set(str(row.eligible).split("/")) if isinstance(row.eligible, str) and row.eligible else set()


def unfilled_required(elig_sets):
    """Max bipartite matching of required starter slots -> players; returns # of slots left empty."""
    match = {}

    def assign(p, seen):
        for s in L.REQUIRED_SLOTS:
            if s in seen or not (elig_sets[p] & L.SLOT_ELIGIBILITY[s]):
                continue
            seen.add(s)
            if s not in match or assign(match[s], seen):
                match[s] = p
                return True
        return False

    for p in range(len(elig_sets)):
        assign(p, set())
    return len(L.REQUIRED_SLOTS) - len(match)


def roster_ok(active_elig, ir_elig=()):
    """Roster size, center max (counted across the whole roster, to be safe) and positional coverage."""
    if len(active_elig) > L.ROSTER_SIZE:
        return False
    if sum("C" in e for e in list(active_elig) + list(ir_elig)) > L.CENTER_MAX:
        return False
    return unfilled_required(list(active_elig)) <= L.ROSTER_SIZE - len(active_elig)


def assign_lineup(elig_sets):
    """Add players in priority order, keeping each one if a valid slot assignment still exists.

    The players who can be matched to slots form a transversal matroid, so greedy by value gives the
    best lineup. Returns {player_index: slot}.
    """
    match = {}  # slot index -> player index

    def fits(slot, elig):
        return slot == "UTIL" or bool(elig & L.SLOT_ELIGIBILITY[slot])

    def augment(p, seen):
        for s, slot in enumerate(L.STARTING_SLOTS):
            if s in seen or not fits(slot, elig_sets[p]):
                continue
            seen.add(s)
            if s not in match or augment(match[s], seen):
                match[s] = p
                return True
        return False

    for p in range(len(elig_sets)):
        augment(p, set())
    return {p: L.STARTING_SLOTS[s] for s, p in match.items()}


# ---------------------------------------------------------------- decisions

class Team:
    """A fantasy team's roster plus its cap situation."""

    def __init__(self, info, roster, pool, sched, period, cap, repl, anchor=None):
        """anchor: (starts used per ESPN, scoring period it was read on) to count forward from."""
        self.info, self.roster, self.pool, self.repl = info, roster, pool, repl
        used, since = anchor or (0, 0)
        self.used_est = used + estimate_starts_used(roster, sched, period, since)
        self.starts_left = max(cap - self.used_est, 0)

    def value(self, ids, col="fppg_adj"):
        r = self.pool.loc[list(ids)]
        return team_value(r[col].tolist(), r.ros_games.tolist(), self.starts_left, self.repl)


def today_lineup(mine, threshold):
    """Start/sit for every rostered player with a game today."""
    playing = mine[(mine.today_opp != "") & (mine.slot != "IR")].sort_values("fppg_adj", ascending=False)
    eligible = playing[(playing.today_prob > 0) & (playing.fppg_adj >= threshold)]
    slots = assign_lineup([_elig(r) for _, r in eligible.iterrows()])
    slot_by_id = {eligible.index[p]: s for p, s in slots.items()}

    rows = []
    for idx, r in playing.iterrows():
        if idx in slot_by_id:
            call = "START"
            why = f"check status before {r.today_start:%-I:%M %p}" if r.today_prob < 1 else ""
        elif r.today_prob == 0:
            call, why = "SIT", f"{r.injury.replace('_', ' ').lower()}"
        elif r.fppg_adj < threshold:
            call, why = "SIT", f"below the {threshold:.1f} cap threshold; save the start"
        else:
            call, why = "SIT", "no open slot he's eligible for"
        rows.append({"call": call, "slot": slot_by_id.get(idx, "BE"), "name": r["name"], "team": r.team,
                     "opp": r.today_opp, "tip": f"{r.today_start:%-I:%M %p}", "status": r.injury,
                     "fppg": r.fppg, "season_avg": r.cur_fppg, "l15_avg": r.l15_fppg, "why": why})
    out = pd.DataFrame(rows)
    if len(out):
        out = out.sort_values(["call", "fppg"], ascending=[True, False]).reset_index(drop=True)
    return out


def waiver_moves(me, fa):
    """Best add/drop for each top free agent, plus IR stashes, judged by rest-of-season value."""
    mine = me.roster
    active = mine[mine.slot != "IR"]
    ir = mine[mine.slot == "IR"]
    ir_elig = [_elig(r) for _, r in ir.iterrows()]
    base = me.value(mine.index)
    moves = []

    for f_idx, f in fa.sort_values("fppg_adj", ascending=False).head(40).iterrows():
        best = None
        for d_idx, d in active.iterrows():
            keep = active.drop(index=d_idx)
            elig = [_elig(r) for _, r in keep.iterrows()] + [_elig(f)]
            if not roster_ok(elig, ir_elig):
                continue
            gain = me.value(list(keep.index) + list(ir.index) + [f_idx]) - base
            if best is None or gain > best[0]:
                best = (gain, d)
        if best and best[0] >= MIN_ADD_GAIN:
            moves.append({"move": "Add / drop", "add": f["name"], "add_team": f.team, "add_status": f.injury,
                          "add_fppg": f.fppg, "add_l15": f.l15_fppg, "drop": best[1]["name"],
                          "drop_fppg": best[1].fppg, "gain": best[0]})

    if len(ir) < 1:
        # Open IR slot: stash an injured free agent, or move our own injured player there to open a spot
        for f_idx, f in fa[fa.injury.isin(IR_ELIGIBLE)].sort_values("fppg_adj", ascending=False).head(10).iterrows():
            if not roster_ok([_elig(r) for _, r in active.iterrows()], [_elig(f)]):
                continue
            gain = me.value(list(mine.index) + [f_idx]) - base
            if gain >= MIN_ADD_GAIN:
                moves.append({"move": "Add + stash on IR", "add": f["name"], "add_team": f.team,
                              "add_status": f.injury, "add_fppg": f.fppg, "add_l15": f.l15_fppg,
                              "drop": "-", "drop_fppg": np.nan, "gain": gain})
        for o_idx, o in active[active.injury.isin(IR_ELIGIBLE)].iterrows():
            keep = active.drop(index=o_idx)
            opts = [(me.value(list(mine.index) + [f_idx]) - base, f) for f_idx, f in fa.head(40).iterrows()
                    if roster_ok([_elig(r) for _, r in keep.iterrows()] + [_elig(f)], [_elig(o)])]
            if opts:
                gain, f = max(opts, key=lambda x: x[0])
                moves.append({"move": f"Move {o['name']} to IR, then add", "add": f["name"], "add_team": f.team,
                              "add_status": f.injury, "add_fppg": f.fppg, "add_l15": f.l15_fppg,
                              "drop": "-", "drop_fppg": np.nan, "gain": gain})

    out = pd.DataFrame(moves)
    return out.sort_values("gain", ascending=False).reset_index(drop=True) if len(out) else out


def _resize(team, ids, fa_order, keep_ids, col):
    """Bring a post-trade roster back to ROSTER_SIZE active players: drop the worst or add the best FA."""
    pool = team.pool
    ids = list(ids)
    ir_ids = [i for i in team.roster.index if team.roster.at[i, "slot"] == "IR"]
    ir_elig = [_elig(pool.loc[i]) for i in ir_ids]
    while len(ids) > L.ROSTER_SIZE:
        for d in sorted((i for i in ids if i not in keep_ids), key=lambda i: pool.at[i, col]):
            trial = [i for i in ids if i != d]
            if roster_ok([_elig(pool.loc[i]) for i in trial], ir_elig):
                ids = trial
                break
        else:
            return None
    while len(ids) < L.ROSTER_SIZE:
        for f in fa_order:
            if f not in ids and roster_ok([_elig(pool.loc[i]) for i in ids + [f]], ir_elig):
                ids = ids + [f]
                break
        else:
            return None
    if not roster_ok([_elig(pool.loc[i]) for i in ids], ir_elig):
        return None
    return ids + ir_ids


def trade_ideas(me, others, fa):
    """1-2 for 1-2 trades that add value for us and look at least even to the other manager.

    "Looks even" means the other team doesn't lose value when players are judged the way ESPN shows
    them (season average, or projection early on). That's where buy-low/sell-high trades come from:
    we value a slumping star by our blend, while they see his season average.
    """
    fa_order = fa.sort_values("fppg", ascending=False).head(30).index.tolist()
    my_active = [i for i in me.roster.index if me.roster.at[i, "slot"] != "IR"]
    my_base = me.value(me.roster.index)
    ideas = []
    for opp in others:
        their_active = [i for i in opp.roster.index if opp.roster.at[i, "slot"] != "IR"]
        their_seen_base = opp.value(opp.roster.index, "seen_fppg")
        their_model_base = opp.value(opp.roster.index, "fppg")
        for n_give in (1, 2):
            for give in combinations(my_active, n_give):
                for n_get in (1, 2):
                    for get in combinations(their_active, n_get):
                        mine_new = _resize(me, [i for i in my_active if i not in give] + list(get), fa_order,
                                           set(get), "fppg_adj")
                        if mine_new is None:
                            continue
                        my_gain = me.value(mine_new) - my_base
                        if my_gain < MIN_TRADE_GAIN:
                            continue
                        theirs_new = _resize(opp, [i for i in their_active if i not in get] + list(give),
                                             fa_order, set(give), "seen_fppg")
                        if theirs_new is None:
                            continue
                        seen_gain = opp.value(theirs_new, "seen_fppg") - their_seen_base
                        if seen_gain < -TRADE_SEEN_TOLERANCE:
                            continue
                        ideas.append({"team": opp.info.team_name, "owner": opp.info.owner,
                                      "give_ids": give, "get_ids": get, "my_gain": my_gain,
                                      "their_seen_gain": seen_gain,
                                      "their_model_gain": opp.value(theirs_new, "fppg") - their_model_base,
                                      "my_add": [i for i in mine_new if i in fa_order],
                                      "my_drop": [i for i in my_active if i not in give and i not in mine_new]})

    # Best first; skip trades that just pile extra players onto a better, simpler deal already listed
    ideas.sort(key=lambda t: -t["my_gain"])
    kept, per_team = [], {}
    for t in ideas:
        if any(set(k["give_ids"]) <= set(t["give_ids"]) and set(k["get_ids"]) <= set(t["get_ids"]) for k in kept):
            continue
        if per_team.get(t["team"], 0) >= MAX_TRADES_PER_TEAM:
            continue
        kept.append(t)
        per_team[t["team"]] = per_team.get(t["team"], 0) + 1
        if len(kept) >= MAX_TRADES:
            break
    return kept


# ---------------------------------------------------------------- everything for the dashboard

def build_report(players, rosters, teams, sched, period, cap, anchor=None):
    df = add_player_model(players, sched, period)
    missing = set(rosters.espn_id) - set(df.espn_id)
    df = df.set_index("espn_id", drop=False)
    rosters = rosters[rosters.espn_id.isin(df.index)]

    rostered = set(rosters.espn_id)
    fa = df[~df.index.isin(rostered) & (df.team != "FA")].copy()
    fa["slot"] = "FA"
    repl = replacement_level(fa)

    built = []
    for _, info in teams.iterrows():
        r = rosters[rosters.team_id == info.team_id]
        roster = df.loc[r.espn_id].copy()
        roster["slot"] = r.slot.to_numpy()
        built.append(Team(info, roster, df, sched, period, cap, repl, anchor if info.is_mine else None))
    me = next(t for t in built if t.info.is_mine)
    others = [t for t in built if not t.info.is_mine]

    counted, threshold, binding = counted_starts(me.roster, me.starts_left)
    mine = me.roster.assign(counted=counted)
    games_left = float(mine.ros_games.sum())

    return {
        "period": period,
        "date": sched[sched.period == period].date.iloc[0] if (sched.period == period).any() else None,
        "my_team": me.info,
        "cap": {"total": cap, "used": me.used_est, "left": me.starts_left, "roster_games_left": games_left,
                "threshold": threshold, "binding": binding, "anchor": anchor},
        "replacement": repl,
        "lineup": today_lineup(mine, threshold),
        "waivers": waiver_moves(me, fa),
        "trades": trade_ideas(me, others, fa),
        "roster": mine.sort_values("fppg_adj", ascending=False),
        "free_agents": fa.sort_values("fppg", ascending=False).head(15),
        "players": df,
        "missing": missing,
        "teams": [(t.info, t.used_est, t.starts_left) for t in built],
    }
