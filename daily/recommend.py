"""Daily decisions for our team: rest-of-season player values, today's lineup, waiver moves, trade ideas.

Everything is built around the season games cap (ESPN "Games Played Limits": 77 starts per starting slot in our league).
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
SEEN_PRIOR_GAMES = 15      # how other managers judge a player: his season average (ESPN's AVG column)
                           # blended with ESPN's projection, which counts as this many games of evidence
MIN_ADD_GAIN = 15          # rest-of-season points a waiver move must add to be listed
DROP_TIE_POINTS = 10       # drop the weakest player unless dropping someone else gains this much more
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
    prior = df.proj_fppg.fillna(df.fppg)
    gp = np.where(df.cur_fppg.notna(), df.cur_gp.fillna(0), 0)
    df["seen_fppg"] = (prior * SEEN_PRIOR_GAMES + df.cur_fppg.fillna(0) * gp) / (SEEN_PRIOR_GAMES + gp)

    played = sched[sched.period < period].groupby("team").size()
    left = sched[sched.period >= period].groupby("team").size()
    team_gp = df.team.map(played).fillna(0)
    df["play_rate"] = np.clip((df.cur_gp.fillna(0) + PLAY_RATE_PRIOR * PLAY_RATE_PRIOR_GAMES)
                              / (team_gp + PLAY_RATE_PRIOR_GAMES), 0, 1)
    df["games_left"] = df.team.map(left).fillna(0).astype(int)
    df["ros_games"] = df.games_left * df.play_rate * df.injury.map(INJURY_ROS_FACTOR).fillna(0.9)

    today = sched[sched.period == period].set_index("team")
    df["today_opp"] = df.team.map(lambda t: ("vs " if today.at[t, "home"] else "@") + today.at[t, "opp"]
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


def assign_lineup(elig_sets, current=None):
    """Add players in priority order, keeping each one if a valid slot assignment still exists.

    The players who can be matched to slots form a transversal matroid, so greedy by value gives the
    best lineup. Each player tries his current slot first (`current`: slot names), so the lineup
    doesn't get reshuffled for nothing. Returns {player_index: slot}.
    """
    match = {}  # slot index -> player index

    def fits(slot, elig):
        return slot == "UTIL" or bool(elig & L.SLOT_ELIGIBILITY[slot])

    def augment(p, seen):
        # Try his current slot, then open slots, then bumping someone (augmenting path)
        mine_first = current[p] if current else None
        for s in sorted(range(len(L.STARTING_SLOTS)), key=lambda s: (L.STARTING_SLOTS[s] != mine_first, s in match)):
            slot = L.STARTING_SLOTS[s]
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
    """Today's full lineup: all 10 starting slots, then the bench.

    13 players, 10 starting slots and 3 bench spots means at most 3 players sit each day. Starting
    slots are handed out in this order:
      1. players with a game who clear the cap threshold, best first
      2. players with no game today (they fill a slot without using a start; current starters first,
         so nobody gets moved for nothing)
      3. players with a game below the threshold, best first, only if the bench is full
    The players who can be matched to slots form a matroid, so greedy in this order is optimal.
    """
    active = mine[mine.slot != "IR"]
    plays = (active.today_opp != "") & (active.today_prob > 0)
    tier = np.where(plays & (active.fppg_adj >= threshold), 0, np.where(plays, 2, 1))
    benched_idle = (tier == 1) & active.slot.isin(["BE"]).to_numpy()
    active = active.assign(tier=tier, plays=plays, benched_idle=benched_idle) \
                   .sort_values(["tier", "benched_idle", "fppg_adj"], ascending=[True, True, False])
    slots = assign_lineup([_elig(r) for _, r in active.iterrows()], active.slot.tolist())
    slot_by_id = {active.index[p]: s for p, s in slots.items()}

    rows = []
    for idx, r in active.iterrows():
        slot = slot_by_id.get(idx, "BE")
        has_game = r.today_opp != ""
        if not r.plays:
            call = "OUT" if has_game else "NO GAME"
            why = r.injury.replace("_", " ").lower() if has_game else ""
        elif slot != "BE":
            call = "START"
            why = ("bench is full, so he has to start" if r.tier == 2
                   else f"check status before {r.today_start:%-I:%M %p}" if r.today_prob < 1 else "")
        else:
            call = "SIT"
            why = (f"below the {threshold:.1f} cap threshold; save the start" if r.tier == 2
                   else "no open slot he's eligible for")
        was_starting, starts = r.slot not in ("BE", "IR"), slot != "BE"
        move = ("Move to bench" if was_starting and not starts else f"Move in to {slot}" if starts and not was_starting
                else f"{r.slot} → {slot}" if starts and slot != r.slot else "")
        rows.append({"slot": slot, "current": r.slot, "move": move, "call": call, "name": r["name"],
                     "team": r.team, "opp": r.today_opp,
                     "tip": f"{r.today_start:%-I:%M %p}" if has_game else "", "status": r.injury,
                     "fppg": r.fppg, "season_avg": r.cur_fppg, "l15_avg": r.l15_fppg, "why": why})
    for _, r in mine[mine.slot == "IR"].iterrows():
        rows.append({"slot": "IR", "current": "IR", "move": "", "call": "IR", "name": r["name"], "team": r.team,
                     "opp": r.today_opp, "tip": "", "status": r.injury, "fppg": r.fppg,
                     "season_avg": r.cur_fppg, "l15_avg": r.l15_fppg, "why": ""})
    out = pd.DataFrame(rows)
    order = {s: i for i, s in enumerate(dict.fromkeys(L.STARTING_SLOTS + ["BE", "IR"]))}
    return out.assign(_o=out.slot.map(order)).sort_values(["_o", "fppg"], ascending=[True, False]) \
              .drop(columns="_o").reset_index(drop=True)


def free_agent_board(me, fa, n_value=25, n_hot=12):
    """Each top free agent's best swap onto our roster: who to drop and the rest-of-season gain.

    Covers the best free agents by our projection plus the hottest over the last 15 days (role changes
    show up there first). Gains can be negative. Moves are the ones worth making.
    """
    mine = me.roster
    active = mine[mine.slot != "IR"]
    ir = mine[mine.slot == "IR"]
    ir_elig = [_elig(r) for _, r in ir.iterrows()]
    base = me.value(mine.index)

    by_value = fa.sort_values("fppg_adj", ascending=False)
    hot = fa[fa.l15_gp >= 3].sort_values("l15_fppg", ascending=False).head(n_hot)
    rows = []
    for f_idx, f in pd.concat([by_value.head(n_value), hot[~hot.index.isin(by_value.head(n_value).index)]]).iterrows():
        options = []
        for d_idx, d in active.iterrows():
            keep = active.drop(index=d_idx)
            if roster_ok([_elig(r) for _, r in keep.iterrows()] + [_elig(f)], ir_elig):
                options.append((me.value(list(keep.index) + list(ir.index) + [f_idx]) - base, d))
        best = None
        if options:
            top = max(g for g, _ in options)
            best = min(((g, d) for g, d in options if g >= top - DROP_TIE_POINTS), key=lambda o: o[1].fppg_adj)
        rows.append({"espn_id": f_idx, "drop": best[1]["name"] if best else "-",
                     "drop_fppg": best[1].fppg if best else np.nan, "gain": best[0] if best else np.nan})
    board = fa.loc[[r["espn_id"] for r in rows]].assign(
        drop=[r["drop"] for r in rows], drop_fppg=[r["drop_fppg"] for r in rows], gain=[r["gain"] for r in rows])
    board["hot_rank"] = board.index.map({i: k for k, i in enumerate(hot.index)})

    moves = [{"move": "Add / drop", "add": f["name"], "add_team": f.team, "add_status": f.injury,
              "add_fppg": f.fppg, "add_l15": f.l15_fppg, "drop": f["drop"], "drop_fppg": f.drop_fppg, "gain": f.gain}
             for _, f in board[board.gain >= MIN_ADD_GAIN].iterrows()]

    if len(ir) < 1:
        # Open IR slot: stash an injured free agent, or move our own injured player there to open a spot
        for f_idx, f in by_value[by_value.injury.isin(IR_ELIGIBLE)].head(10).iterrows():
            if not roster_ok([_elig(r) for _, r in active.iterrows()], [_elig(f)]):
                continue
            gain = me.value(list(mine.index) + [f_idx]) - base
            if gain >= MIN_ADD_GAIN:
                moves.append({"move": "Add + stash on IR", "add": f["name"], "add_team": f.team,
                              "add_status": f.injury, "add_fppg": f.fppg, "add_l15": f.l15_fppg,
                              "drop": "-", "drop_fppg": np.nan, "gain": gain})
        for o_idx, o in active[active.injury.isin(IR_ELIGIBLE)].iterrows():
            keep = active.drop(index=o_idx)
            opts = [(me.value(list(mine.index) + [f_idx]) - base, f) for f_idx, f in by_value.head(40).iterrows()
                    if roster_ok([_elig(r) for _, r in keep.iterrows()] + [_elig(f)], [_elig(o)])]
            if opts:
                gain, f = max(opts, key=lambda x: x[0])
                moves.append({"move": f"Move {o['name']} to IR, then add", "add": f["name"], "add_team": f.team,
                              "add_status": f.injury, "add_fppg": f.fppg, "add_l15": f.l15_fppg,
                              "drop": "-", "drop_fppg": np.nan, "gain": gain})

    moves = pd.DataFrame(moves)
    if len(moves):
        # If he can go straight to IR, that beats dropping someone for him
        stashed = set(moves[moves.move == "Add + stash on IR"]["add"])
        moves = moves[~((moves.move == "Add / drop") & moves["add"].isin(stashed))]
        moves = moves.sort_values("gain", ascending=False).reset_index(drop=True)
    return moves, board


def _resize(team, ids, keep_ids, col):
    """Make a post-trade roster legal: drop the worst players if it's over ROSTER_SIZE.

    A roster left short keeps an open spot, which team_value counts as a waiver streamer. That way
    the trade doesn't get credit for a pickup the team could make anyway.
    """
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
    if not roster_ok([_elig(pool.loc[i]) for i in ids], ir_elig):
        return None
    return ids + ir_ids


def trade_ideas(me, others):
    """1-2 for 1-2 trades that add value for us and look at least even to the other manager.

    "Looks even" means the other team doesn't lose value when players are judged the way ESPN shows
    them (season average, leaning on ESPN's projection while the sample is small). That's where
    buy-low/sell-high trades come from: we value a slumping star by our blend, while they see his
    season average.
    """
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
                        mine_new = _resize(me, [i for i in my_active if i not in give] + list(get), set(get),
                                           "fppg_adj")
                        if mine_new is None:
                            continue
                        my_gain = me.value(mine_new) - my_base
                        if my_gain < MIN_TRADE_GAIN:
                            continue
                        theirs_new = _resize(opp, [i for i in their_active if i not in get] + list(give),
                                             set(give), "seen_fppg")
                        if theirs_new is None:
                            continue
                        seen_gain = opp.value(theirs_new, "seen_fppg") - their_seen_base
                        if seen_gain < -TRADE_SEEN_TOLERANCE:
                            continue
                        ideas.append({"team": opp.info.team_name, "owner": opp.info.owner,
                                      "give_ids": give, "get_ids": get, "my_gain": my_gain,
                                      "their_seen_gain": seen_gain,
                                      "their_model_gain": opp.value(theirs_new, "fppg") - their_model_base,
                                      "open_spots": L.ROSTER_SIZE - len(my_active) + n_give - n_get,
                                      "my_drop": [i for i in my_active if i not in give and i not in mine_new]})

    # Best first. Skip a trade if it's an already-listed deal plus extra players, or the same deal
    # with a different throw-in (same players on one side, overlapping players on the other).
    def same_core(a, b):
        ga, gb, ra, rb = set(a["give_ids"]), set(b["give_ids"]), set(a["get_ids"]), set(b["get_ids"])
        return (a["team"] == b["team"] and ((ga == gb and ra & rb) or (ra == rb and ga & gb))) \
            or (ga <= gb and ra <= rb)

    ideas.sort(key=lambda t: -t["my_gain"])
    kept, per_team = [], {}
    for t in ideas:
        if any(same_core(k, t) for k in kept):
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
    moves, board = free_agent_board(me, fa)

    return {
        "period": period,
        "date": sched[sched.period == period].date.iloc[0] if (sched.period == period).any() else None,
        "my_team": me.info,
        "cap": {"total": cap, "used": me.used_est, "left": me.starts_left, "roster_games_left": games_left,
                "threshold": threshold, "binding": binding, "anchor": anchor},
        "replacement": repl,
        "lineup": today_lineup(mine, threshold),
        "waivers": moves,
        "fa_board": board,
        "trades": trade_ideas(me, others),
        "roster": mine.sort_values("fppg_adj", ascending=False),
        "players": df,
        "missing": missing,
        "teams": [(t.info, t.used_est, t.starts_left) for t in built],
    }
