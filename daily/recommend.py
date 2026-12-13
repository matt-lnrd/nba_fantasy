"""Daily decisions for our team: player values, today's lineup, injuries, the week plan, pickups, trades.

Pipeline (build_report):
  1. player model: rest-of-season fantasy points per game (fppg) from a blend of sources
  2. injuries: expected return, durability and an availability matrix (player x remaining day);
     today's news can override today's status (daily/injuries.py, daily/news.py)
  3. games cap: ESPN's real starts used + the injury-aware schedule says whether the cap will bind.
     If it won't, every start is free points: start everyone who plays
  4. today's lineup, injury calls, the 7-day plan and free agent moves (daily/planner.py), and trades
"""

from collections import Counter
from itertools import combinations

import numpy as np
import pandas as pd

from data_pull import league_settings as L
from daily import injuries, news
from daily.lineup import assign_lineup, elig, roster_ok
from daily.planner import WeekSim, plan_moves, team_value, week_grid

# ---- Knobs ----
# Rest-of-season fppg blend. Each weight ramps up with sample size, then weights are renormalized.
W_PROJ, W_CUR, W_L15, W_LAST = 0.45, 0.35, 0.10, 0.10
CUR_FULL_GP, L15_FULL_GP, LAST_FULL_GP = 25, 5, 40
CELTICS_BONUS_FPPG = 1.5   # same tiebreaker as the draft; only applied to how WE value players

REPLACEMENT_FA_RANK = 5    # streamer level = fppg of the Nth-best free agent who plays regularly
SEEN_PRIOR_GAMES = 15      # how other managers judge a player: his season average (ESPN's AVG column)
                           # blended with ESPN's projection, which counts as this many games of evidence
MIN_TRADE_GAIN = 25        # rest-of-season points a trade must add to be listed
TRADE_SEEN_TOLERANCE = 0   # how much the other team may "lose" by season averages and still accept
MAX_TRADES, MAX_TRADES_PER_TEAM = 12, 4
NEWS_FA = 40               # free agents whose news we pull (best by our projection)
# Bench healthy players to save starts only when the projection clears the cap by this margin. The
# projection assumes perfect lineups and normal health, so early in the season it runs high, and a
# start skipped now is a sure point given up for one that may never get used. The margin shrinks
# with the share of the season left, so it tightens as the projection firms up.
CAP_MARGIN_START = 0.15


# ---------------------------------------------------------------- player model

def _ramp(gp, full):
    return np.clip(pd.to_numeric(gp, errors="coerce").fillna(0) / full, 0, 1)


def add_player_model(players, sched, period):
    """Add fppg (rest-of-season blend), the 'seen' fppg other managers go by, and today's game."""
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
    df["trend"] = df.l15_fppg - df.cur_fppg

    today = sched[sched.period == period].set_index("team")
    df["today_opp"] = df.team.map(lambda t: ("vs " if today.at[t, "home"] else "@") + today.at[t, "opp"]
                                  if t in today.index else "")
    df["today_start"] = df.team.map(today.start) if len(today) else pd.NaT
    return df.set_index("espn_id", drop=False)


def replacement_level(fa):
    pool = fa[(fa.durability >= 0.6) & (fa.ros_games >= 15) & (fa.team != "FA")].sort_values("fppg", ascending=False)
    return float(pool.fppg.iloc[min(REPLACEMENT_FA_RANK, len(pool)) - 1]) if len(pool) else 0.0


# ---------------------------------------------------------------- games cap

def projected_starts(active_ids, avail):
    """Starts we'd use the rest of the way: each day, the roster's expected players with a game (max 10)."""
    per_day = avail.loc[list(active_ids)].sum(axis=0)
    return float(np.minimum(per_day, len(L.STARTING_SLOTS)).sum())


def counted_starts(roster, starts_left, col="fppg_adj"):
    """How many of each player's remaining games fit under the cap, plus the cap threshold."""
    counted, left, threshold = {}, starts_left, 0.0
    for idx, row in roster.sort_values(col, ascending=False).iterrows():
        take = min(row.ros_games, max(left, 0))
        counted[idx] = take
        if left > 0 and row.ros_games >= left:
            threshold = row[col]   # this player's games run past the cap: he's the marginal starter
        left -= row.ros_games
    return pd.Series(counted), (threshold if left < 0 else 0.0)


class Team:
    """A fantasy team's roster plus its cap situation (ESPN's real starts used)."""

    def __init__(self, info, roster, pool, cap, repl):
        self.info, self.roster, self.pool, self.repl = info, roster, pool, repl
        self.used = float(info.starts_used)
        self.starts_left = max(cap - self.used, 0)

    def value(self, ids, col="fppg_adj"):
        r = self.pool.loc[list(ids)]
        return team_value(r[col].tolist(), r.ros_games.tolist(), self.starts_left, self.repl)


# ---------------------------------------------------------------- today

def today_lineup(mine, threshold, news_df):
    """Today's lineup: everyone likely to play (and above the cap threshold, which is 0 unless the cap
    binds) gets a starting slot, best expected points first, keeping his current slot when he has one.

    ESPN lets starting slots sit empty, so players without a game stay where they are: they only move
    to the bench if a player with a game needs their slot. The players who can be matched to slots
    form a matroid, so greedy by expected points gives the best lineup.
    """
    active = mine[mine.slot != "IR"]
    plays = (active.today_opp != "") & (active.today_prob > 0)
    active = active.assign(plays=plays, expected=active.fppg_adj * active.today_prob)
    starters = active[plays & (active.fppg_adj >= threshold)].sort_values("expected", ascending=False)
    slots = assign_lineup([elig(r) for _, r in starters.iterrows()], starters.slot.tolist())
    slot_by_id = {starters.index[p]: s for p, s in slots.items()}

    # Idle players already in a starting slot keep it if a player with a game didn't need it
    free = Counter(L.STARTING_SLOTS) - Counter(slot_by_id.values())
    for idx, r in active[~active.index.isin(starters.index) & ~active.slot.isin(["BE"])].iterrows():
        if not r.plays and free[r.slot] > 0:
            slot_by_id[idx] = r.slot
            free[r.slot] -= 1

    rows = []
    for idx, r in active.iterrows():
        slot = slot_by_id.get(idx, "BE")
        has_game = r.today_opp != ""
        tip = f"{r.today_start:%-I:%M %p}" if has_game else ""
        if not r.plays:
            call = "OUT" if has_game else "NO GAME"
            why = (r.status.replace("_", " ").lower() + (f", back {r.back_date:%a %b %-d}" if r.back_date else ", season")
                   if has_game else "")
        elif slot != "BE":
            call = "START"
            why = f"game-time decision: check before {tip}" if r.today_prob < 1 else ""
        else:
            call = "SIT"
            why = (f"below the {threshold:.1f} cap threshold; save the start" if r.fppg_adj < threshold
                   else "no open slot he's eligible for")
        was_starting, starts = r.slot not in ("BE", "IR"), slot != "BE"
        move = ("Move to bench" if was_starting and not starts else f"Move in to {slot}" if starts and not was_starting
                else f"{r.slot} → {slot}" if starts and slot != r.slot else "")
        rows.append({"espn_id": idx, "slot": slot, "current": r.slot, "move": move, "call": call,
                     "name": r["name"], "team": r.team, "opp": r.today_opp, "tip": tip, "status": r.status,
                     "prob": r.today_prob, "fppg": r.fppg, "season_avg": r.cur_fppg, "l15_avg": r.l15_fppg,
                     "flags": news_df.at[idx, "flags"] if idx in news_df.index else [], "why": why})
    for idx, r in mine[mine.slot == "IR"].iterrows():
        rows.append({"espn_id": idx, "slot": "IR", "current": "IR", "move": "", "call": "IR", "name": r["name"],
                     "team": r.team, "opp": r.today_opp, "tip": "", "status": r.status, "prob": 0.0,
                     "fppg": r.fppg, "season_avg": r.cur_fppg, "l15_avg": r.l15_fppg,
                     "flags": news_df.at[idx, "flags"] if idx in news_df.index else [], "why": ""})
    out = pd.DataFrame(rows)
    order = {s: i for i, s in enumerate(dict.fromkeys(L.STARTING_SLOTS + ["BE", "IR"]))}
    return out.assign(_o=out.slot.map(order)).sort_values(["_o", "fppg"], ascending=[True, False]) \
              .drop(columns="_o").reset_index(drop=True)


def build_alerts(lineup, calls, moves, news_df, mine):
    """The short to-do list at the top of the dashboard."""
    alerts = []
    moves_in = lineup[lineup.move.str.startswith("Move in")]
    if len(moves_in) or len(lineup[lineup.move == "Move to bench"]):
        level = "high"
        text = "; ".join(filter(None, [
            "Move in: " + ", ".join(f"{x['name']} ({x.slot})" for _, x in moves_in.iterrows()) if len(moves_in) else "",
            "Move to bench: " + ", ".join(lineup[lineup.move == "Move to bench"].name) if (lineup.move == "Move to bench").any() else ""]))
        alerts.append({"level": level, "text": f"Lineup: {text}"})
    for _, c in calls[calls.call.isin(["Activate", "Move to IR", "Drop"])].iterrows() if len(calls) else []:
        alerts.append({"level": "high", "text": f"{c.call}: {c['name']} ({c.why})"})
    for _, m in moves.iterrows() if len(moves) else []:
        drop = f", drop {m['drop']}" if m["drop"] not in ("-", "(open spot)") else ""
        games = round(m.games_week)
        alerts.append({"level": "med", "text": f"{m.move}: {m['add']}{drop} (+{m.gain:.0f} pts; "
                                              f"{games} game{'' if games == 1 else 's'} this week)"})
    for pid, n in news_df[news_df.is_new].iterrows() if len(news_df) else []:
        if pid in mine.index and set(n["flags"]) & {"Ruled out", "Questionable", "Long-term", "Minutes limit"}:
            alerts.append({"level": "med", "text": f"News · {mine.at[pid, 'name']}: {n.headline}"})
    return alerts


# ---------------------------------------------------------------- trades

def _resize(team, ids, keep_ids, col):
    """Make a post-trade roster legal: drop the worst players if it's over ROSTER_SIZE.

    A roster left short keeps an open spot, which team_value counts as a waiver streamer. That way
    the trade doesn't get credit for a pickup the team could make anyway.
    """
    pool = team.pool
    ids = list(ids)
    ir_ids = [i for i in team.roster.index if team.roster.at[i, "slot"] == "IR"]
    ir_elig = [elig(pool.loc[i]) for i in ir_ids]
    while len(ids) > L.ROSTER_SIZE:
        for d in sorted((i for i in ids if i not in keep_ids), key=lambda i: pool.at[i, col]):
            trial = [i for i in ids if i != d]
            if roster_ok([elig(pool.loc[i]) for i in trial], ir_elig):
                ids = trial
                break
        else:
            return None
    if not roster_ok([elig(pool.loc[i]) for i in ids], ir_elig):
        return None
    return ids + ir_ids


def trade_ideas(me, others):
    """1-2 for 1-2 trades that add value for us and look at least even to the other manager.

    "Looks even" means the other team doesn't lose value when players are judged the way ESPN shows
    them (season average, leaning on ESPN's projection while the sample is small). That's where
    buy-low/sell-high trades come from: we value a slumping star by our blend, while they see his
    season average. Injured players count only the games we expect after they're back.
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

def build_report(players, rosters, teams, sched, period, today, cap, injury_report, fetch_news,
                 waiver_ids=(), audit=None):
    """fetch_news: callable(ids) -> {espn_id: [news items]} (see data_pull.espn.fetch_player_news)."""
    df = add_player_model(players, sched, period)
    missing = set(rosters.espn_id) - set(df.index)
    rosters = rosters[rosters.espn_id.isin(df.index)]
    rostered = set(rosters.espn_id)

    # Injuries + today's news -> availability by day -> games left
    df = injuries.add_injury_model(df, injury_report, sched, period, today)
    fa_ids = df[~df.index.isin(rostered) & (df.team != "FA")].sort_values("fppg_adj", ascending=False).index[:NEWS_FA]
    news_df = news.summarize(fetch_news(list(rostered) + list(fa_ids)))
    df = news.apply_to_today(df, news_df)
    avail = injuries.availability(df, sched, period)
    df = injuries.add_ros_games(df, avail, sched, period)

    fa = df[~df.index.isin(rostered) & (df.team != "FA")].copy()
    fa["slot"] = "FA"
    repl = replacement_level(fa)

    built = []
    for _, info in teams.iterrows():
        r = rosters[rosters.team_id == info.team_id]
        roster = df.loc[r.espn_id].copy()
        roster["slot"] = r.slot.to_numpy()
        built.append(Team(info, roster, df, cap, repl))
    me = next(t for t in built if t.info.is_mine)
    others = [t for t in built if not t.info.is_mine]

    # Cap: does the injury-aware schedule push us past it (with a safety margin)? If not, threshold = 0
    active = me.roster.index[me.roster.slot != "IR"]
    projected = me.used + projected_starts(active, avail)
    days_left = int(sched.period.max()) - period + 1
    margin = CAP_MARGIN_START * days_left / (int(sched.period.max()) - int(sched.period.min()) + 1)
    binding = projected > cap * (1 + margin)
    counted, threshold = counted_starts(me.roster, me.starts_left) if binding else (me.roster.ros_games, 0.0)
    mine = me.roster.assign(counted=counted)

    calls = injuries.injury_calls(mine, repl)
    sim = WeekSim(df, avail, period, repl, me.starts_left, waiver_ids)
    grid_rows, grid_days = week_grid(sim, mine, sched)
    moves, board = plan_moves(sim, mine, fa, set(waiver_ids))
    lineup = today_lineup(mine, threshold, news_df)

    return {
        "period": period,
        "date": today,
        "my_team": me.info,
        "cap": {"total": cap, "used": me.used, "left": me.starts_left, "projected": projected,
                "threshold": threshold, "binding": binding, "margin": margin,
                "roster_games_left": float(mine.ros_games.sum())},
        "replacement": repl,
        "alerts": build_alerts(lineup, calls, moves, news_df, mine),
        "lineup": lineup,
        "injuries": calls,
        "week": {"rows": grid_rows, "days": grid_days},
        "waivers": moves,
        "fa_board": board,
        "trades": trade_ideas(me, others),
        "roster": mine.sort_values("fppg_adj", ascending=False),
        "news": news_df,
        "players": df,
        "standings": teams.sort_values("points", ascending=False),
        "audit": audit,
        "missing": missing,
    }
