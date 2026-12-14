"""Fit and check the form model out of sample: python -m daily.calibrate  (writes docs/model.md)

The question every knob answers: standing on a past date, using only what was known then, how well do we
predict a player's fantasy points per game over his next games? Knobs are fit on earlier cutoff dates
("tune") and judged on a later one nobody fit to ("holdout"), against simple baselines and the blend
the dashboard used before (45% preseason projection, 35% season, 10% last 15 days, 10% last season).

Also checked:
  teammates     on player/dates where a key teammate's status changed, does the with/without adjustment
                (given who actually sat in those games, like knowing the injury report) cut the error?
  matchups      regression of per-game points (vs his own average) on the opponent's points allowed
                (leave-that-game-out), with a bootstrap over players for the uncertainty
  back-to-backs fit rest rates on last season only, then check them against this season's second nights

Caveat: ESPN's projection is fetched today. It looks like the preseason number (it hasn't tracked
in-season changes), but if ESPN revised some, the "projection" baseline gets a small unfair edge.
"""

import itertools
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from data_pull import espn
from data_pull.league_settings import LAST_SEASON, SEASON
from daily import form, gamelogs, planner, recommend

ROOT = Path(__file__).resolve().parent.parent
TUNE_CUTOFFS = [date(2026, 11, 10), date(2026, 11, 17), date(2026, 11, 24)]
HOLDOUT_CUTOFFS = [date(2026, 12, 1)]
TARGET_GAMES, MIN_TARGET_GAMES = 8, 3
SAMPLE_MIN_GP, SAMPLE_MIN_MIN = 8, 15
GRID = {"rate_hl": [8, 15, 25, 50, 1000], "rate_k": [100, 200, 300, 500, 800],
        "min_hl": [2, 3, 5, 8, 15, 1000], "min_k": [0.5, 1, 2, 4, 8]}
TAUS = [1.0, 2.0, 3.0, 5.0, 1000.0]
PRIOR_SCALES = [0.85, 0.9, 0.95, 1.0]
BOOTSTRAP = 300


def old_blend(proj, cur, cur_gp, l15, l15_gp, last, last_gp):
    """The pre-December dashboard blend, for comparison."""
    parts = [(0.45, proj, 1.0), (0.35, cur, min(cur_gp / 25, 1)), (0.10, l15, min(l15_gp / 5, 1)),
             (0.10, last, min(last_gp / 40, 1))]
    num = sum(w * r * v for w, v, r in parts if v == v and v is not None)
    den = sum(w * r for w, v, r in parts if v == v and v is not None)
    return num / den if den else np.nan


def build_cases(cur_logs, last_logs, players, prior, cutoffs):
    """One case per (player, cutoff): history before it, the next games after it, and the baselines."""
    cases = []
    last_mean = last_logs.groupby("espn_id").fp.agg(["mean", "size"])
    for pid, g in cur_logs.groupby("espn_id"):
        if pid not in prior.index:
            continue
        g = g.sort_values("date")
        for c in cutoffs:
            hist, nxt = g[g.date < c], g[g.date >= c].head(TARGET_GAMES)
            if len(hist) < 3 or len(nxt) < MIN_TARGET_GAMES:
                continue
            l15 = hist[hist.date >= c - timedelta(days=15)]
            lm, lg = (last_mean.at[pid, "mean"], last_mean.at[pid, "size"]) if pid in last_mean.index else (np.nan, 0)
            cases.append({
                "espn_id": pid, "cutoff": c, "hist": hist, "next": nxt,
                "target_fp": nxt.fp.mean(), "target_min": nxt["min"].mean(),
                "target_rate": nxt.fp.sum() / max(nxt["min"].sum(), 1),
                "proj": players.at[pid, "proj_fppg"], "season": hist.fp.mean(), "last5": hist.fp.tail(5).mean(),
                "old": old_blend(players.at[pid, "proj_fppg"], hist.fp.mean(), len(hist),
                                 l15.fp.mean() if len(l15) else np.nan, len(l15), lm, lg),
                "prior_rate": prior.at[pid, "prior_rate"], "prior_min": prior.at[pid, "prior_min"],
            })
    return cases


def _rate(case, hl, k, scale=1.0):
    h = case["hist"]
    w = form._decay(len(h), hl)
    return (case["prior_rate"] * scale * k + (w * h.fp.to_numpy()).sum()) / (k + (w * h["min"].to_numpy()).sum())


def _minutes(case, hl, k):
    m = case["hist"]["min"].to_numpy(float)
    v = form._decay(len(m), hl) * (m >= form.MIN_OUTLIER * np.median(m))
    return (case["prior_min"] * k + (v * m).sum()) / (k + v.sum())


def _err(pred, target):
    e = np.asarray(pred, float) - np.asarray(target, float)
    ok = ~np.isnan(e)
    return {"MAE": np.abs(e[ok]).mean(), "RMSE": np.sqrt((e[ok] ** 2).mean()), "bias": e[ok].mean(), "n": int(ok.sum())}


def fit_form(tune):
    """Grid search: minutes knobs on minutes error, rate knobs on points-per-minute error (minutes-weighted)."""
    tm = np.array([c["target_min"] for c in tune])
    best_min = min(itertools.product(GRID["min_hl"], GRID["min_k"]),
                   key=lambda p: np.abs(np.array([_minutes(c, *p) for c in tune]) - tm).mean())
    tr, wt = np.array([c["target_rate"] for c in tune]), tm
    best_rate = min(itertools.product(GRID["rate_hl"], GRID["rate_k"], PRIOR_SCALES),
                    key=lambda p: (np.abs(np.array([_rate(c, *p) for c in tune]) - tr) * wt).sum() / wt.sum())
    return {"rate_hl": best_rate[0], "rate_k": best_rate[1], "prior_scale": best_rate[2],
            "min_hl": best_min[0], "min_k": best_min[1]}


def score_methods(cases, params):
    t = [c["target_fp"] for c in cases]
    new = [_rate(c, params["rate_hl"], params["rate_k"], params["prior_scale"]) * _minutes(c, params["min_hl"], params["min_k"])
           for c in cases]
    return {"ESPN projection only": _err([c["proj"] for c in cases], t),
            "Season average to date": _err([c["season"] for c in cases], t),
            "Last 5 games": _err([c["last5"] for c in cases], t),
            "Old blend (before this change)": _err([c["old"] for c in cases], t),
            "New: rate x minutes": _err(new, t)}, new


def check_teammates(cur_logs, prior, cases, params):
    """Does a teammate's absence (given who actually sat, like knowing the injury report) improve the
    prediction? Two versions per tau: symmetric (boost when he sits, cut when he's back) and one-sided
    (boost only for absences not yet in his recent form). Plus where the base model misses, by situation."""
    events = {pid: set(g.event) for pid, g in cur_logs.groupby("espn_id")}
    per_cutoff = {}
    for c0 in sorted({c["cutoff"] for c in cases}):
        hist = cur_logs[cur_logs.date < c0]
        per_cutoff[c0] = (hist, form.player_form(hist, prior.loc[prior.index.isin(hist.espn_id.unique())], params))
    results, situations = {}, []
    for tau in TAUS:
        rows = []
        for c0, (hist, f) in per_cutoff.items():
            eff = form.teammate_effects(hist, f, {**params, "tau": tau})
            for c in (c for c in cases if c["cutoff"] == c0):
                e = eff[eff.espn_id == c["espn_id"]]
                if not len(e):
                    continue
                base = f.at[c["espn_id"], "form_fppg"]
                sym = one = 0.0
                for m in e.itertuples():
                    out = np.mean([ev not in events[m.mate_id] for ev in c["next"].event])
                    sym += (out - m.share_without) * m.delta
                    one += max(out - m.share_without, 0) * m.delta
                    if tau == form.TEAMMATE_TAU:
                        kind = ("just went out" if m.share_without < .5 else "out for a while") if out > .5 else \
                               ("just came back" if m.share_without > .5 else "playing")
                        situations.append({"kind": kind, "miss": c["target_min"] - f.at[c["espn_id"], "minutes"],
                                           "raw": m.raw_min})
                cap = form.TEAMMATE_CAP * base
                rows.append((base, base + np.clip(sym, -cap, cap), base + np.clip(one, -cap, cap), c["target_fp"]))
        r = np.array(rows, dtype=float).reshape(-1, 4)
        res = {}
        for name, col in (("symmetric", 1), ("one-sided", 2)):
            hit = np.abs(r[:, col] - r[:, 0]) > 0.5
            res[name] = (int(hit.sum()), np.abs(r[hit, 0] - r[hit, 3]).mean() if hit.any() else np.nan,
                         np.abs(r[hit, col] - r[hit, 3]).mean() if hit.any() else np.nan)
        results[tau] = res
    sit = pd.DataFrame(situations).groupby("kind").agg(pairs=("miss", "size"), miss=("miss", "mean"),
                                                         raw=("raw", "mean"))
    return results, sit


def fit_matchup(cur_logs):
    """Per-game fp vs his own average (that game left out), regressed on the opponent's allowed index."""
    g = cur_logs[cur_logs["min"] >= 20].copy()
    tot = g.groupby("espn_id").fp.agg(["sum", "size"])
    g = g[g.espn_id.map(tot["size"]) >= 8]
    g["avg_loo"] = (g.espn_id.map(tot["sum"]) - g.fp) / (g.espn_id.map(tot["size"]) - 1)
    idx = {ev: form.team_points_allowed(cur_logs, exclude_event=ev)[0] for ev in g.event.unique()}
    g["x"] = [idx[e].get(o, 1.0) - 1 for e, o in zip(g.event, g.opp_id)]
    g["y"] = g.fp / g.avg_loo - 1
    def beta(d):
        return (d.x * d.y).sum() / (d.x ** 2).sum()
    b = beta(g)
    ids = g.espn_id.unique()
    rng = np.random.default_rng(0)
    groups = dict(tuple(g.groupby("espn_id")))
    boots = [beta(pd.concat([groups[i] for i in rng.choice(ids, len(ids))])) for _ in range(BOOTSTRAP)]
    spread = form.team_points_allowed(cur_logs)[0]
    return {"beta": b, "ci": (np.percentile(boots, 5), np.percentile(boots, 95)), "games": len(g),
            "index_min": spread.min(), "index_max": spread.max()}


def check_b2b(logs, scheds, abbrev):
    """Fit on last season, test on this season's second nights."""
    fit = form.b2b_counts(logs[logs.season == LAST_SEASON], scheds, abbrev)
    test = form.b2b_counts(logs[logs.season == SEASON], scheds, abbrev)
    pred, league_last = form.b2b_rest(fit)
    t = test[test.b2b_n >= 4]
    obs = (t.b2b_miss / t.b2b_n - t.oth_miss / t.oth_n.clip(lower=1))
    both = pd.DataFrame({"pred": pred, "obs": obs}).dropna()
    hi = both[both.pred >= 0.10]
    tot = test.sum()
    return {"league_last": league_last, "league_this": tot.b2b_miss / tot.b2b_n - tot.oth_miss / tot.oth_n,
            "players": len(both), "corr": both.pred.corr(both.obs),
            "flagged": len(hi), "flagged_pred": hi.pred.mean() if len(hi) else np.nan,
            "flagged_obs": hi.obs.mean() if len(hi) else np.nan,
            "rest_obs": both[both.pred < 0.10].obs.mean()}


def _table(rows, cols):
    head = "| " + " | ".join(cols) + " |\n|" + "---|" * len(cols) + "\n"
    return head + "".join("| " + " | ".join(r) + " |\n" for r in rows)


def main():
    abbrev = espn.fetch_pro_teams()
    players = espn.parse_players(espn.fetch_players_raw(), abbrev).set_index("espn_id")
    sample = players[(players.cur_gp >= SAMPLE_MIN_GP) & (players.cur_min >= SAMPLE_MIN_MIN)]
    print(f"Fetching game logs for {len(sample)} players...")
    logs, failed = gamelogs.fetch_logs(sample.index)
    print(f"  {len(logs)} games; {len(failed)} players failed")
    cur, last = logs[logs.season == SEASON], logs[logs.season == LAST_SEASON]
    prior = form.priors(sample)

    tune = build_cases(cur, last, sample, prior, TUNE_CUTOFFS)
    hold = build_cases(cur, last, sample, prior, HOLDOUT_CUTOFFS)
    params = fit_form(tune)
    print("Fitted:", params)
    tune_scores, _ = score_methods(tune, params)
    hold_scores, hold_pred = score_methods(hold, params)

    # Where minutes moved (role changes), the case that matters most for pickups
    moved = [k for k, c in enumerate(hold) if len(c["hist"]) >= 8
             and abs(c["hist"]["min"].tail(5).mean() - c["hist"]["min"].head(len(c["hist"]) - 5).mean()) >= form.ROLE_DELTA]
    sub = [hold[k] for k in moved]
    moved_scores, _ = score_methods(sub, params) if sub else ({}, [])

    tm, sit = check_teammates(cur, prior, tune + hold, params)
    mu = fit_matchup(cur)
    scheds = {SEASON: espn.fetch_schedule(SEASON), LAST_SEASON: espn.fetch_schedule(LAST_SEASON)}
    bb = check_b2b(logs, scheds, abbrev)

    def score_rows(s):
        return [[k, f"{v['MAE']:.2f}", f"{v['RMSE']:.2f}", f"{v['bias']:+.2f}", str(v["n"])] for k, v in s.items()]

    cols = ["Method", "MAE", "RMSE", "Bias", "Cases"]
    doc = f"""# How players are valued, and how well it works

Generated by `python -m daily.calibrate` on {date.today():%b %-d, %Y}. Re-run it every few weeks: the
knobs in `daily/form.py` should match the fitted values here.

## Base value: fantasy points per game played = points per minute x minutes

- **Points per minute** is a skill that moves slowly: a recency-weighted average (half-life
  **{params['rate_hl']} games**), shrunk toward ESPN's preseason projection, which counts as
  **{params['rate_k']} minutes** of evidence and scaled by **{params['prior_scale']}** (ESPN's
  projections ran high). The preseason guess fades as real minutes pile up.
- **Minutes** is the role, and it moves fast: half-life **{params['min_hl']} games**, prior worth
  **{params['min_k']} games**. Games he left early don't count.

Sample: {len(sample)} players with {SAMPLE_MIN_GP}+ games and {SAMPLE_MIN_MIN}+ minutes. Each case = a player
on a cutoff date, predicting the average of his next {TARGET_GAMES} games (at least {MIN_TARGET_GAMES})
from what was known before that date.

Fit on cutoffs {", ".join(f"{d:%b %-d}" for d in TUNE_CUTOFFS)}:

{_table(score_rows(tune_scores), cols)}
**Holdout** (cutoff {", ".join(f"{d:%b %-d}" for d in HOLDOUT_CUTOFFS)}, not used for fitting):

{_table(score_rows(hold_scores), cols)}
Holdout cases where his minutes moved {form.ROLE_DELTA:.0f}+ over his last 5 games (role changes):

{_table(score_rows(moved_scores), cols) if moved_scores else "_none_"}

## Teammate absences

For each key teammate (base {form.TEAMMATE_MIN_FPPG}+ fppg): the player's minutes without him minus his
last {form.TEAMMATE_WITH_RECENT} games with him, shrunk toward 0 by its noise (shrink = tau² / (tau² + noise²);
tau, in minutes, is the spread of real effects), times his points per minute. Checked given who actually
sat in the next games (as if we knew the injury report), on cases where it moves the prediction 0.5+ pts:

{_table([[f"{t:g}" if t < 1000 else "no shrink"] + [x for k in ("symmetric", "one-sided") for x in (str(v[k][0]), f"{v[k][1]:.2f}", f"{v[k][2]:.2f}")] for t, v in tm.items()], ["tau", "Cases", "MAE base", "MAE symmetric", "Cases", "MAE base", "MAE one-sided"])}
Where the base model misses on minutes (actual - predicted, next games), by teammate situation:

{_table([[k, str(int(r.pairs)), f"{r.miss:+.2f}", f"{r.raw:+.2f}"] for k, r in sit.iterrows()], ["Situation", "Player/teammate pairs", "Base model miss (min)", "Raw with/without split (min)"])}
**Verdict: not in the player values (`TEAMMATE_IN_VALUE = {form.TEAMMATE_IN_VALUE}`).** Neither version beats
the base model: minutes with a 5-game half-life pick up a new role within a few games, and players who
gained a role mostly kept it when the teammate came back. The only consistent signal is a small bump right
after a key teammate goes out. The dashboard still shows the splits as context. Re-check as the sample grows.

## Opponent matchups

Per game: (fantasy points / his average in his other games - 1) regressed on (opponent's points allowed
per game / league average - 1), leaving that game out of the opponent's average. {mu['games']} games with 20+ minutes.

- beta = **{mu['beta']:.2f}** (90% bootstrap interval over players: {mu['ci'][0]:.2f} to {mu['ci'][1]:.2f})
- Teams' points-allowed index runs {mu['index_min']:.3f} to {mu['index_max']:.3f}, so the effect is about
  {100 * mu['beta'] * (mu['index_min'] - 1):+.1f}% to {100 * mu['beta'] * (mu['index_max'] - 1):+.1f}%, capped at +-{100 * form.MATCHUP_CAP:.0f}%.

## Back-to-backs

Extra miss rate on the second night of a back-to-back (vs his other games; long injury absences left out):
league-wide {100 * bb['league_last']:.1f}% last season, {100 * bb['league_this']:.1f}% this season so far.

Fit on last season only, tested on this season ({bb['players']} players with 4+ second nights):
correlation {bb['corr']:.2f}. Players we'd flag (10%+ predicted): {bb['flagged']}, predicted
{100 * bb['flagged_pred']:.0f}% vs observed {100 * bb['flagged_obs']:.0f}% extra; everyone else observed
{100 * bb['rest_obs']:.0f}%.

## From estimates to decisions

- A player's value is uncertain by a few points per game (holdout MAE above is per player, over ~8 games,
  and includes game-to-game luck). So a pickup that pays off mostly after this week must beat the player
  it replaces by **{planner.MIN_FPPG_EDGE:.0f}+ fantasy points per game** (`MIN_FPPG_EDGE` in `daily/planner.py`).
  Smaller edges are noise, and acting on them just churns the roster. Moves that win this week (more games,
  filling idle slots) are judged on the week simulation and don't need the edge.
- The Celtics tiebreaker (+{recommend.CELTICS_BONUS_FPPG} fppg) breaks ties but can't force a move on its own.

## Ownership trend

Not a model input, just a flag: ESPN-wide % rostered rising fast usually means a new role or news the
model hasn't seen yet. Shown as "Rising" on the free agent board.
"""
    out = ROOT / "docs" / "model.md"
    out.parent.mkdir(exist_ok=True)
    out.write_text(doc)
    print(doc)
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
