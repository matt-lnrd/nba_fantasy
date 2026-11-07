"""Render the daily report as a single static HTML page (no JS, works on a phone)."""

from datetime import datetime
from html import escape

import pandas as pd

from data_pull.espn import ET

CSS = """
:root { --bg:#f6f7f9; --card:#fff; --ink:#1b1f24; --muted:#667085; --line:#e4e7ec;
        --good:#067647; --good-bg:#dcfae6; --bad:#b42318; --bad-bg:#fee4e2; --warn:#b54708; --warn-bg:#fef0c7;
        --accent:#175cd3; }
@media (prefers-color-scheme: dark) {
  :root { --bg:#0f1115; --card:#171a21; --ink:#e6e8ec; --muted:#98a2b3; --line:#2a2f3a;
          --good:#75e0a7; --good-bg:#053321; --bad:#fda29b; --bad-bg:#55160c; --warn:#fec84b; --warn-bg:#4e1d09;
          --accent:#84adff; }
}
* { box-sizing:border-box; }
body { margin:0; background:var(--bg); color:var(--ink); font:15px/1.45 -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; }
main { max-width:1000px; margin:0 auto; padding:16px; }
h1 { font-size:22px; margin:8px 0 2px; } h2 { font-size:17px; margin:0 0 10px; }
.sub { color:var(--muted); font-size:13px; }
section { background:var(--card); border:1px solid var(--line); border-radius:12px; padding:14px 16px; margin:14px 0; }
.scroll { overflow-x:auto; }
table { border-collapse:collapse; width:100%; font-size:14px; }
th, td { padding:6px 8px; border-bottom:1px solid var(--line); text-align:left; white-space:nowrap; }
th { color:var(--muted); font-weight:600; font-size:12px; text-transform:uppercase; letter-spacing:.03em; }
td.n, th.n { text-align:right; font-variant-numeric:tabular-nums; }
td.why { white-space:normal; color:var(--muted); min-width:180px; }
.pill { display:inline-block; padding:1px 8px; border-radius:999px; font-size:12px; font-weight:700; }
.start { background:var(--good-bg); color:var(--good); } .sit { background:var(--bad-bg); color:var(--bad); }
.inj { background:var(--warn-bg); color:var(--warn); }
.up { color:var(--good); } .down { color:var(--bad); }
.cap { display:flex; gap:12px; flex-wrap:wrap; margin:6px 0 10px; }
.stat { flex:1 1 140px; border:1px solid var(--line); border-radius:10px; padding:8px 12px; }
.stat b { display:block; font-size:20px; } .stat span { color:var(--muted); font-size:12px; }
.callout { padding:10px 12px; border-radius:10px; background:var(--warn-bg); color:var(--warn); font-weight:600; }
.callout.ok { background:var(--good-bg); color:var(--good); }
.trade { border:1px solid var(--line); border-radius:10px; padding:10px 12px; margin:10px 0; }
.trade h3 { margin:0 0 4px; font-size:15px; } .trade .meta { font-size:13px; color:var(--muted); margin-bottom:6px; }
.gain { font-weight:700; color:var(--good); }
details { margin-top:8px; } summary { cursor:pointer; color:var(--accent); }
footer { color:var(--muted); font-size:12px; margin:20px 0 40px; }
"""


def _f(x, digits=1, signed=False):
    if x is None or pd.isna(x):
        return "–"
    return f"{x:+.{digits}f}" if signed else f"{x:.{digits}f}"


def _status(s):
    return "" if s in (None, "ACTIVE") or pd.isna(s) else f' <span class="pill inj">{escape(s.replace("_", " ").title())}</span>'


def _trend(x):
    if pd.isna(x):
        return "–"
    cls = "up" if x >= 3 else "down" if x <= -3 else ""
    return f'<span class="{cls}">{x:+.1f}</span>'


def _table(headers, rows):
    """headers: list of (label, kind) where kind is True for numeric, False for text, or a CSS class;
    rows: list of lists of pre-rendered cell HTML."""
    cls = ["n" if k is True else "" if k is False else k for _, k in headers]
    th = "".join(f'<th class="{c}">{escape(h)}</th>' for (h, _), c in zip(headers, cls))
    body = "".join("<tr>" + "".join(f'<td class="{c}">{v}</td>' for c, v in zip(cls, r)) + "</tr>" for r in rows)
    return f'<div class="scroll"><table><thead><tr>{th}</tr></thead><tbody>{body}</tbody></table></div>'


def _cap_section(r):
    c = r["cap"]
    est = " (est.)"
    if c["binding"]:
        msg = (f'The cap binds: your roster has ~{c["roster_games_left"]:.0f} games left but only ~{c["left"]:.0f} starts. '
               f'Sit anyone projected under <b>{c["threshold"]:.1f} FPPG</b> so the start goes to a better player later.')
        box = f'<div class="callout">{msg}</div>'
    else:
        box = ('<div class="callout ok">The cap isn\'t binding. Start everyone who plays: '
               'every game you start adds points.</div>')
    if c["anchor"]:
        note = (f'<p class="sub">Starts used = {c["anchor"][0]:.0f} from ESPN\'s <i>View Game Maximums</i> '
                f'(scoring period {c["anchor"][1]}), plus an estimate for the days since.</p>')
    else:
        note = ('<p class="sub">"Starts used" is estimated from your current roster\'s games. To make it exact, set '
                '<code>GAMES_USED</code> (the total from ESPN\'s <i>View Game Maximums</i>) and '
                '<code>GAMES_USED_DATE</code> (the day you read it).</p>')
    return f"""<section><h2>Season games cap</h2>
<div class="cap">
  <div class="stat"><b>{c["used"]:.0f} / {c["total"]:.0f}</b><span>starts used{est}</span></div>
  <div class="stat"><b>{c["left"]:.0f}</b><span>starts left</span></div>
  <div class="stat"><b>{c["roster_games_left"]:.0f}</b><span>games left on your roster</span></div>
  <div class="stat"><b>{r["replacement"]:.1f}</b><span>waiver streamer FPPG</span></div>
</div>{box}{note}</section>"""


def _lineup_section(r):
    lu = r["lineup"]
    if lu is None or not len(lu):
        return '<section><h2>Today\'s lineup</h2><p class="sub">None of your players has a game today.</p></section>'
    rows = []
    for _, x in lu.iterrows():
        pill = f'<span class="pill {"start" if x.call == "START" else "sit"}">{x.call}</span>'
        rows.append([pill, escape(x.slot), escape(x["name"]) + _status(x.status), escape(f"{x.team} {x.opp}"),
                     escape(x.tip), _f(x.fppg), _f(x.season_avg), _f(x.l15_avg), escape(x.why)])
    headers = [("", False), ("Slot", False), ("Player", False), ("Game", False), ("Tip (ET)", False),
               ("Proj", True), ("Season", True), ("L15", True), ("Why", "why")]
    html = _table(headers, rows)
    starts = int((lu.call == "START").sum())
    return (f'<section><h2>Today\'s lineup</h2><p class="sub">{starts} of your players to start today. '
            'Proj = our rest-of-season FPPG. ESPN locks each player at his tip-off.</p>' + html + "</section>")


def _trade_section(r):
    P = r["players"]
    trades = r["trades"]
    if not trades:
        return ('<section><h2>Trade ideas</h2><p class="sub">No trade today both adds value for you and looks fair '
                'by ESPN\'s season averages.</p></section>')

    def names(ids):
        return " + ".join(escape(P.at[i, "name"]) for i in ids)

    cards = []
    for t in trades:
        ids = list(t["give_ids"]) + list(t["get_ids"])
        rows = [["Give" if i in t["give_ids"] else "Get", escape(P.at[i, "name"]) + _status(P.at[i, "injury"]),
                 escape(P.at[i, "team"]), escape(P.at[i, "eligible"]), _f(P.at[i, "fppg"]), _f(P.at[i, "cur_fppg"]),
                 _f(P.at[i, "l15_fppg"]), _f(P.at[i, "proj_fppg"]), _f(P.at[i, "ros_games"], 0)] for i in ids]
        extra = []
        if t["my_add"]:
            extra.append("then add " + names(t["my_add"]))
        if t["my_drop"]:
            extra.append("then drop " + names(t["my_drop"]))
        their = t["their_model_gain"]
        their_txt = ("our model says they <b>gain</b> too" if their >= 0
                     else f"our model says they lose {abs(their):.0f}")
        cards.append(f"""<div class="trade"><h3>Give {names(t["give_ids"])} → get {names(t["get_ids"])}</h3>
<div class="meta">with {escape(t["team"])}{(" (" + escape(t["owner"]) + ")") if t["owner"] else ""}{(" · " + "; ".join(extra)) if extra else ""}</div>
<div><span class="gain">+{t["my_gain"]:.0f} pts for you</span> rest of season · they see {t["their_seen_gain"]:+.0f} by season averages · {their_txt}</div>
<details><summary>Players</summary>{_table([("", False), ("Player", False), ("Team", False), ("Pos", False), ("Ours", True),
                                         ("Season", True), ("L15", True), ("ESPN proj", True), ("Games left", True)], rows)}</details>
</div>""")
    return ('<section><h2>Trade ideas</h2><p class="sub">Ranked by rest-of-season points over a streamer, '
            'with the games cap applied. Each one adds value for you and looks even or better for them by season '
            'averages, the numbers ESPN shows them. Big gaps between "Ours" and "Season" are buy-low and '
            'sell-high chances.</p>' + "".join(cards) + "</section>")


def _waiver_section(r):
    w = r["waivers"]
    if w is None or not len(w):
        body = '<p class="sub">No add/drop beats your roster by enough to bother. Hold.</p>'
    else:
        rows = [[escape(x.move), escape(x["add"]) + _status(x.add_status), escape(x.add_team), _f(x.add_fppg),
                 _f(x.add_l15), escape(x["drop"]), _f(x.drop_fppg), f'<span class="gain">+{x.gain:.0f}</span>']
                for _, x in w.head(10).iterrows()]
        body = _table([("Move", False), ("Add", False), ("Team", False), ("Proj", True), ("L15", True),
                       ("Drop", False), ("Proj", True), ("Gain", True)], rows)
    fa = r["free_agents"]
    fa_rows = [[escape(x["name"]) + _status(x.injury), escape(x.team), escape(x.eligible), _f(x.fppg), _f(x.cur_fppg),
                _f(x.l15_fppg), _trend(x.trend), _f(x.ros_games, 0), _f(x.pct_owned, 0)] for _, x in fa.iterrows()]
    fa_html = _table([("Player", False), ("Team", False), ("Pos", False), ("Proj", True), ("Season", True),
                      ("L15", True), ("Trend", True), ("Games left", True), ("% own", True)], fa_rows)
    return (f'<section><h2>Waiver wire</h2>{body}<details><summary>Best available free agents</summary>{fa_html}'
            '</details></section>')


def _roster_section(r):
    rows = []
    for _, x in r["roster"].iterrows():
        rows.append([escape(x.slot), escape(x["name"]) + (" ☘️" if x.celtic else "") + _status(x.injury),
                     escape(x.team), escape(x.eligible), _f(x.fppg), _f(x.cur_fppg), _f(x.l15_fppg), _trend(x.trend),
                     _f(x.proj_fppg), _f(x.ros_games, 0), _f(x.counted, 0)])
    return ('<section><h2>Your roster, rest of season</h2><p class="sub">Trend = last 15 days vs season average. '
            '"Counted" = how many of his remaining games fit under the cap.</p>'
            + _table([("Slot", False), ("Player", False), ("Team", False), ("Pos", False), ("Proj", True),
                      ("Season", True), ("L15", True), ("Trend", True), ("ESPN proj", True), ("Games left", True),
                      ("Counted", True)], rows) + "</section>")


def render(report):
    day = report["date"]
    title = f"{report['my_team'].team_name}: daily moves"
    when = f"{day:%A, %B %-d}" if day else f"scoring period {report['period']}"
    warn = ""
    if report["missing"]:
        warn = (f'<section><p class="sub">{len(report["missing"])} rostered players weren\'t in ESPN\'s player pool '
                'and were skipped.</p></section>')
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{escape(title)}</title><style>{CSS}</style></head>
<body><main>
<h1>{escape(title)}</h1>
<div class="sub">{when} · updated {datetime.now(ET):%-I:%M %p ET}</div>
{_lineup_section(report)}
{_trade_section(report)}
{_waiver_section(report)}
{_cap_section(report)}
{_roster_section(report)}
{warn}
<footer>Proj = rest-of-season fantasy points per game under your league's scoring: a blend of ESPN's projection,
this season, the last 15 days and last season. Knobs are at the top of <code>daily/recommend.py</code>.</footer>
</main></body></html>"""
