"""Render the daily report as static HTML pages: the dashboard and a run-info page."""

import json
from datetime import datetime
from html import escape

import pandas as pd

from data_pull.espn import ET
from daily.recommend import MIN_ADD_GAIN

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
.none { background:var(--line); color:var(--muted); } .move { background:var(--accent); color:var(--card); }
h3 { font-size:14px; margin:14px 0 6px; } section .callout { margin-bottom:6px; }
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
a { color:var(--accent); }
.top { display:flex; justify-content:space-between; align-items:flex-start; gap:12px; flex-wrap:wrap; }
.actions { display:flex; gap:8px; margin-top:10px; }
.btn { font:inherit; font-weight:600; font-size:14px; padding:7px 14px; border-radius:8px; border:1px solid var(--accent);
       background:var(--accent); color:var(--card); cursor:pointer; text-decoration:none; }
.btn.ghost { background:transparent; color:var(--accent); } .btn:disabled { opacity:.5; cursor:wait; }
#token-input { font:inherit; padding:7px 10px; border-radius:8px; border:1px solid var(--line); background:var(--bg);
               color:var(--ink); width:min(420px, 100%); margin:6px 8px 6px 0; }
#refresh-status { margin-top:12px; }
table.kv th { width:180px; text-transform:none; letter-spacing:0; font-size:13px; }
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


PILL = {"START": "start", "SIT": "sit", "OUT": "inj", "NO GAME": "none", "IR": "none"}


def _lineup_section(r):
    lu = r["lineup"]
    if lu is None or not len(lu):
        return '<section><h2>Today\'s lineup</h2><p class="sub">No roster loaded.</p></section>'

    def rows(part):
        out = []
        for _, x in part.iterrows():
            move = f'<span class="pill move">{escape(x.move)}</span>' if x.move else ""
            game = escape(f"{x.team} {x.opp}") if x.opp else f'<span class="sub">{escape(x.team)} · no game</span>'
            out.append([escape(x.slot), escape(x["name"]) + _status(x.status), game, escape(x.tip),
                        f'<span class="pill {PILL[x.call]}">{x.call}</span>', move, _f(x.fppg), _f(x.season_avg),
                        _f(x.l15_avg), escape(x.why)])
        return out

    headers = [("Slot", False), ("Player", False), ("Game", False), ("Tip (ET)", False), ("", False), ("ESPN", False),
               ("Proj", True), ("Season", True), ("L15", True), ("Why", "why")]
    starters, bench = lu[~lu.slot.isin(["BE", "IR"])], lu[lu.slot.isin(["BE", "IR"])]
    playing = int((starters.call == "START").sum())
    moves_in, moves_out = lu[lu.move.str.startswith("Move in")], lu[lu.move == "Move to bench"]
    if len(moves_in) or len(moves_out):
        todo = "; ".join(filter(None, [
            ("Move in: " + ", ".join(escape(f"{x['name']} ({x.slot})") for _, x in moves_in.iterrows()))
            if len(moves_in) else "",
            ("Move to bench: " + ", ".join(escape(n) for n in moves_out.name)) if len(moves_out) else ""]))
        todo = f'<div class="callout">Changes to make in ESPN. {todo}</div>'
    else:
        todo = '<div class="callout ok">Your ESPN lineup already matches. No changes needed.</div>'
    return (f'<section><h2>Today\'s lineup</h2><p class="sub">{len(starters)} starters, {playing} of them playing today '
            f'({playing} starts used). With 13 players and 10 slots, at most 3 can sit. Proj = our rest-of-season '
            'FPPG. ESPN locks each player at his tip-off.</p>' + todo
            + "<h3>Starters</h3>" + _table(headers, rows(starters))
            + "<h3>Bench</h3>" + _table(headers, rows(bench)) + "</section>")


def _gain(x):
    if pd.isna(x):
        return "–"
    cls = "gain" if x >= MIN_ADD_GAIN else "down" if x < 0 else "sub"
    return f'<span class="{cls}">{x:+.0f}</span>'


def _free_agent_section(r):
    w = r["waivers"]
    if w is None or not len(w):
        moves = ('<div class="callout ok">No free agent beats your roster by enough to bother '
                 f'(+{MIN_ADD_GAIN} rest-of-season points). Hold.</div>')
    else:
        rows = [[escape(x.move), escape(x["add"]) + _status(x.add_status), escape(x.add_team), _f(x.add_fppg),
                 _f(x.add_l15), escape(x["drop"]), _f(x.drop_fppg), _gain(x.gain)] for _, x in w.head(8).iterrows()]
        moves = "<h3>Moves worth making</h3>" + _table(
            [("Move", False), ("Add", False), ("Team", False), ("Proj", True), ("L15", True),
             ("Drop", False), ("Proj", True), ("Gain", True)], rows)

    board = r["fa_board"]
    headers = [("Player", False), ("Team", False), ("Pos", False), ("Today", False), ("Proj", True), ("Season", True),
               ("L15", True), ("Trend", True), ("Games left", True), ("% own", True), ("Best drop", False),
               ("Gain", True)]

    def rows(part):
        return [[escape(x["name"]) + _status(x.injury), escape(x.team), escape(x.eligible), escape(x.today_opp or "–"),
                 _f(x.fppg), _f(x.cur_fppg), _f(x.l15_fppg), _trend(x.trend), _f(x.ros_games, 0), _f(x.pct_owned, 0),
                 escape(x["drop"]), _gain(x.gain)] for _, x in part.iterrows()]

    best = board.sort_values("fppg_adj", ascending=False).head(15)
    hot = board[board.hot_rank.notna()].sort_values("hot_rank").head(10)
    return ('<section><h2>Free agents</h2><p class="sub">Gain = rest-of-season points from swapping him in for the '
            'best player to drop, with the games cap applied. Positions and the 4-center max are checked.</p>'
            + moves + "<h3>Best available</h3>" + _table(headers, rows(best))
            + '<h3>Hot last 15 days</h3><p class="sub">Role changes show up here first. A big L15 with a small '
              'gain means we don\'t trust the run yet.</p>' + _table(headers, rows(hot)) + "</section>")


def _trade_section(r):
    P = r["players"]
    trades = r["trades"]
    if not trades:
        return ('<section><h2>Trade ideas</h2><p class="sub">No trade today both adds value for you and looks fair '
                'on paper to the other manager.</p></section>')

    def names(ids):
        return " + ".join(escape(P.at[i, "name"]) for i in ids)

    cards = []
    for t in trades:
        ids = list(t["give_ids"]) + list(t["get_ids"])
        rows = [["Give" if i in t["give_ids"] else "Get", escape(P.at[i, "name"]) + _status(P.at[i, "injury"]),
                 escape(P.at[i, "team"]), escape(P.at[i, "eligible"]), _f(P.at[i, "fppg"]), _f(P.at[i, "cur_fppg"]),
                 _f(P.at[i, "l15_fppg"]), _f(P.at[i, "proj_fppg"]), _f(P.at[i, "ros_games"], 0)] for i in ids]
        extra = []
        if t["open_spots"] > 0:
            extra.append(f"opens {t['open_spots']} roster spot{'s' if t['open_spots'] > 1 else ''}: grab the top waiver add")
        if t["my_drop"]:
            extra.append("then drop " + names(t["my_drop"]))
        their = t["their_model_gain"]
        their_txt = ("our model says they <b>gain</b> too" if their >= 0
                     else f"our model says they lose {abs(their):.0f}")
        cards.append(f"""<div class="trade"><h3>Give {names(t["give_ids"])} → get {names(t["get_ids"])}</h3>
<div class="meta">with {escape(t["team"])}{(" (" + escape(t["owner"]) + ")") if t["owner"] else ""}{(" · " + "; ".join(extra)) if extra else ""}</div>
<div><span class="gain">+{t["my_gain"]:.0f} pts for you</span> rest of season · they see {t["their_seen_gain"]:+.0f} on paper · {their_txt}</div>
<details><summary>Players</summary>{_table([("", False), ("Player", False), ("Team", False), ("Pos", False), ("Ours", True),
                                         ("Season", True), ("L15", True), ("ESPN proj", True), ("Games left", True)], rows)}</details>
</div>""")
    return ('<section><h2>Trade ideas</h2><p class="sub">Ranked by rest-of-season points over a streamer, '
            'with the games cap applied. Each one adds value for you and looks even or better for them "on paper": '
            'season averages, leaning on ESPN projections while the sample is small. Big gaps between "Ours" and "Season" are buy-low and '
            'sell-high chances.</p>' + "".join(cards) + "</section>")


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


# ---------------------------------------------------------------- refresh button + run info
#
# GitHub Pages only serves files, so "refresh" asks GitHub Actions to rerun the workflow
# (workflow_dispatch) with a token stored in this browser only, waits for the run, then waits for
# meta.json to show the new run id before reloading.

COMMON_JS = r"""
const TOKEN_KEY = "gh_refresh_token";
const token = () => localStorage.getItem(TOKEN_KEY);
const sleep = ms => new Promise(r => setTimeout(r, ms));
const et = iso => new Date(iso).toLocaleString("en-US", {timeZone: "America/New_York", weekday: "short",
  month: "short", day: "numeric", hour: "numeric", minute: "2-digit"}) + " ET";
function gh(path, opts = {}) {
  const headers = {"Accept": "application/vnd.github+json"};
  if (token()) headers["Authorization"] = "Bearer " + token();
  return fetch(`https://api.github.com/repos/${CFG.repo}${path}`, {...opts, headers});
}
"""

REFRESH_JS = r"""
const say = html => { const el = document.getElementById("refresh-status"); el.hidden = !html; el.innerHTML = html; };
function saveToken() {
  const v = document.getElementById("token-input").value.trim();
  if (!v) return;
  localStorage.setItem(TOKEN_KEY, v);
  document.getElementById("token-box").hidden = true;
  refresh();
}
async function refresh() {
  if (!CFG.repo) { say("Refresh works on the GitHub site. Locally, run <code>python3 -m daily.run</code>."); return; }
  if (!token()) { document.getElementById("token-box").hidden = false; return; }
  const btn = document.getElementById("refresh-btn");
  btn.disabled = true;
  const started = Date.now();
  say("Starting a refresh…");
  const r = await gh(`/actions/workflows/${CFG.workflow}/dispatches`,
                     {method: "POST", body: JSON.stringify({ref: CFG.branch, inputs: {source: "dashboard"}})});
  if ([401, 403, 404].includes(r.status)) {
    localStorage.removeItem(TOKEN_KEY);
    document.getElementById("token-box").hidden = false;
    say("GitHub rejected the token. Paste a new one.");
    btn.disabled = false;
    return;
  }
  if (!r.ok) { say(`Couldn't start the refresh (GitHub said ${r.status}).`); btn.disabled = false; return; }

  let run = null;
  while (Date.now() - started < 15 * 60 * 1000) {
    await sleep(5000);
    const secs = Math.round((Date.now() - started) / 1000);
    const data = await gh(`/actions/workflows/${CFG.workflow}/runs?event=workflow_dispatch&per_page=5`)
      .then(x => x.json()).catch(() => ({}));
    run = (data.workflow_runs || []).find(x => Date.parse(x.created_at) >= started - 30000);
    if (!run || run.status !== "completed") { say(`Pulling fresh ESPN data… ${secs}s (usually 1-2 minutes)`); continue; }
    if (run.conclusion !== "success") {
      say(`Refresh failed (${run.conclusion}). <a href="${run.html_url}" target="_blank">See what went wrong</a>`);
      btn.disabled = false;
      return;
    }
    break;
  }
  // The run is done; wait until GitHub Pages serves the page it built
  for (let i = 0; i < 36; i++) {
    const m = await fetch(`meta.json?t=${Date.now()}`, {cache: "no-store"}).then(x => x.ok ? x.json() : null).catch(() => null);
    if (run && m && String(m.run_id) === String(run.id)) break;
    say("Publishing the new dashboard…");
    await sleep(5000);
  }
  location.replace(location.pathname + "?r=" + Date.now());
}
"""

HISTORY_JS = r"""
async function loadHistory() {
  const box = document.getElementById("history");
  if (!CFG.repo) { box.innerHTML = '<p class="sub">Run history appears once this runs on GitHub.</p>'; return; }
  const data = await gh(`/actions/workflows/${CFG.workflow}/runs?per_page=30`).then(x => x.json()).catch(() => null);
  const runs = (data && data.workflow_runs) || [];
  if (!runs.length) {
    box.innerHTML = '<p class="sub">Couldn\'t load run history from GitHub right now.</p>';
    document.getElementById("latest").innerHTML = '<p class="sub">Unavailable. Try again in a minute.</p>';
    return;
  }
  const state = x => x.status !== "completed" ? `<span class="pill none">${x.status.replace("_", " ")}</span>`
    : x.conclusion === "success" ? '<span class="pill start">success</span>'
    : `<span class="pill sit">${x.conclusion}</span>`;
  const mins = x => x.status === "completed" ? Math.max(1, Math.round((Date.parse(x.updated_at) - Date.parse(x.run_started_at || x.created_at)) / 60000)) + " min" : "";
  const last = name => runs.find(x => x.display_title === name);
  const card = (label, x) => `<div class="stat"><b>${x ? et(x.created_at) : "never"}</b><span>${label}${x ? " · " + state(x) : ""}</span></div>`;
  document.getElementById("latest").innerHTML =
    card("last scheduled run", last("Scheduled")) + card("last refresh-button run", last("Refresh button"));
  box.innerHTML = `<div class="scroll"><table><thead><tr><th>Started</th><th>Trigger</th><th>Result</th><th class="n">Took</th><th></th></tr></thead><tbody>` +
    runs.map(x => `<tr><td>${et(x.created_at)}</td><td>${x.display_title}</td><td>${state(x)}</td><td class="n">${mins(x)}</td>` +
                  `<td><a href="${x.html_url}" target="_blank">log</a></td></tr>`).join("") + "</tbody></table></div>";
}
loadHistory();
"""


def _cfg(meta):
    return json.dumps({"repo": meta["repo"], "branch": meta["branch"], "workflow": meta["workflow"]})


def _when(iso):
    return f"{datetime.fromisoformat(iso).astimezone(ET):%a %b %-d, %-I:%M %p} ET"


def render(report, meta):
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
<div class="top"><div><h1>{escape(title)}</h1>
<div class="sub">{when} · updated {datetime.fromisoformat(meta["built_at"]):%-I:%M %p} ET · {escape(meta["trigger"])}</div></div>
<div class="actions"><button id="refresh-btn" class="btn" onclick="refresh()">↻ Refresh</button>
<a class="btn ghost" href="meta.html">Run info</a></div></div>
<div id="refresh-status" class="callout" hidden></div>
<section id="token-box" hidden><h2>Connect the refresh button (once per device)</h2>
<p class="sub">The button asks GitHub to rerun the morning job, so this browser needs a GitHub token that can start it.
<a href="https://github.com/settings/personal-access-tokens/new" target="_blank">Create a fine-grained token</a>.
Under <b>Repository access</b> pick only <code>{escape(meta["repo"] or "this repo")}</code>, then under
<b>Permissions → Actions</b> choose <b>Read and write</b>. The token is saved only in this browser.</p>
<input id="token-input" type="password" placeholder="github_pat_…" autocomplete="off">
<button class="btn" onclick="saveToken()">Save and refresh</button></section>
{_lineup_section(report)}
{_free_agent_section(report)}
{_cap_section(report)}
{_trade_section(report)}
{_roster_section(report)}
{warn}
<footer>Proj = rest-of-season fantasy points per game under your league's scoring: a blend of ESPN's projection,
this season, the last 15 days and last season. Knobs are at the top of <code>daily/recommend.py</code>.
<a href="meta.html">Run info</a></footer>
</main><script>const CFG = {_cfg(meta)};{COMMON_JS}{REFRESH_JS}</script></body></html>"""


def render_meta(meta):
    run = (f'<a href="{escape(meta["run_url"])}" target="_blank">#{escape(str(meta["run_id"]))}</a>'
           if meta["run_url"] else "–")
    rows = [["Built", escape(_when(meta["built_at"]))], ["Trigger", escape(meta["trigger"])], ["GitHub run", run],
            ["ESPN data pulled", escape(_when(meta["espn_pulled_at"]))],
            ["Scoring period", escape(str(meta["period"]))], ["Team", escape(meta["team"])],
            ["Code version", escape(meta["sha"] or "local")]]
    info = "".join(f"<tr><th>{k}</th><td>{v}</td></tr>" for k, v in rows)
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Run info</title><style>{CSS}</style></head>
<body><main>
<div class="top"><div><h1>Run info</h1><div class="sub">When the dashboard was last rebuilt, and why</div></div>
<div class="actions"><a class="btn ghost" href="./">← Dashboard</a></div></div>
<section><h2>Latest runs</h2><div class="cap" id="latest"><div class="stat"><b>…</b><span>loading from GitHub</span></div></div>
<p class="sub">Scheduled runs start around 7:30 AM ET (GitHub can start them late). Refresh-button runs are the ones you
start from the dashboard.</p></section>
<section><h2>This dashboard</h2><div class="scroll"><table class="kv">{info}</table></div></section>
<section><h2>Recent runs</h2><div id="history"><p class="sub">Loading…</p></div></section>
</main><script>const CFG = {_cfg(meta)};{COMMON_JS}{HISTORY_JS}</script></body></html>"""
