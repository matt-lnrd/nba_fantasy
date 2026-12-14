# Ball My Children: fantasy basketball tools

- `analysis/fantasy_analysis.ipynb`: the draft model and live draft helper
- `daily/`: the daily job. It builds a dashboard with today's lineup, the week plan, injuries, pickups, a season
  audit and trade ideas.
- `data_pull/`: ESPN API access and league settings

## Daily dashboard

Twice a day (about 7:30 AM and 5:30 PM ET) a GitHub Action pulls ESPN data, scores everything with our league's
settings, and publishes `index.html` to GitHub Pages:
- rosters, projections, and season / last-15-day / last-season stats
- ESPN's injury report (expected return dates) and each player's latest fantasy news
- the NBA schedule, and every team's daily lineups so far

The 5:30 PM run is the pre-game check: it catches injury news posted after the morning. It costs nothing: Actions and
Pages are free for a public repo.

**How it decides**

| Module | What it does |
|---|---|
| [daily/form.py](daily/form.py) | Player value from game logs ([daily/gamelogs.py](daily/gamelogs.py)): points per minute (this season, pulled toward ESPN's preseason projection while the sample is small) × expected minutes (recent games count most, so role changes show fast). Also each opponent's points allowed (matchups), back-to-back rest habits, and with/without splits for injured teammates (shown as context). |
| [daily/injuries.py](daily/injuries.py) | When each injured player is back (report date, or a default by status). Durability = share of his team's games he plays. Together they give the chance he plays each remaining day. |
| [daily/news.py](daily/news.py) | Latest Rotowire blurb per player, with flags (Ruled out, Questionable, Minutes limit, Starting…). Today's status news updates today's chance of playing. |
| [daily/recommend.py](daily/recommend.py) | Puts it together: player values, daily expected points (matchups), flags (role change, Rising % rostered from [daily/ownership.py](daily/ownership.py), rests on back-to-backs). The games cap: ESPN's real starts used plus the projection; you only bench to save starts if it clearly binds. Today's lineup: everyone likely to play starts, best first. Trade ideas. |
| [daily/planner.py](daily/planner.py) | Simulates the next 7 days of lineups to find idle starting slots, then plans up to 3 pickups. Each is scored on this week's extra starts plus value after the week; a long-run pickup must also be 2+ pts per game better than who it replaces (smaller edges are model noise). |
| [daily/audit.py](daily/audit.py) | Rebuilds every team's daily lineups from ESPN: points left on the bench, idle slots, injured starters, and a 14-day backtest of the current rules. |

Tuning knobs are at the top of each module.

**Checking the model.** `python3 -m daily.calibrate` backtests the player model out of sample: standing on
past dates, it predicts each player's next games and compares against ESPN's projection, season averages
and the old blend, fits the knobs in `daily/form.py` on earlier dates and scores them on a later holdout.
It also tests the teammate, matchup and back-to-back adjustments. Results go to [docs/model.md](docs/model.md).
Re-run it every few weeks and update the knobs if the fitted values move.

### Run it locally

```sh
cp .env.example .env        # paste in your ESPN_S2 and SWID cookies
pip3 install -r requirements.txt
python3 -m daily.run --open
```

### Put it on GitHub (one time)

1. On github.com, click **New repository**. Name it (e.g. `nba-fantasy`), make it **Public** (free Pages
   needs that), and don't add a README. Then push this folder:
   ```sh
   git init -b main
   git add .
   git commit -m "Daily fantasy dashboard"
   git remote add origin https://github.com/<your-username>/nba-fantasy.git
   git push -u origin main
   ```
   `.env` is git-ignored, so your cookies never leave your Mac.
2. Repo **Settings → Secrets and variables → Actions**:
   - Secrets: `ESPN_S2`, `SWID` (same values as your `.env`)
   - Variable (optional): `MY_TEAM_ID`
3. **Settings → Pages → Build and deployment → Source: GitHub Actions.**
4. **Actions → Daily moves → Run workflow** once to test. The dashboard is then at
   `https://<your-username>.github.io/nba-fantasy/`. Bookmark it on your phone.

After that it rebuilds every day around 7:30 AM and 5:30 PM ET, and whenever you push code. If a run fails
(usually expired ESPN cookies), GitHub emails you; paste fresh cookies into the secrets.

### Refresh button

**↻ Refresh** on the dashboard reruns the job, e.g. right after a trade or waiver move. It takes 1-2
minutes, then the page reloads with your current roster. The first time on each device, it asks for a
GitHub token. That token is saved only in that browser:
[create a fine-grained token](https://github.com/settings/personal-access-tokens/new), choose
**Only select repositories →** this repo, and under **Permissions → Actions** pick **Read and write**.

**Run info** (top right) shows when the dashboard was built and what triggered it: scheduled run,
refresh button, or code update. It also lists recent runs with links to their logs.
