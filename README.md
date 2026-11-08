# Ball My Children: fantasy basketball tools

- `analysis/fantasy_analysis.ipynb`: the draft model and live draft helper
- `daily/`: the morning job. It builds a dashboard with today's start/sit calls, trade ideas and waiver moves.
- `data_pull/`: ESPN API access and league settings

## Daily dashboard

Every morning a GitHub Action pulls ESPN data (rosters, projections, season / last-15-day / last-season
stats, injuries, today's NBA schedule), scores everything with our league's settings, and publishes
`index.html` to GitHub Pages. It costs nothing: Actions and Pages are free for a public repo.

**How it decides.** Each team gets a season cap of 77 starts per starting slot (770 total). Once your roster has more
games left than starts left, only per-game quality matters, so the job:
- starts today's players above the cap threshold (the FPPG of your marginal game under the cap) in a legal lineup, and sits the rest to save the start
- values every move as rest-of-season points over a waiver streamer, with the cap applied
- suggests 1-2 for 1-2 trades that help you and look even or better *on paper* to the other manager (season averages, leaning on ESPN projections early in the season). These are the buy-low/sell-high spots.

Tuning knobs are at the top of [daily/recommend.py](daily/recommend.py).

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
   - Variables (optional): `MY_TEAM_ID`, `GAMES_USED`, `GAMES_USED_DATE`
3. **Settings → Pages → Build and deployment → Source: GitHub Actions.**
4. **Actions → Daily moves → Run workflow** once to test. The dashboard is then at
   `https://<your-username>.github.io/nba-fantasy/`. Bookmark it on your phone.

After that it rebuilds every morning around 7:30 ET, and whenever you push code. If a run fails
(usually expired ESPN cookies), GitHub emails you; paste fresh cookies into the secrets.

### Refresh button

**↻ Refresh** on the dashboard reruns the job, e.g. right after a trade or waiver move. It takes 1-2
minutes, then the page reloads with your current roster. The first time on each device, it asks for a
GitHub token. That token is saved only in that browser:
[create a fine-grained token](https://github.com/settings/personal-access-tokens/new), choose
**Only select repositories →** this repo, and under **Permissions → Actions** pick **Read and write**.

**Run info** (top right) shows when the dashboard was built and what triggered it: scheduled run,
refresh button, or code update. It also lists recent runs with links to their logs.
