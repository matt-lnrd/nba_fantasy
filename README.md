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

### Set up the daily job (one time)

1. Create a **public** GitHub repo and push this folder to it. `.env` is git-ignored, so your cookies stay local.
2. Repo **Settings → Secrets and variables → Actions**:
   - Secrets: `ESPN_S2`, `SWID`
   - Variables (optional): `MY_TEAM_ID`, `GAMES_USED`, `GAMES_USED_DATE`
3. **Settings → Pages → Source: GitHub Actions.**
4. **Actions → Daily moves → Run workflow** once to test. The dashboard is then at
   `https://<your-username>.github.io/<repo>/`. Bookmark it on your phone.

After that it runs every morning around 7:30 ET. If a run fails (usually expired ESPN cookies), GitHub
emails you; paste fresh cookies into the secrets.
