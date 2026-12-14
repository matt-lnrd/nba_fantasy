"""ESPN-wide % rostered, saved once a day, so we can measure how fast a player is being picked up.

A fast rise usually means a new role or news the model hasn't caught yet. It's only a flag ("Rising"),
never a model input: ownership follows the same box scores we already use, plus hype.
"""

import json
from datetime import timedelta

import pandas as pd

from data_pull.espn import DATA_DIR

CACHE_DIR = DATA_DIR / "ownership"
LOOKBACK_DAYS, MIN_LOOKBACK_DAYS = 7, 4
RISING_POINTS = 5.0        # % rostered gained over ~a week
RISING_ESPN_POINTS = 1.5   # fallback before we have a week of history: ESPN's own recent change
MIN_OWNED = 2.0            # ignore deep-bench noise


def save_snapshot(players, today):
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    snap = players.set_index("espn_id").pct_owned.dropna().round(2)
    (CACHE_DIR / f"{today.isoformat()}.json").write_text(json.dumps({str(k): v for k, v in snap.items()}))


def add_trend(df, today):
    """own_7d (change in % rostered over ~a week, or NaN without history), own_days, rising (bool)."""
    df = df.copy()
    past = sorted(p for p in CACHE_DIR.glob("*.json")
                  if MIN_LOOKBACK_DAYS <= (today - pd.Timestamp(p.stem).date()).days <= LOOKBACK_DAYS + 3)
    target = today - timedelta(days=LOOKBACK_DAYS)
    if past:
        snap = min(past, key=lambda p: abs((pd.Timestamp(p.stem).date() - target).days))
        old = {int(k): v for k, v in json.loads(snap.read_text()).items()}
        df["own_7d"] = df.pct_owned - df.index.map(old).astype(float)
        df["own_days"] = (today - pd.Timestamp(snap.stem).date()).days
        df["rising"] = (df.own_7d >= RISING_POINTS) & (df.pct_owned >= MIN_OWNED)
    else:
        df["own_7d"], df["own_days"] = float("nan"), 0
        df["rising"] = (df.own_change.fillna(0) >= RISING_ESPN_POINTS) & (df.pct_owned >= MIN_OWNED)
    return df
