"""Latest news per player: newest ESPN fantasy (Rotowire) blurb, how old it is, and keyword flags.

Game-status flags (Ruled out / Questionable / Will play) come from the latest headline only, so an old
"ruled out" doesn't stick. The rest come from the last two days of news. Status news published today
also updates today's chance of playing, since it usually lands after the morning injury report.
"""

import re
from datetime import datetime, timedelta

import pandas as pd

from data_pull.espn import ET

NEW_HOURS = 18      # news this fresh gets a NEW badge
FLAG_DAYS = 2       # flags come from news this recent
FLAGS = [
    ("Ruled out", re.compile(r"ruled out|will not play|won't play|will miss|(?<!not )out for (?:\w+day|the game)|sidelined", re.I)),
    ("Questionable", re.compile(r"questionable|game-time decision|uncertain to play", re.I)),
    ("Will play", re.compile(r"will play|expected to play|cleared to play|(?<!un)available (?:for|to play)|will return", re.I)),
    ("Minutes limit", re.compile(r"minutes restriction|minutes limit|limited minutes", re.I)),
    ("Starting", re.compile(r"will start|(?:enter|join)\w* the starting lineup|promoted to the starting|draw the start", re.I)),
    ("Long-term", re.compile(r"surgery|season-ending|indefinitely|(?:several|multiple|two|three|four|five|six|\d+)"
                            r"(?:-to-\w+)? weeks", re.I)),
    ("Suspended", re.compile(r"suspend", re.I)),
    ("Traded", re.compile(r"\btraded\b|acquired (?:him|.* in a trade)", re.I)),
]
STATUS_FLAGS = {"Ruled out", "Questionable", "Will play"}
# "will not undergo surgery", "avoided surgery": don't flag those as long-term
NEGATED = re.compile(r"\b(?:no|not|won't|avoid\w*|without)\b[^.;]{0,30}?surgery", re.I)


def _age(published, now):
    hours = (now - published).total_seconds() / 3600
    return f"{hours:.0f}h ago" if hours < 36 else f"{hours / 24:.0f}d ago"


def summarize(news, now=None):
    """One row per player: headline, story, age, is_new, flags (list), plus today's ruled-out / will-play."""
    now = now or datetime.now(ET)
    rows = []
    for pid, items in news.items():
        if not items:
            continue
        latest = items[0]
        recent = [i for i in items if now - i["published"] < timedelta(days=FLAG_DAYS)]
        text = NEGATED.sub("", " ".join(i["headline"] + " " + i["story"] for i in recent))
        headline = latest["headline"] if recent else ""
        flags = [name for name, pat in FLAGS
                 if (name in STATUS_FLAGS and pat.search(headline)) or (name not in STATUS_FLAGS and pat.search(text))]
        today_text = latest["headline"] if latest["published"].date() == now.date() else ""
        rows.append({
            "espn_id": pid, "headline": latest["headline"], "story": latest["story"],
            "published": latest["published"], "age": _age(latest["published"], now),
            "is_new": now - latest["published"] < timedelta(hours=NEW_HOURS), "flags": flags,
            "ruled_out_today": bool(FLAGS[0][1].search(today_text)),
            "will_play_today": bool(FLAGS[2][1].search(today_text)) and not FLAGS[0][1].search(today_text),
        })
    return pd.DataFrame(rows, columns=["espn_id", "headline", "story", "published", "age", "is_new", "flags",
                                       "ruled_out_today", "will_play_today"]).set_index("espn_id")


def apply_to_today(df, news_df):
    """Today's news beats the morning status: ruled out -> 0, will play -> at least 0.9."""
    df = df.copy()
    if not len(news_df):
        return df
    out = df.index.isin(news_df.index[news_df.ruled_out_today])
    play = df.index.isin(news_df.index[news_df.will_play_today]) & (df.today_prob > 0) & ~out
    df.loc[out, "today_prob"] = 0.0
    df.loc[play, "today_prob"] = df.loc[play, "today_prob"].clip(lower=0.9)
    return df
