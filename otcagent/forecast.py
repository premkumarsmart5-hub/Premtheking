"""15-minute forecast: the honest version of a 'time machine'.

Direction over 5-15 minutes is close to a coin flip (your backtests: 49-52%), so this
does NOT pretend to know it. What CAN be measured:

  * range   - how far price is likely to move in the next 1..15 minutes, from current
              volatility (bands that contain the move 50% / 80% / 95% of the time)
  * check   - how often the 80% band was actually right on the recent candles
  * mood    - trend on 15m / 1h, trending vs ranging, quiet / normal / wild, session,
              and the next typical busy (news) time
Direction is shown only when a proven playbook play is firing; otherwise ~50/50.
"""
import numpy as np
import pandas as pd

from . import indicators as ind
from .forex_features import session_name

Z = {"50": 0.674, "80": 1.282, "95": 1.960}
# Typical high-impact times (UTC, weekdays). Rough guide only - not a news calendar.
def busy_times(now: pd.Timestamp):
    summer = 4 <= now.month <= 10  # approx. US/UK daylight saving
    s = 0 if summer else 1
    # local times converted to UTC: London 08:00, Europe 09:00 CET, UK 09:30, US 08:30 / 09:30 ET,
    # London fix 16:00, Fed 14:00 ET
    return [(7 + s, 0, "London open"), (7 + s, 1, "Europe data"), (8 + s, 30, "UK data"),
            (12 + s, 30, "US data"), (13 + s, 30, "US stock open"), (15 + s, 0, "London fix"),
            (18 + s, 0, "US evening news / Fed")]


def pip(asset: str) -> float:
    return 0.01 if "JPY" in asset else 0.0001


def next_busy(now: pd.Timestamp):
    best = None
    for h, m, label in busy_times(now):
        t = now.normalize() + pd.Timedelta(hours=h, minutes=m)
        if t <= now:
            t += pd.Timedelta(days=1)
        while t.dayofweek >= 5:
            t += pd.Timedelta(days=1)
        if best is None or t < best[0]:
            best = (t, label)
    return best


def forecast(df: pd.DataFrame, asset: str, horizon: int = 15, vol_window: int = 120) -> dict:
    c = df["close"].to_numpy(float)
    if len(c) < vol_window + horizon + 30:
        return None
    d = np.diff(c)
    sig = float(np.std(d[-vol_window:]))  # 1-minute volatility now
    now = float(c[-1])
    bands = []
    for h in range(1, horizon + 1):
        w = {k: z * sig * np.sqrt(h) for k, z in Z.items()}
        bands.append({"h": h, **{f"lo{k}": now - v for k, v in w.items()}, **{f"hi{k}": now + v for k, v in w.items()}})
    # self-check: on the recent candles, how often did the 80% band hold?
    s = pd.Series(d).rolling(vol_window).std().to_numpy()
    idx = np.arange(vol_window, len(c) - horizon)
    hits = np.abs(c[idx + horizon] - c[idx]) <= Z["80"] * s[idx - 1] * np.sqrt(horizon)
    coverage = float(hits.mean()) if len(idx) else None
    # mood
    long_sig = float(np.median(pd.Series(d).rolling(vol_window).std().dropna().to_numpy()))
    ratio = sig / long_sig if long_sig else 1.0
    vol_state = "quiet" if ratio < 0.75 else "wild" if ratio > 1.4 else "normal"

    def trend(minutes):
        h = df["close"].resample(f"{minutes}min").last().dropna()
        if len(h) < 8:
            return "flat"
        e = ind.ema(h, 8)
        slope = e.iloc[-1] - e.iloc[-4]
        return "up" if slope > 0.3 * sig * np.sqrt(minutes) else "down" if slope < -0.3 * sig * np.sqrt(minutes) else "flat"
    adx = float(ind.adx(df, 14)[0].iloc[-1])
    ts = df.index[-1]
    busy_t, busy_label = next_busy(ts)
    hist = df["close"].iloc[-60:]
    p = pip(asset)
    return {
        "asset": asset, "now": now, "time": str(ts), "horizon": horizon,
        "history": [round(float(x), 6) for x in hist.to_numpy()],
        "bands": [{k: (round(v, 6) if isinstance(v, float) else v) for k, v in b.items()} for b in bands],
        "range80_pips": round(Z["80"] * sig * np.sqrt(horizon) / p, 1),
        "coverage80": round(coverage, 3) if coverage is not None else None,
        "vol_state": vol_state, "vol_ratio": round(ratio, 2),
        "trend15": trend(15), "trend60": trend(60),
        "regime": "trending" if adx > 25 else "ranging" if adx < 20 else "mixed", "adx": round(adx, 1),
        "session": session_name(ts),
        "next_busy": {"time": busy_t.isoformat(), "label": busy_label,
                      "minutes": int((busy_t - ts).total_seconds() // 60)},
        "pip": p,
    }
