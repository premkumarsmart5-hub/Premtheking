"""Signal builder: combine the analyses YOU choose into one CALL/PUT rule.

Every component gives +1 (CALL), -1 (PUT) or 0 on each candle, using only that
candle and earlier ones. A spec says which components to use and how to combine:

  {"components": ["rsi_cross", "pat_engulfing", "rule_fade_level"],
   "mode": "any" | "min" | "all",   "min": 2,
   "filters": ["htf_agree", "trending", "ranging"],
   "sessions": ["London", "London-New York overlap"]}

  any : fires when at least one selected component signals and none disagrees
  min : fires when at least `min` components agree (and they outnumber the others)
  all : fires only when every selected component agrees
"""
import numpy as np
import pandas as pd

from . import indicators as ind
from .candlesticks import detect_all
from .features import make_labels
from .backtest import breakeven, wilson_lower
from .forex_features import SETUPS, htf_features, indicator_votes
from .ranker import session_array

# ------------------------------------------------------------------ catalogue
PATTERN_GROUPS = {
    "pat_any": ("Any candlestick pattern", None),
    "pat_reversal": ("Reversal patterns", ["hammer", "takuri", "inverted_hammer", "shooting_star", "hanging_man",
                                           "dragonfly_doji", "gravestone_doji", "engulfing", "harami", "harami_cross",
                                           "piercing", "dark_cloud_cover", "morning_star", "evening_star",
                                           "morning_doji_star", "evening_doji_star", "tweezer", "three_inside",
                                           "three_outside", "doji_star", "belt_hold", "abandoned_baby",
                                           "matching_low", "matching_high", "stick_sandwich", "hikkake"]),
    "pat_continuation": ("Continuation patterns", ["three_white_soldiers", "three_black_crows", "marubozu",
                                                   "closing_marubozu", "rise_fall_three_methods", "separating_lines",
                                                   "three_line_strike", "tasuki_gap", "on_neck", "in_neck",
                                                   "thrusting", "long_line"]),
    "pat_engulfing": ("Engulfing", ["engulfing"]),
    "pat_pinbar": ("Pin bars (hammer / shooting star)", ["hammer", "takuri", "dragonfly_doji", "shooting_star",
                                                         "gravestone_doji", "hanging_man", "inverted_hammer"]),
    "pat_stars": ("Morning / evening star", ["morning_star", "evening_star", "morning_doji_star", "evening_doji_star"]),
    "pat_harami": ("Harami", ["harami", "harami_cross"]),
    "pat_three": ("Three inside / outside", ["three_inside", "three_outside"]),
    "pat_soldiers": ("Three soldiers / crows", ["three_white_soldiers", "three_black_crows"]),
    "pat_tweezer": ("Tweezer top / bottom", ["tweezer"]),
    "pat_piercing": ("Piercing / dark cloud", ["piercing", "dark_cloud_cover"]),
}
STATE_SETUPS = {"rsi_zone", "macd_zero", "adx_trend", "ema_trend", "ichimoku_cloud", "psar", "supertrend"}
RULES = ["fade_level", "fade_channel", "breakout_level", "breakout_channel", "channel_any",
         "three_candle_reversal", "follow_candle", "rsi_bb_reversal", "trend_pullback", "range_reversal",
         "pin_bar_at_band", "engulfing_with_trend"]
FILTERS = {"htf_agree": "Higher-TF (15m) trend agrees",
           "trending": "Only trending market (ADX > 25)",
           "ranging": "Only ranging market (ADX < 20)"}
SESSIONS = ["Asia / late", "London", "London-New York overlap", "New York"]


IND_LABELS = {
    "rsi_cross": "RSI cross 30/70", "rsi_zone": "RSI oversold / overbought",
    "macd_cross": "MACD signal cross", "macd_zero": "MACD above / below zero",
    "bb_reentry": "Bollinger re-entry", "stoch_cross": "Stochastic cross 20/80",
    "adx_trend": "ADX > 25 trend direction", "ema_cross": "EMA 9 / 21 cross",
    "ema_trend": "EMA 50 / 200 trend", "ichimoku_tk": "Ichimoku TK cross",
    "ichimoku_cloud": "Price vs Ichimoku cloud", "psar": "Parabolic SAR side",
    "cci": "CCI ±100 cross", "williams": "Williams %R cross", "supertrend": "SuperTrend direction",
    "keltner": "Keltner re-entry", "donchian": "Donchian 20 breakout",
    "heikin_ashi": "Heikin-Ashi colour change", "pivot": "Pivot S1 / R1 rejection",
}


def catalogue() -> dict:
    """What the app shows as selectable chips."""
    from .strategies import STRATEGIES
    groups = [
        {"group": "Indicator triggers (events)",
         "items": [{"id": f"ind_{k}", "label": IND_LABELS.get(k, k), "hint": SETUPS[k]}
                   for k in SETUPS if k not in STATE_SETUPS]},
        {"group": "Indicator states (on most candles - many signals)",
         "items": [{"id": f"ind_{k}", "label": IND_LABELS.get(k, k), "hint": SETUPS[k]}
                   for k in SETUPS if k in STATE_SETUPS]},
        {"group": "Candlestick patterns",
         "items": [{"id": k, "label": v[0], "hint": ", ".join(v[1]) if v[1] else "any of 56 patterns"}
                   for k, v in PATTERN_GROUPS.items()]},
        {"group": "Strategy rules",
         "items": [{"id": f"rule_{k}", "label": k.replace("_", " "), "hint": STRATEGIES[k][1]}
                   for k in RULES if k in STRATEGIES]},
    ]
    return {"groups": groups, "filters": [{"id": k, "label": v} for k, v in FILTERS.items()],
            "sessions": SESSIONS}


# ------------------------------------------------------------------ components
def compute_components(df: pd.DataFrame, needed=None) -> pd.DataFrame:
    """All components (or just `needed`) for every candle of df, as int8 columns,
    plus the filter columns htf15_trend and adx."""
    from .strategies import STRATEGIES
    need = set(needed) if needed else None
    out = {}
    if need is None or any(n.startswith("ind_") for n in need):
        v = indicator_votes(df)
        for k in SETUPS:
            out[f"ind_{k}"] = v[k]
    if need is None or any(n.startswith("pat_") for n in need):
        p = detect_all(df)
        names = [c for c in p.columns if c not in ("bull_count", "bear_count", "pattern_score")]
        for gid, (_, members) in PATTERN_GROUPS.items():
            cols = members if members else names
            cols = [c for c in cols if c in p]
            bull = (p[cols] > 0).any(axis=1)
            bear = (p[cols] < 0).any(axis=1)
            out[gid] = pd.Series(np.where(bull & ~bear, 1, np.where(bear & ~bull, -1, 0)), index=df.index)
    for k in RULES:
        rid = f"rule_{k}"
        if (need is None or rid in need) and k in STRATEGIES:
            out[rid] = STRATEGIES[k][0](df)
    comp = pd.DataFrame(out, index=df.index).fillna(0).astype(np.int8)
    comp["f_htf"] = htf_features(df, 1, 15)["htf15_trend"].fillna(0).astype(np.int8)
    comp["f_adx"] = ind.adx(df, 14)[0].fillna(0).astype(np.float32)
    return comp


def combine(comp: pd.DataFrame, spec: dict) -> np.ndarray:
    ids = [c for c in spec.get("components", []) if c in comp]
    n = len(comp)
    if not ids:
        return np.zeros(n, dtype=np.int8)
    m = comp[ids].to_numpy()
    pos, neg = (m > 0).sum(axis=1), (m < 0).sum(axis=1)
    mode = spec.get("mode", "any")
    if mode == "all":
        call, put = pos == len(ids), neg == len(ids)
    elif mode == "min":
        k = max(1, min(int(spec.get("min", 2)), len(ids)))
        call, put = (pos >= k) & (pos > neg), (neg >= k) & (neg > pos)
    else:  # any
        call, put = (pos >= 1) & (neg == 0), (neg >= 1) & (pos == 0)
    sig = np.where(call, 1, np.where(put, -1, 0)).astype(np.int8)
    f = set(spec.get("filters", []))
    if "htf_agree" in f:
        sig = np.where(sig == comp["f_htf"].to_numpy(), sig, 0)
    if "trending" in f:
        sig = np.where(comp["f_adx"].to_numpy() > 25, sig, 0)
    if "ranging" in f:
        sig = np.where(comp["f_adx"].to_numpy() < 20, sig, 0)
    ses = spec.get("sessions") or []
    if ses and len(ses) < len(SESSIONS):
        sig = np.where(np.isin(session_array(comp.index), ses), sig, 0)
    return sig.astype(np.int8)


def live_rule(spec: dict):
    """A rule function df -> Series for the live loop."""
    needed = list(spec.get("components", []))

    def fn(df):
        comp = compute_components(df, needed)
        return pd.Series(combine(comp, spec), index=df.index)
    return fn


# ------------------------------------------------------------------ backtest
class BuilderCache:
    """Components and labels for every pair, computed once so each backtest is instant."""

    def __init__(self, frames: dict, expiries=(2, 3, 5, 10, 15)):
        self.frames, self.expiries = frames, expiries
        self.comp, self.labels, self.days = {}, {}, {}
        self.ready = 0

    def build(self):
        for pair, df in self.frames.items():
            self.comp[pair] = compute_components(df)
            self.labels[pair] = {e: make_labels(df, e, 1).to_numpy() for e in self.expiries}
            self.days[pair] = max(1.0, (df.index[-1] - df.index[0]).total_seconds() / 86400 * 5 / 7)
            self.ready += 1

    def backtest(self, spec: dict, expiry: int, payout: float = 0.80, min_trades=60, min_exam=20):
        be = breakeven(payout)
        rows, tot = [], [0, 0, 0, 0]
        for pair in list(self.comp):
            comp = self.comp[pair]
            y = self.labels[pair].get(expiry)
            if y is None:
                y = make_labels(self.frames[pair], expiry, 1).to_numpy()
            sig = combine(comp, spec)
            traded = (sig != 0) & ~np.isnan(y)
            win = traded & (((sig == 1) & (y == 1)) | ((sig == -1) & (y == 0)))
            ex = np.arange(len(comp)) >= int(len(comp) * 0.8)
            n, w = int(traded.sum()), int(win.sum())
            ne, we = int((traded & ex).sum()), int((win & ex).sum())
            wl = wilson_lower(w, n)
            tot = [tot[0] + n, tot[1] + w, tot[2] + ne, tot[3] + we]
            rows.append({"pair": pair, "trades": n, "per_day": round(n / self.days[pair], 1),
                         "win_rate": round(w / n, 4) if n else 0.0, "wilson_low": round(wl, 4),
                         "exam_trades": ne, "exam_win_rate": round(we / ne, 4) if ne else 0.0,
                         "recommended": bool(n >= min_trades and wl > be and ne >= min_exam and we / max(ne, 1) > be)})
        rows.sort(key=lambda r: (not r["recommended"], -r["wilson_low"]))
        n, w, ne, we = tot
        days = max(self.days.values()) if self.days else 1
        return {"rows": rows, "breakeven": be, "expiry": expiry,
                "total": {"trades": n, "per_day": round(n / days, 1), "win_rate": round(w / n, 4) if n else 0.0,
                          "wilson_low": round(wilson_lower(w, n), 4),
                          "exam_win_rate": round(we / ne, 4) if ne else 0.0,
                          "profit_per_trade": round((w / n) * payout - (1 - w / n), 4) if n else 0.0}}
