"""Find the best pair(s) for a chosen expiry - honestly.

For every pair with downloaded 1-minute candles and every chosen strategy, the
rule is run over the history and each trade is scored at the chosen expiry.
Optionally only trades taken in one trading session are counted.

A pair is RECOMMENDED only if
  * its win rate beats break-even with 95% confidence (Wilson lower bound), AND
  * the newest 20% of its candles (the "final exam") also beats break-even.
Pairs are ranked by the Wilson lower bound (a cautious win-rate estimate), so a
lucky 70% on 15 trades never outranks a solid 58% on 800 trades.
"""
import numpy as np
import pandas as pd

from .backtest import breakeven, wilson_lower
from .features import make_labels
from .forex_features import session_name

SESSIONS = ["Asia / late", "London", "London-New York overlap", "New York"]


def current_session() -> str:
    return session_name(pd.Timestamp.now(tz="UTC"))


def rank_pairs(frames: dict, strategies: dict, expiry_min: int, payout: float = 0.80,
               session: str = None, min_trades: int = 60, min_exam: int = 20,
               exam_frac: float = 0.2) -> pd.DataFrame:
    be = breakeven(payout)
    rows = []
    for sname, fn in strategies.items():
        for pair, df in frames.items():
            sig = fn(df).to_numpy()
            y = make_labels(df, expiry_min, 1).to_numpy()
            traded = (sig != 0) & ~np.isnan(y)
            if session:
                sess = np.array([session_name(t) for t in df.index])
                traded &= sess == session
            win = traded & (((sig == 1) & (y == 1)) | ((sig == -1) & (y == 0)))
            n, w = int(traded.sum()), int(win.sum())
            ex = np.arange(len(df)) >= int(len(df) * (1 - exam_frac))
            ne, we = int((traded & ex).sum()), int((win & ex).sum())
            wr = w / n if n else 0.0
            ewr = we / ne if ne else 0.0
            wl = wilson_lower(w, n)
            ok = n >= min_trades and wl > be and ne >= min_exam and ewr > be
            days = max(1.0, (df.index[-1] - df.index[0]).total_seconds() / 86400 * 5 / 7)
            rows.append({"strategy": sname, "pair": pair, "trades": n, "per_day": n / days,
                         "win_rate": wr, "wilson_low": wl, "exam_trades": ne, "exam_win_rate": ewr,
                         "profit_per_trade": wr * payout - (1 - wr), "recommended": ok})
    res = pd.DataFrame(rows)
    if len(res):
        res = res.sort_values(["recommended", "wilson_low"], ascending=[False, False]).reset_index(drop=True)
    return res


def best_matrix(frames: dict, strategy: str, fn, expiries=(2, 3, 5, 10, 15), payout: float = 0.80,
                session: str = None) -> dict:
    """{expiry: [rows sorted best first]} for the app's 'Best pair & expiry' panel."""
    out = {}
    for e in expiries:
        res = rank_pairs(frames, {strategy: fn}, e, payout, session)
        out[str(e)] = [{k: _plain(v) for k, v in row.items() if k != "strategy"}
                       for row in res.to_dict("records")]
    return out


def _plain(v):
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    if isinstance(v, (int, np.integer)):
        return int(v)
    if isinstance(v, (float, np.floating)):
        return round(float(v), 4)
    return v


SESSION_HOURS = {  # UTC hours, matching forex_features.session_name
    "Asia / late": "21:00-07:00", "London": "07:00-12:00",
    "London-New York overlap": "12:00-16:00", "New York": "16:00-21:00",
}


def session_array(idx: pd.DatetimeIndex) -> np.ndarray:
    hr = idx.hour.to_numpy() + idx.minute.to_numpy() / 60
    return np.select([(hr >= 12) & (hr < 16), (hr >= 7) & (hr < 12), (hr >= 16) & (hr < 21)],
                     ["London-New York overlap", "London", "New York"], default="Asia / late")


def best_all(frames: dict, strategy: str, fn, expiries=(2, 3, 5, 10, 15), payout: float = 0.80,
             min_trades: int = 60, min_exam: int = 20, exam_frac: float = 0.2) -> dict:
    """Rankings for every expiry, for the whole day and for each session (fast: one pass per pair)."""
    be = breakeven(payout)
    pre = {}
    for pair, df in frames.items():
        sig = fn(df).to_numpy()
        ex = np.arange(len(df)) >= int(len(df) * (1 - exam_frac))
        days = max(1.0, (df.index[-1] - df.index[0]).total_seconds() / 86400 * 5 / 7)
        labels = {e: make_labels(df, e, 1).to_numpy() for e in expiries}
        pre[pair] = (sig, ex, days, labels, session_array(df.index))

    def table(e, sess):
        rows = []
        for pair, (sig, ex, days, labels, sa) in pre.items():
            y = labels[e]
            traded = (sig != 0) & ~np.isnan(y)
            if sess:
                traded &= sa == sess
            win = traded & (((sig == 1) & (y == 1)) | ((sig == -1) & (y == 0)))
            n, w = int(traded.sum()), int(win.sum())
            ne, we = int((traded & ex).sum()), int((win & ex).sum())
            wr, ewr, wl = (w / n if n else 0.0), (we / ne if ne else 0.0), wilson_lower(w, n)
            per_day = n / days * (1.0 if not sess else 1.0)
            rows.append({"pair": pair, "trades": n, "per_day": round(per_day, 1), "win_rate": round(wr, 4),
                         "wilson_low": round(wl, 4), "exam_trades": ne, "exam_win_rate": round(ewr, 4),
                         "recommended": bool(n >= min_trades and wl > be and ne >= min_exam and ewr > be)})
        return sorted(rows, key=lambda r: (not r["recommended"], -r["wilson_low"]))

    return {"all": {str(e): table(e, None) for e in expiries},
            "sessions": {s_: {str(e): table(e, s_) for e in expiries} for s_ in SESSION_HOURS},
            "session_hours": SESSION_HOURS}
