"""Playbook: keep only the strategies that actually win, remove everything else.

`optimize` tests every strategy x pair x expiry x session on the 1-minute history:

  A = oldest 50% of candles   -> must beat break-even with 99% confidence (Wilson, z=2.58),
                                 a high bar because thousands of combinations are searched
  B = next 25%                -> 25+ trades, must beat break-even again
  C = newest 25%              -> 25+ trades, must beat break-even again
  B+C together                -> must beat break-even with 95% one-sided confidence

Then your REAL live results (results_log.jsonl) are checked: a combination with 15+
live trades below break-even is removed, whatever its backtest says.

The survivors are saved to playbook.json. `live --playbook` trades ONLY those.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .backtest import breakeven, wilson_lower
from .features import make_labels
from .ranker import session_array

SESSIONS = ["Asia / late", "London", "London-New York overlap", "New York"]
EXPIRIES = (2, 3, 5, 10, 15)


def _wl(s, y, m):
    t = (s != 0) & ~np.isnan(y) & m
    w = t & (((s == 1) & (y == 1)) | ((s == -1) & (y == 0)))
    return int(t.sum()), int(w.sum())


def live_stats(path="results_log.jsonl") -> dict:
    """{(strategy, expiry, pair): (trades, wins)} from your real live results."""
    out = {}
    p = Path(path)
    if not p.exists():
        return out
    for line in p.read_text().splitlines():
        try:
            r = json.loads(line)
        except Exception:  # noqa: BLE001
            continue
        if r.get("result") not in ("WIN", "LOSS"):
            continue
        parts = str(r.get("tag", "")).split()
        if len(parts) < 3 or not parts[-2].endswith("m"):
            continue
        key = (parts[0], int(parts[-2][:-1]), parts[-1])
        n, w = out.get(key, (0, 0))
        out[key] = (n + 1, w + (r["result"] == "WIN"))
    return out


def optimize(frames: dict, strategies: dict, payout: float = 0.85, expiries=EXPIRIES,
             min_a: int = 60, min_bc: int = 25, live_path="results_log.jsonl", log=print) -> dict:
    be = breakeven(payout)
    live = live_stats(live_path)
    kept, tested = [], 0
    removed_live = []
    per_strategy = {name: {"tested": 0, "kept": 0} for name in strategies}
    for pair, df in frames.items():
        n = len(df)
        idx = np.arange(n)
        A, B, C = idx < n * 0.5, (idx >= n * 0.5) & (idx < n * 0.75), idx >= n * 0.75
        sess = session_array(df.index)
        labels = {e: make_labels(df, e, 1).to_numpy() for e in expiries}
        days_bc = max(0.5, (df.index[-1] - df.index[int(n * 0.5)]).total_seconds() / 86400 * 5 / 7)
        log(f"  {pair}: testing {len(strategies)} strategies x {len(expiries)} expiries x 5 session scopes")
        for name, fn in strategies.items():
            s = fn(df).to_numpy()
            for e in expiries:
                y = labels[e]
                best = None
                for scope in [None] + SESSIONS:
                    m = np.ones(n, bool) if scope is None else (sess == scope)
                    tested += 1
                    per_strategy[name]["tested"] += 1
                    na, wa = _wl(s, y, A & m)
                    # z=2.58: a much higher bar, because thousands of combinations are searched
                    if na < min_a or wilson_lower(wa, na, z=2.58) <= be:
                        continue
                    nb, wb = _wl(s, y, B & m)
                    nc, wc = _wl(s, y, C & m)
                    if nb < min_bc or nc < min_bc or wb / nb <= be or wc / nc <= be:
                        continue
                    wr_bc = (wb + wc) / (nb + nc)
                    if wilson_lower(wb + wc, nb + nc, z=1.64) <= be:  # newer half: confident, not just average
                        continue
                    cand = {"strategy": name, "pair": pair, "expiry": e, "session": scope,
                            "win_a": round(wa / na, 4), "trades_a": na,
                            "win_b": round(wb / nb, 4), "win_c": round(wc / nc, 4), "trades_bc": nb + nc,
                            "win_bc": round(wr_bc, 4),
                            "per_day": round((nb + nc) / days_bc, 1),
                            "profit_per_day": round((nb + nc) / days_bc * (wr_bc * payout - (1 - wr_bc)), 2)}
                    if best is None or cand["profit_per_day"] > best["profit_per_day"]:
                        best = cand
                if best is None:
                    continue
                ln, lw = live.get((name, e, pair), (0, 0))
                best["live_trades"], best["live_win"] = ln, round(lw / ln, 4) if ln else None
                if ln >= 15 and lw / ln <= be:
                    removed_live.append(best)
                    continue
                kept.append(best)
                per_strategy[name]["kept"] += 1
    kept.sort(key=lambda r: -r["profit_per_day"])
    return {"payout": payout, "breakeven": be, "created": pd.Timestamp.now(tz="UTC").isoformat(timespec="minutes"),
            "tested": tested, "plays": kept, "removed_by_live": removed_live,
            "removed_strategies": sorted(k for k, v in per_strategy.items() if v["kept"] == 0),
            "kept_strategies": sorted(k for k, v in per_strategy.items() if v["kept"] > 0)}


def save(pb: dict, path="playbook.json"):
    Path(path).write_text(json.dumps(pb, indent=1))


def load(path="playbook.json") -> dict:
    p = Path(path)
    return json.loads(p.read_text()) if p.exists() else None
