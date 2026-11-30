"""Live signal engine: CALL / PUT / NO TRADE for 1, 2, 3 and 5 minute expiries."""
import time
from datetime import datetime, timezone

import pickle
import numpy as np

from .features import WARMUP, build_features
from .patterns import describe_latest, detect_patterns
from . import indicators as ind


def load_bundle(path):
    with open(path, "rb") as fh:
        return pickle.load(fh)


def save_bundle(bundle, path):
    with open(path, "wb") as fh:
        pickle.dump(bundle, fh)


def indicator_confluence(df) -> dict:
    """Plain-language view of the classic indicators on the last candle."""
    c = df["close"]
    r = float(ind.rsi(c, 14).iloc[-1])
    k, _ = ind.stochastic(df)
    pb, _ = ind.bollinger(c)
    _, _, hist = ind.macd(c)
    trend = "up" if ind.ema(c, 9).iloc[-1] > ind.ema(c, 21).iloc[-1] else "down"
    return {
        "rsi14": round(r, 1),
        "stoch_k": round(float(k.iloc[-1]), 1),
        "bb_pctb": round(float(pb.iloc[-1]), 2),
        "macd_hist": "rising" if hist.iloc[-1] > hist.iloc[-2] else "falling",
        "ema_trend": trend,
        "supertrend": "up" if ind.supertrend_dir(df).iloc[-1] > 0 else "down",
    }


def generate(df, bundle, asset="") -> dict:
    """Signals for the candle that just closed (last row of df)."""
    if len(df) < WARMUP + 5:
        raise ValueError(f"need at least {WARMUP + 5} candles")
    feats = build_features(df).iloc[[-1]]
    out = {
        "asset": asset,
        "candle_time": str(df.index[-1]),
        "price": float(df["close"].iloc[-1]),
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "patterns": describe_latest(detect_patterns(df)),
        "indicators": indicator_confluence(df),
        "breakeven": bundle["breakeven"],
        "signals": {},
    }
    tf = bundle.get("tf", 1)
    for h, entry in bundle["horizons"].items():
        model = entry["model"]
        parts = {k: float(v[0]) for k, v in model.predict_proba_parts(feats).items()}
        p = float(np.mean(list(parts.values())))
        direction = "CALL" if p >= 0.5 else "PUT"
        conf = p if p >= 0.5 else 1 - p
        agree = all((v >= 0.5) == (p >= 0.5) for v in parts.values())
        thr = entry["threshold"]
        if thr is None:
            action, reason = "NO TRADE", "expiry not validated (no edge in backtest)"
        elif conf < thr:
            action, reason = "NO TRADE", f"confidence {conf:.0%} < required {thr:.0%}"
        elif not agree:
            action, reason = "NO TRADE", "models disagree"
        else:
            action, reason = direction, "all checks passed"
        best = entry.get("oos_best") or {}
        out["signals"][f"{h * tf}m"] = {
            "action": action,
            "lean": direction,
            "confidence": round(conf, 4),
            "required": thr,
            "reason": reason,
            "models": {k: round(v, 3) for k, v in parts.items()},
            "backtest_win_rate": round(best["win_rate"], 4) if best else None,
            "backtest_trades": int(best["trades"]) if best else 0,
        }
    return out


def format_signal(s: dict) -> str:
    lines = [f"[{s['candle_time']}] {s['asset']} @ {s['price']:.5f}",
             f"  patterns: {', '.join(s['patterns']) or 'none'}",
             "  " + " | ".join(f"{k}={v}" for k, v in s["indicators"].items())]
    for h, sig in s["signals"].items():
        tag = {"CALL": "▲ CALL", "PUT": "▼ PUT"}.get(sig["action"], "· NO TRADE")
        lines.append(f"  {h:>3}: {tag:<11} conf {sig['confidence']:.0%}  ({sig['reason']})")
    return "\n".join(lines)


def run_live(source, asset, bundle, on_signal=print, lookback=400):
    """Wait for each candle to close, then emit signals."""
    sec = 60 * bundle.get("tf", 1) if bundle else 60
    while True:
        now = time.time()
        wait = sec - (now % sec) + 1.0  # 1 s after the candle boundary
        time.sleep(wait)
        try:
            df = source.candles(asset, lookback, size=sec)
            # drop the candle that is still forming
            if len(df) and df.index[-1].timestamp() > time.time() - sec:
                df = df.iloc[:-1]
            if not len(df) or df.index[-1].timestamp() < time.time() - 3 * sec:
                last = df.index[-1] if len(df) else "never"
                print(f"{asset}: market closed / no fresh candles (last {last}) - no signals",
                      flush=True)
                continue
            on_signal(generate(df, bundle, asset))
        except (Exception, SystemExit) as e:  # keep running through network hiccups
            print(f"live error: {e}")


def run_rule_live(source, assets, rule_fn, tf, expiry, on_signal, lookback=400,
                  tracker=None, tag="rule", publish=None, verified=(), control=None, notifier=None):
    """Live signals from a rule-based strategy on one or more pairs, auto-scored.
    `verified` = pairs where this rule passed the backtest (shown as 'tested')."""
    if isinstance(assets, str):
        assets = [assets]
    sec = 60 * tf
    while True:
        time.sleep(sec - (time.time() % sec) + 1.0)
        if control:  # the app may have switched pair / expiry / rule
            assets, expiry, verified = list(control["assets"]), control["expiry"], set(control["verified"])
            rule_fn = control.get("rule_fn") or rule_fn
            tag = control.get("tag") or tag
            lookback = control.get("lookback") or lookback
        pairs, fired, closed = [], [], 0
        for asset in assets:
            try:
                df = source.candles(asset, lookback, size=sec)
                if len(df) and df.index[-1].timestamp() > time.time() - sec:
                    df = df.iloc[:-1]
                if not len(df) or df.index[-1].timestamp() < time.time() - 3 * sec:
                    closed += 1
                    pairs.append({"asset": asset, "price": None, "action": "CLOSED",
                                  "verified": asset in verified})
                    continue
                if tracker:
                    for line in tracker.update(df, asset):
                        print(line, flush=True)
                sgn = int(rule_fn(df).iloc[-1])
                stamp = df.index[-1]
                price = float(df["close"].iloc[-1])
                action = "CALL" if sgn > 0 else "PUT" if sgn < 0 else "NO TRADE"
                note = (control["vfn"](asset, expiry) if control and control.get("vfn")
                        else ("backtest" if asset in verified else None))
                pairs.append({"asset": asset, "price": price, "candle_time": str(stamp),
                              "action": action, "verified": note is not None, "tested": note})
                if sgn == 0:
                    continue
                mark = f"tested: {note}" if note else "UNVERIFIED"
                arrow = "▲" if sgn > 0 else "▼"
                print(f"\a[{stamp}] {asset} @ {price:.5f}  {arrow} {action}  expiry {expiry} min  ({mark})"
                      f"   <- place it on your DEMO now", flush=True)
                fired.append(pairs[-1])
                if notifier:
                    notifier.signal(asset, action, expiry, price, note is not None,
                                    f"Tested: {note}." if note else "")
                if tracker:
                    tracker.add(f"{tag} {expiry}m {asset}", asset, stamp, price, action, expiry)
                on_signal({"asset": asset, "candle_time": str(stamp), "price": price, "action": action,
                           "expiry_min": expiry, "verified": note is not None, "tested": note,
                           "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds")})
            except (Exception, SystemExit) as e:  # keep running through network hiccups
                print(f"live error ({asset}): {e}", flush=True)
        if closed == len(assets):
            print(f"{', '.join(assets)}: market closed / no fresh candles - no signals", flush=True)
            if publish:
                publish({"status": market_closed_text(assets[0] if len(assets) == 1 else "Forex")})
            continue
        live = [p for p in pairs if p.get("price") is not None]
        if not live:  # every pair failed: internet / IQ Option down - keep waiting
            print("offline: no connection to IQ Option - will retry at the next candle", flush=True)
            if publish:
                publish({"status": "Connection lost - reconnecting automatically…", "offline": True})
            continue
        if not fired:
            print(f"[{live[0]['candle_time'][11:16]} UTC] no signal on "
                  f"{len(live)} pair{'s' if len(live) != 1 else ''}", flush=True)
        if publish:
            focus = sorted(fired, key=lambda p: not p["verified"])[0] if fired else live[0]
            act = focus["action"]
            publish({"asset": focus["asset"], "candle_time": focus["candle_time"], "price": focus["price"],
                     "breakeven": 0.5556, "patterns": [], "tf": tf, "pairs": pairs,
                     "indicators": {"strategy": f"{tag} {expiry}m"}, **(tracker.snapshot() if tracker else {}),
                     "selection": {"assets": assets, "expiry": expiry, "strategy": tag},
                     "verified": [p["asset"] for p in pairs if p.get("verified")],
                     "signals": {f"{expiry}m": {
                         "action": act, "lean": act, "confidence": 1.0 if fired else 0.0,
                         "reason": ("rule fired" + ("" if focus["verified"] else " · UNVERIFIED pair"))
                         if fired else f"waiting for setup on {len(live)} pairs",
                         "backtest_win_rate": None, "backtest_trades": 0}}})


def market_closed_text(asset):
    from datetime import datetime, timezone
    now = datetime.now(timezone.utc).strftime("%a %H:%M UTC")
    return (f"{asset}: market closed (now {now}). Real forex reopens Sunday 22:00 UTC "
            "(Monday 2:00 AM in the UAE). Signals start automatically.")
