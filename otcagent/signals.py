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
        if control is not None:
            control["beat"] = time.time()  # watchdog: the loop is alive
        if control:  # the app may have switched pair / expiry
            assets, expiry, verified = list(control["assets"]), control["expiry"], set(control["verified"])
        pairs, fired, closed = [], [], 0
        forecasts = {}
        emap = (control.get("expiry_map") or {}) if control else {}
        rank = (control.get("rank") or {}) if control else {}
        for asset in assets:
            exp = emap.get(asset, expiry)  # auto mode: every pair has its own best expiry
            try:
                df = source.candles(asset, lookback, size=sec)
                if len(df) and df.index[-1].timestamp() > time.time() - sec:
                    df = df.iloc[:-1]
                if not len(df) or df.index[-1].timestamp() < time.time() - 3 * sec:
                    closed += 1
                    pairs.append({"asset": asset, "price": None, "action": "CLOSED", "expiry": exp,
                                  "rank": rank.get(asset), "verified": asset in verified})
                    continue
                if tracker:
                    for line in tracker.update(df, asset):
                        print(line, flush=True)
                stamp = df.index[-1]
                price = float(df["close"].iloc[-1])
                play_tag = tag
                has_plays = False
                if control and control.get("plays") is not None:
                    has_plays = bool(control["plays"].get(asset))
                    # PLAYBOOK: only the strategy/expiry/session combinations that passed optimize
                    sgn, exp, note, play_tag = playbook_signal(df, stamp, control["plays"].get(asset, []))
                    if sgn == 0 and control["plays"].get(asset):
                        exp = control["plays"][asset][0]["expiry"]
                    no_edge = not control["plays"].get(asset)
                else:
                    sgn = int(rule_fn(df).iloc[-1])
                    note = (control["vfn"](asset, exp) if control and control.get("vfn")
                            else ("backtest" if asset in verified else None))
                    no_edge = bool(control and control.get("strict") and note is None)
                if no_edge:
                    sgn = 0  # strict mode: a pair without a proven edge never gives a signal
                off_session = False
                if control and control.get("sessions"):
                    from .forex_features import session_name
                    off_session = session_name(stamp) not in control["sessions"]
                    if off_session:
                        sgn = 0  # you chose not to trade this session
                action = ("CALL" if sgn > 0 else "PUT" if sgn < 0 else
                          "OFF SESSION" if off_session else ("NO EDGE" if no_edge else "WAIT"))
                pairs.append({"asset": asset, "price": price, "candle_time": str(stamp), "expiry": exp,
                              "rank": rank.get(asset), "action": action,
                              "verified": note is not None or has_plays, "tested": note or ("playbook" if has_plays else None)})
                try:
                    from .forecast import forecast
                    fc = forecast(df, asset)
                    if fc:
                        fc["direction"] = ({"lean": action, "note": note, "expiry": exp}
                                           if sgn != 0 and note else None)
                        forecasts[asset] = fc
                except Exception:  # noqa: BLE001 - a forecast problem must never stop signals
                    pass
                if sgn == 0:
                    continue
                mark = f"tested: {note}" if note else "UNVERIFIED"
                arrow = "▲" if sgn > 0 else "▼"
                print(f"\a[{stamp}] {asset} @ {price:.5f}  {arrow} {action}  expiry {exp} min  ({mark})"
                      f"   <- place it on your DEMO now", flush=True)
                fired.append(pairs[-1])
                if notifier:
                    notifier.signal(asset, action, exp, price, note is not None,
                                    f"Tested: {note}." if note else "")
                if tracker:
                    tracker.add(f"{play_tag} {exp}m {asset}", asset, stamp, price, action, exp)
                on_signal({"asset": asset, "candle_time": str(stamp), "price": price, "action": action,
                           "expiry_min": exp, "verified": note is not None, "tested": note,
                           "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds")})
            except (Exception, SystemExit) as e:  # keep running through network hiccups
                print(f"live error ({asset}): {e}", flush=True)
                if isinstance(e, ConnectionError):
                    print("offline - skipping the other pairs this minute", flush=True)
                    break  # internet down: don't wait on every pair, try again next candle
        if closed == len(assets):
            print(f"{', '.join(assets)}: market closed / no fresh candles - no signals", flush=True)
            if publish:
                publish({"server_time": datetime.now(timezone.utc).timestamp(), "status": market_closed_text(assets[0] if len(assets) == 1 else "Forex")})
            continue
        live = [p for p in pairs if p.get("price") is not None]
        if not live:  # every pair failed: internet / IQ Option down - keep waiting
            print("offline: no connection to IQ Option - will retry at the next candle", flush=True)
            if publish:
                publish({"server_time": datetime.now(timezone.utc).timestamp(), "status": "Connection lost - reconnecting automatically…", "offline": True})
            continue
        n_edge = sum(1 for p in live if p.get("verified"))
        if not fired:
            if control and control.get("strict") and n_edge == 0:
                print(f"[{live[0]['candle_time'][11:16]} UTC] WAIT - no pair has a proven edge right now "
                      "(strict mode). Do not trade.", flush=True)
            else:
                print(f"[{live[0]['candle_time'][11:16]} UTC] WAIT - no signal on "
                      f"{len(live)} pair{'s' if len(live) != 1 else ''}", flush=True)
        if publish:
            pairs.sort(key=lambda p: (p.get("rank") is None, p.get("rank") or 0))
            live = [p for p in pairs if p.get("price") is not None]
            focus = sorted(fired, key=lambda p: (not p["verified"], p.get("rank") or 99))[0] if fired else live[0]
            act = focus["action"]
            fexp = focus.get("expiry", expiry)
            publish({"server_time": datetime.now(timezone.utc).timestamp(),
                     "asset": focus["asset"], "candle_time": focus["candle_time"], "price": focus["price"],
                     "breakeven": 0.5556, "patterns": [], "tf": tf, "pairs": pairs,
                     "indicators": {"strategy": f"{tag} {fexp}m"}, **(tracker.snapshot() if tracker else {}),
                     "selection": {"assets": assets, "expiry": expiry, "strategy": tag,
                                   "auto": bool(control and control.get("auto")),
                                   "strict": bool(control and control.get("strict")), "edges": n_edge,
                                   "playbook": bool(control and control.get("plays") is not None)},
                     "plays": ([{k: q.get(k) for k in ("pair", "strategy", "expiry", "session", "win_a", "win_b",
                                                        "win_c", "per_day", "live_trades", "live_win")}
                                for v in control["plays"].values() for q in v]
                               if control and control.get("plays") is not None else None),
                     "verified": [p["asset"] for p in pairs if p.get("verified")],
                     "forecast": forecasts,
                     "signals": {f"{fexp}m": {
                         "action": act, "lean": act, "confidence": 1.0 if fired else 0.0,
                         "reason": (f"{focus['asset']} · rule fired" + ("" if focus["verified"] else " · UNVERIFIED pair"))
                         if fired else ("Playbook: waiting for one of your kept plays to fire"
                                        if control and control.get("plays") else
                                        "No proven edge on any pair right now - WAIT, don't trade"
                                        if control and control.get("strict") and n_edge == 0 else
                                        f"no signal on {n_edge if control and control.get('strict') else len(live)} "
                                        f"pair(s) with an edge - wait"),
                         "backtest_win_rate": None, "backtest_trades": 0}}})


def playbook_signal(df, stamp, plays):
    """Run this pair's playbook entries on the last closed candle.
    Returns (direction, expiry, note, strategy). Conflicting entries -> no trade."""
    from .forex_features import session_name
    from .strategies import STRATEGIES
    if not plays:
        return 0, None, None, "playbook"
    sess = session_name(stamp)
    cache, fired = {}, []
    for p in plays:
        if p.get("session") and p["session"] != sess:
            continue
        name = p["strategy"]
        if name not in cache:
            cache[name] = int(STRATEGIES[name][0](df).iloc[-1])
        if cache[name]:
            fired.append((cache[name], p))
    if not fired or len({d for d, _ in fired}) > 1:
        return 0, None, None, "playbook"
    d, p = max(fired, key=lambda x: x[1]["profit_per_day"])
    where = f", {p['session'].split(' ')[0]} only" if p.get("session") else ""
    note = (f"playbook {p['strategy']} {p['expiry']}m{where}: backtest {p['win_bc']:.0%} on newest data"
            + (f", live {p['live_win']:.0%}/{p['live_trades']}" if p.get("live_trades") else ""))
    return d, p["expiry"], note, p["strategy"]


def market_closed_text(asset):
    from datetime import datetime, timezone
    now = datetime.now(timezone.utc).strftime("%a %H:%M UTC")
    return (f"{asset}: market closed (now {now}). Real forex reopens Sunday 22:00 UTC "
            "(Monday 2:00 AM in the UAE). Signals start automatically.")
