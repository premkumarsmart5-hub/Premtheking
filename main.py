"""OTC Signal Agent - command line.

  python main.py collect  --asset EURUSD-OTC --days 7     # download candle history
  python main.py train    --asset EURUSD-OTC --payout 0.85 # backtest + train AI models
  python main.py live     --asset EURUSD-OTC --dashboard   # live CALL/PUT signals
  python main.py scan     --days 10                       # test 12 OTC pairs, list winners
  python main.py scan     --market real --days 14         # same for real forex pairs
  python main.py scan     --tf 5                          # 5-min candles: 5/10/15 min expiries
  python main.py strategy --name all                      # test classic rules on saved data
  python main.py forex    --tf 1                           # BIG forex agent: train + backtest on all real pairs
  python main.py forex-live --asset EURUSD --dashboard    # live analysis + CALL/PUT
  python main.py best     --expiry 5                      # which pair works best for this expiry?
  python main.py demo                                      # offline demo, no login needed
"""
import argparse
import json
from pathlib import Path

from otcagent import data
from otcagent.backtest import train_and_validate
from otcagent.signals import format_signal, generate, load_bundle, run_live, save_bundle


def paths(asset, tf=1):
    safe = asset.replace("/", "_")
    return Path("data") / f"{safe}_{tf}m.csv", Path("models") / f"{safe}_{tf}m.pkl"


def expiries_to_candles(a):
    """--expiries is in minutes; turn it into a number of candles of size --tf."""
    exp = a.expiries or ("1,2,3,5" if a.tf == 1 else "5,10,15")
    out = []
    for m in (int(x) for x in exp.split(",")):
        if m % a.tf:
            raise SystemExit(f"expiry {m} min is not a multiple of the {a.tf}-min candle")
        out.append(m // a.tf)
    return tuple(out)


def default_days(a):
    return a.days if a.days else (10 if a.tf == 1 else 60)


REAL_SCAN = [  # real interbank forex: open Mon-Fri only
    "EURUSD", "GBPUSD", "USDJPY", "AUDUSD", "USDCAD", "EURJPY",
    "EURGBP", "GBPJPY", "AUDCAD", "NZDUSD", "USDCHF", "EURAUD",
]

DEFAULT_SCAN = [
    "EURUSD-OTC", "GBPUSD-OTC", "USDJPY-OTC", "AUDCAD-OTC", "EURGBP-OTC", "EURJPY-OTC",
    "NZDUSD-OTC", "USDCHF-OTC", "GBPJPY-OTC", "AUDUSD-OTC", "USDCAD-OTC", "EURAUD-OTC",
]


def collect_asset(src, asset, days, tf=1):
    csv, _ = paths(asset, tf)
    print(f"Downloading {days} days of {tf}-minute {asset} candles…")
    new = src.history(asset, days, size=60 * tf)
    if csv.exists():  # merge with what we already have, history keeps growing
        old = data.load_csv(csv)
        new = old.combine_first(new) if len(old) else new
    data.save_csv(new, csv)
    print(f"Saved {len(new)} candles to {csv}")
    return new


def cmd_collect(a):
    src = data.IQOptionSource(account=a.account).connect()
    collect_asset(src, a.asset, default_days(a), a.tf)


def cmd_scan(a):
    assets = ([x.strip() for x in a.assets.split(",")] if a.assets
              else REAL_SCAN if a.market == "real" else DEFAULT_SCAN)
    src = None if a.no_download else data.IQOptionSource(account=a.account).connect()
    horizons = expiries_to_candles(a)
    days = default_days(a)
    tf = a.tf
    import pandas as pd
    out = Path(f"scan_results_{tf}m.csv")
    rows = []
    if a.resume and out.exists():
        rows = [r for r in pd.read_csv(out, dtype=str).fillna("-").to_dict("records")
                if not str(r["verdict"]).startswith("ERROR")]
        done = {r["asset"] for r in rows}
        skip = [x for x in assets if x in done]
        assets = [x for x in assets if x not in done]
        if skip:
            print(f"Resuming: already done {', '.join(skip)}")
    elif out.exists():
        out.unlink()
    for i, asset in enumerate(assets, 1):
        print(f"\n##### [{i}/{len(assets)}] {asset} #####")
        try:
            if src:
                df = collect_asset(src, asset, days, tf)
            else:
                df = data.load_csv(paths(asset, tf)[0])
            if len(df) < 2000:
                raise ValueError(f"only {len(df)} candles - asset closed or unknown?")
            bundle = train_and_validate(df, payout=a.payout, horizons=horizons,
                                        n_folds=a.folds, tf=tf, log=print if a.verbose else (lambda *_: None))
            bundle["asset"] = asset
            Path("models").mkdir(exist_ok=True)
            save_bundle(bundle, paths(asset, tf)[1])
            for h, e in bundle["horizons"].items():
                ho = e.get("holdout") or {}
                rows.append({"asset": asset, "expiry": f"{h * tf}m",
                             "accuracy": f"{e['oos_accuracy']:.1%}",
                             "exam_win": f"{ho['win_rate']:.1%}" if ho else "-",
                             "exam_trades": ho.get("trades", 0),
                             "verdict": f"TRADE >= {e['threshold']:.2f}" if e["threshold"] else "NO TRADE"})
                print(f"  {h * tf}m: {rows[-1]['verdict']} (accuracy {rows[-1]['accuracy']})", flush=True)
        except (Exception, SystemExit) as e:
            print(f"  skipped: {e}")
            rows.append({"asset": asset, "expiry": "-", "accuracy": "-", "exam_win": "-",
                         "exam_trades": 0, "verdict": f"ERROR: {str(e)[:60]}"})
        pd.DataFrame(rows).to_csv(out, index=False)  # save progress after every asset
    res = pd.DataFrame(rows)
    print("\n================ SCAN RESULTS ================")
    print(f"{'asset':<12}{'exp':>4}{'acc':>7}{'exam':>7}  verdict")
    for r in rows:
        print(f"{r['asset']:<12}{r['expiry']:>4}{r['accuracy']:>7}{r['exam_win']:>7}  {r['verdict']}")
    good = res[res["verdict"].str.startswith("TRADE")]
    print(f"\n{len(good)} asset/expiry combination(s) passed both the walk-forward test "
          f"and the final exam (break-even {1 / (1 + a.payout):.2%}).")
    if len(good):
        print(f"Next: forward-test one on PRACTICE:  python main.py live --tf {tf} --asset <ASSET> --dashboard")
    print(f"Saved to {out}")


def cmd_train(a):
    csv, model_path = paths(a.asset, a.tf)
    src_csv = Path(a.csv or csv)
    if not src_csv.exists():
        raise SystemExit(f"No data file {src_csv}. Run first:  python main.py collect --tf {a.tf} --asset {a.asset}")
    df = data.load_csv(src_csv)
    print(f"Training on {len(df)} candles ({df.index[0]} → {df.index[-1]})")
    bundle = train_and_validate(df, payout=a.payout, horizons=expiries_to_candles(a),
                                n_folds=a.folds, min_trades=a.min_trades, tf=a.tf)
    bundle["asset"] = a.asset
    model_path.parent.mkdir(exist_ok=True)
    save_bundle(bundle, model_path)
    summary = {f"{h * a.tf}m": (f"TRADE at conf >= {e['threshold']:.2f}" if e["threshold"] else "NO TRADE")
               for h, e in bundle["horizons"].items()}
    print(f"\nSaved model to {model_path}\nSummary: {json.dumps(summary)}")


def cmd_live(a):
    if getattr(a, "playbook", False):
        a.strategy = a.strategy or "fade_level"
        return cmd_live_rule(a)
    if a.strategy:
        return cmd_live_rule(a)
    _, model_path = paths(a.asset, a.tf)
    if not model_path.exists():
        raise SystemExit(f"No model {model_path}. Run first:  python main.py train --tf {a.tf} --asset {a.asset}")
    bundle = load_bundle(model_path)
    src = data.IQOptionSource(account=a.account).connect_retry()
    src.tries, src.timeout = 2, 20
    publish = None
    if a.dashboard:
        from otcagent import dashboard
        dashboard.serve(a.host, a.port)
        publish = dashboard.publish
    log = Path("signals_log.jsonl")

    def on_signal(sig):
        print(format_signal(sig), flush=True)
        with log.open("a") as fh:
            fh.write(json.dumps(sig) + "\n")
        if publish:
            publish(sig)

    print(f"Live on {a.asset}. Signals appear 1 s after each {a.tf}-min candle closes. Ctrl+C to stop.")
    run_live(src, a.asset, bundle, on_signal)


def start_watchdog(control, limit=300):
    """If the live loop has not finished a minute for `limit` seconds (stuck connection),
    restart the whole agent in place - no need to touch the phone."""
    import os
    import sys
    import threading
    import time as _t
    control.setdefault("beat", _t.time())
    limit = int(os.environ.get("FX_WATCHDOG_SECS", limit))

    def watch():
        while True:
            _t.sleep(min(30, max(1, limit // 3)))
            idle = _t.time() - control.get("beat", _t.time())
            if idle > limit:
                print(f"\nWATCHDOG: no update for {int(idle)}s - restarting the agent…", flush=True)
                os._exit(75)  # the supervisor (main) starts a fresh agent
    threading.Thread(target=watch, daemon=True).start()


def cmd_live_rule(a):
    from otcagent.signals import run_rule_live
    from otcagent.strategies import STRATEGIES
    if a.strategy not in STRATEGIES:
        raise SystemExit(f"unknown strategy {a.strategy}. See: python main.py strategy --list")
    fn, desc = STRATEGIES[a.strategy]
    expiry = a.expiry or a.tf
    from otcagent.tracker import Tracker
    src = data.IQOptionSource(account=a.account).connect_retry()
    src.tries, src.timeout = 2, 20  # live: fail fast when offline, retry at the next candle
    log = Path("rule_signals_log.jsonl")
    tracker = Tracker(a.tf, "results_log.jsonl", a.payout)

    def on_signal(sig):
        with log.open("a") as fh:
            fh.write(json.dumps(sig) + "\n")

    verified = set()
    if a.tf == 1:
        from otcagent.ranker import rank_pairs
        frames = load_real_1m()
        if frames:
            rk = rank_pairs(frames, {a.strategy: fn}, expiry, a.payout)
            verified = set(rk[rk["recommended"]]["pair"])
    if not verified:
        verified = rule_verified_pairs(a.strategy, expiry, a.tf)
    auto = a.asset.lower() == "auto"
    if auto:
        assets = list(REAL_SCAN)
        a.dashboard = True  # auto mode needs the ranking that runs with the dashboard
    else:
        assets = REAL_SCAN if a.asset.lower() == "all" else [x.strip() for x in a.asset.split(",")]
    SES = {"asia": "Asia / late", "london": "London", "overlap": "London-New York overlap",
           "newyork": "New York", "new york": "New York", "ny": "New York"}
    sessions = None
    if a.sessions:
        sessions = {SES[x.strip().lower()] for x in a.sessions.split(",") if x.strip().lower() in SES}
        if not sessions:
            raise SystemExit("--sessions: use asia, london, overlap, newyork (comma separated)")
    control = {"assets": list(assets), "expiry": expiry, "verified": set(verified), "auto": auto,
               "strict": not a.all_signals, "sessions": sessions}
    if a.playbook:
        from otcagent import playbook
        pb = playbook.load()
        if pb is None:
            raise SystemExit("No playbook.json yet. Run first:  python main.py optimize --payout 0.85")
        plays = {}
        for p_ in pb["plays"]:
            plays.setdefault(p_["pair"], []).append(p_)
        control.update(plays=plays, assets=sorted(plays, key=lambda x: -max(q["profit_per_day"] for q in plays[x])),
                       auto=False, rank={x: i + 1 for i, x in enumerate(
                           sorted(plays, key=lambda x: -max(q["profit_per_day"] for q in plays[x])))})
        a.payout = pb["payout"]
        print(f"PLAYBOOK mode ({pb['created']}, payout {pb['payout']:.0%}): only the combinations that won "
              f"on all three test periods give signals.")
        if not plays:
            print("  The playbook is EMPTY - nothing passed. Showing WAIT only. Re-run optimize later "
                  "with fresh data (optimize --download).")
        for x in control["assets"]:
            print("  " + x + ": " + "; ".join(f"{q['strategy']} {q['expiry']}m"
                                              f"{' (' + q['session'].split(' ')[0] + ')' if q['session'] else ''}"
                                              for q in plays[x]))
        if not plays:
            control["assets"] = ["EURGBP"]
    publish = None
    if a.dashboard:
        from otcagent import dashboard
        dashboard.serve(a.host, a.port)
        publish = dashboard.publish
        if a.tf == 1:
            start_best_panel(dashboard, a.strategy, fn, a.payout, control)
    if sessions:
        print(f"Signals only in: {', '.join(sorted(sessions))} - outside them everything shows WAIT.")
    print("STRICT mode: only pairs with a proven edge (✓) give signals; all others show WAIT."
          if control["strict"] else "ALL-SIGNALS mode: unverified pairs also give signals (comparison only).")
    if auto:
        print("AUTO mode: watching all pairs, each with its own best expiry (refreshed every 5 min).")
        print("  " + ", ".join(f"#{control['rank'][p_]} {p_} {e}m" for p_, e in control.get("expiry_map", {}).items()))
    if not a.playbook:
        print(f"Live rule '{a.strategy}' on {', '.join(control['assets'])}, {a.tf}-min candles, "
              f"expiry {'best per pair' if auto else str(expiry) + ' min'}.\n"
              f"  Passed the backtest (tested): {', '.join(v for v in assets if v in verified) or 'none of these'}"
              f" - every other pair is UNVERIFIED.\n"
              f"  {desc}\n  PRACTICE account only. Ctrl+C to stop.\n"
              f"  Each signal is scored automatically at expiry (WIN/LOSS + running score); "
              f"results go to results_log.jsonl")
    notifier = make_notifier(tracker)
    start_watchdog(control)
    run_rule_live(src, control["assets"], fn, a.tf, expiry, on_signal, tracker=tracker,
                  tag=a.strategy, publish=publish, verified=verified, control=control, notifier=notifier)


def cmd_report(a):
    """Your REAL live results (results_log.jsonl) split by session, pair and expiry."""
    import pandas as pd
    from otcagent.backtest import wilson_lower
    from otcagent.ranker import session_array
    f = Path(a.file)
    if not f.exists():
        raise SystemExit(f"No {f} yet - it is written by the live command as signals expire.")
    rows = [json.loads(x) for x in f.read_text().splitlines() if x.strip()]
    df = pd.DataFrame(rows)
    if df.empty:
        raise SystemExit("No finished signals yet.")
    df["time"] = pd.to_datetime(df["entry_candle"], utc=True)
    if a.since:
        df = df[df["time"] >= pd.Timestamp(a.since, tz="UTC")]
    df = df[df["result"].isin(["WIN", "LOSS"])]
    df["session"] = session_array(pd.DatetimeIndex(df["time"]))
    df["exp"] = df["expiry"].astype(int).astype(str) + "m"
    be = 1 / (1 + a.payout)
    SN = {"Asia / late": "Asia (1-11 AM UAE)", "London": "London (11 AM-4 PM UAE)",
          "London-New York overlap": "Overlap (4-8 PM UAE)", "New York": "New York (8 PM-1 AM UAE)"}

    def table(col, title, names=None):
        print(f"\n{title}")
        for k, g in df.groupby(col):
            n, w = len(g), int((g["result"] == "WIN").sum())
            wr = w / n
            mark = "✓" if wilson_lower(w, n) > be else ("good so far" if wr > be else "losing")
            print(f"  {(names or {}).get(k, k):<26}{f'{w}W-{n - w}L':>9}  {wr:>5.0%}  "
                  f"{w * a.payout - (n - w):+7.2f} stakes  {mark}")
    n, w = len(df), int((df["result"] == "WIN").sum())
    print(f"All live signals: {w}W-{n - w}L = {w / n:.0%}, {w * a.payout - (n - w):+.2f} stakes "
          f"(break-even {be:.1%} at {a.payout:.0%} payout)")
    table("session", "By session:", SN)
    table("asset", "By pair:")
    table("exp", "By expiry:")
    if n < 30:
        print(f"\nOnly {n} signals - too few to judge. Differences can be pure luck until ~30+ per group.")
    print("✓ = beats break-even with 95% confidence. To trade only good sessions, start live with e.g.\n"
          "  --sessions asia      (or: london, overlap, newyork - comma separated)")


def cmd_optimize(a):
    from otcagent import playbook
    from otcagent.strategies import STRATEGIES
    if a.download:
        src = data.IQOptionSource(account=a.account).connect_retry()
        for p_ in REAL_SCAN:
            try:
                collect_asset(src, p_, a.days, 1)
            except (Exception, SystemExit) as e:
                print(f"  skipped {p_}: {e}")
    frames = load_real_1m()
    if not frames:
        raise SystemExit("No 1-min data for real pairs. Run with --download.")
    print(f"Optimizing on {len(frames)} pairs, payout {a.payout:.0%} (break-even {1 / (1 + a.payout):.2%})…")
    pb = playbook.optimize(frames, {k: v[0] for k, v in STRATEGIES.items()}, a.payout)
    playbook.save(pb)
    print(f"\nTested {pb['tested']} combinations (strategy x pair x expiry x session).")
    print(f"\nREMOVED strategies (never passed anywhere): {len(pb['removed_strategies'])}")
    print("  " + ", ".join(pb["removed_strategies"]))
    for r_ in pb["removed_by_live"]:
        print(f"  REMOVED by your live results: {r_['strategy']} {r_['pair']} {r_['expiry']}m "
              f"(live {r_['live_win']:.0%} over {r_['live_trades']})")
    if not pb["plays"]:
        print("\nKEPT: nothing. No strategy beat break-even on all three periods. Live --playbook will "
              "show WAIT and give no signals - that is the honest result.")
        return
    print(f"\nKEPT ({len(pb['plays'])} plays, best first) - saved to playbook.json:")
    print(f"  {'pair':<7}{'strategy':<22}{'exp':>4} {'session':<10}{'old':>6}{'mid':>6}{'new':>6}{'/day':>6}")
    for r_ in pb["plays"][:25]:
        ses = (r_["session"] or "all day").split(" ")[0]
        print(f"  {r_['pair']:<7}{r_['strategy']:<22}{r_['expiry']:>3}m {ses:<10}"
              f"{r_['win_a']:>6.0%}{r_['win_b']:>6.0%}{r_['win_c']:>6.0%}{r_['per_day']:>6.1f}")
    print("\nRun only these:  python main.py live --playbook --dashboard")


def make_notifier(tracker=None):
    from otcagent.notify import Notifier
    data.load_env()
    n = Notifier()
    if n.enabled:
        print(f"Push notifications: ON (ntfy topic {n.topic[:14]}…, results "
              f"{'ON' if n.results else 'OFF'})", flush=True)
        if tracker is not None:
            tracker.on_result = n.result
        return n
    print("Push notifications: OFF - run  python main.py notify-setup  to get signals on your phone.",
          flush=True)
    return None


def cmd_notify_setup(a):
    from otcagent.notify import setup
    data.load_env()
    topic, ok = setup(".env", a.server)
    print(f"""
Your private notification topic:   {topic}
(it is saved in .env - keep it private, anyone who knows it can read your alerts)

On your phone:
  1. Install the app "ntfy" (Play Store or F-Droid).
  2. Open it, tap  +  (Subscribe to topic), type exactly:  {topic}
     Server: {a.server}  (the default - leave it)
  3. In Android settings allow ntfy notifications (and set its battery to Unrestricted).

Test notification sent: {"YES - you should see 'Forex Signal Agent ✔' now" if ok else "FAILED - check internet and run this again"}
From now on every live signal is pushed to your phone. Turn WIN/LOSS pushes off with
NTFY_RESULTS=0 in .env. Restart the live command to apply changes.""")


def start_best_panel(dashboard, strategy, fn, payout, control, expiries=(2, 3, 5, 10, 15)):
    """Fill the app's 'Best pair & expiry' panel (all day + every session, refreshed every
    5 min) and let the app switch the live pair/expiry."""
    import threading
    import time as _t
    from otcagent.ranker import best_all, current_session
    state = {"all": {}, "sessions": {}}

    def auto_map():
        """Every pair's best expiry right now (passing in the current session or all day first;
        otherwise its best-scoring expiry, marked unverified) and the pairs' rank."""
        sess = current_session()
        best = {}
        for pair in REAL_SCAN:
            cands, fallback = [], None
            for e in expiries:
                for r_ in state["all"].get(str(e), []):
                    if r_["pair"] != pair:
                        continue
                    if r_["recommended"]:
                        cands.append((r_["wilson_low"], e))
                    if fallback is None or r_["wilson_low"] > fallback[0]:
                        fallback = (r_["wilson_low"], e)
                for r_ in state["sessions"].get(sess, {}).get(str(e), []):
                    if r_["pair"] == pair and r_["recommended"]:
                        cands.append((r_["wilson_low"], e))
            if cands:
                w, e = max(cands)
                best[pair] = (True, w, e)
            elif fallback:
                best[pair] = (False, fallback[0], fallback[1])
        order = sorted(best, key=lambda p_: (not best[p_][0], -best[p_][1]))
        return {p_: best[p_][2] for p_ in order}, {p_: i + 1 for i, p_ in enumerate(order)}

    def apply_auto():
        if control.get("auto") and state["all"]:
            emap, rank = auto_map()
            control.update(assets=list(emap), expiry_map=emap, rank=rank)

    def compute_once():
        try:
            frames = load_real_1m()
            if not frames:
                dashboard.set_best({"error": "No 1-min data for real pairs yet. Run: "
                                             "python main.py scan --market real --days 14"})
            else:
                sess = current_session()
                full = best_all(frames, strategy, fn, expiries, payout)
                allm = full["all"]
                state["all"] = allm
                state["sessions"] = full["sessions"]
                dashboard.set_best({
                    "strategy": strategy, "expiries": list(expiries), "breakeven": 1 / (1 + payout),
                    "all": allm, "session": sess, "session_rank": full["sessions"][sess],
                    "sessions": full["sessions"], "session_hours": full["session_hours"],
                    "pairs": sorted(frames), "computed_at": _t.strftime("%H:%M UTC", _t.gmtime())})
                apply_auto()
        except Exception as e:  # noqa: BLE001
            dashboard.set_best({"error": f"ranking failed: {e}"})

    def compute():
        while True:
            _t.sleep(300)
            compute_once()

    def on_select(assets, expiry):
        if assets == ["AUTO"]:
            control.pop("plays", None)
            control["auto"] = True
            apply_auto()
            print("App switched to AUTO: all pairs, each with its own best expiry.", flush=True)
            return True, "Auto mode: all pairs, best expiry for each - refreshed every 5 min."
        control["auto"] = False
        control.pop("plays", None)  # a manual pick leaves playbook mode
        control.pop("expiry_map", None)
        control.pop("rank", None)
        if not 1 <= expiry <= 60:
            return False, "expiry must be 1-60 minutes"
        assets = [x for x in assets if x in REAL_SCAN]
        if not assets:
            return False, "choose at least one real pair"
        control.update(assets=assets, expiry=expiry)
        notes = {x: tested_note(x, expiry) for x in assets}
        print(f"App switched live signals to {', '.join(assets)} at {expiry} min "
              f"(tested: {', '.join(f'{k} ({v})' for k, v in notes.items() if v) or 'none'}).", flush=True)
        return True, f"Now watching {', '.join(assets)} at {expiry} min - from the next candle."

    def tested_note(asset, expiry):
        """'all day' if the pair passed on the whole history, '<session> session' if it passed
        for the session that is open now, else None (unverified)."""
        if not state["all"]:  # rankings not ready yet
            return "backtest" if asset in control.get("verified", ()) else None
        if any(r_["pair"] == asset and r_["recommended"] for r_ in state["all"].get(str(expiry), [])):
            return "all day"
        sess = current_session()
        rows = state["sessions"].get(sess, {}).get(str(expiry), [])
        if any(r_["pair"] == asset and r_["recommended"] for r_ in rows):
            return f"{sess} session"
        return None

    control["vfn"] = tested_note
    dashboard.ON_SELECT = on_select
    compute_once()  # first ranking now, so auto mode starts with the right pairs/expiries
    threading.Thread(target=compute, daemon=True).start()


def load_real_1m(pairs=None):
    names = pairs or real_pairs_with_data(1)
    out = {}
    for p_ in names:
        try:
            out[p_] = data.load_csv(paths(p_, 1)[0])
        except (Exception, SystemExit):
            pass
    return out


def cmd_best(a):
    from otcagent.ranker import SESSIONS, current_session, rank_pairs
    from otcagent.strategies import STRATEGIES
    frames = load_real_1m()
    if not frames:
        raise SystemExit("No 1-min data for real pairs. Run: python main.py scan --market real --days 14")
    names = list(STRATEGIES) if a.strategy == "all" else [x.strip() for x in a.strategy.split(",")]
    bad = [n for n in names if n not in STRATEGIES]
    if bad:
        raise SystemExit(f"unknown strategy {bad}. See: python main.py strategy --list")
    session = None
    if a.session == "now":
        session = current_session()
    elif a.session != "all":
        match = [x for x in SESSIONS if x.lower().startswith(a.session.lower())]
        if not match:
            raise SystemExit(f"session must be now, all, or one of: {', '.join(SESSIONS)}")
        session = match[0]
    be = 1 / (1 + a.payout)
    print(f"Ranking {len(frames)} pairs x {len(names)} strateg{'y' if len(names) == 1 else 'ies'} "
          f"for {a.expiry}-min expiry{f', {session} session only' if session else ''}. Break-even {be:.2%}.")
    res = rank_pairs(frames, {n: STRATEGIES[n][0] for n in names}, a.expiry, a.payout, session)
    print(f"\n{'#':>2} {'pair':<7}{'strategy':<17}{'trades':>7}{'/day':>6}{'win%':>7}{'safe%':>7}{'exam%':>7}")
    for i, r_ in res.head(a.top).iterrows():
        mark = " ✓" if r_["recommended"] else ""
        print(f"{i + 1:>2} {r_['pair']:<7}{r_['strategy'][:16]:<17}{r_['trades']:>7}{r_['per_day']:>6.1f}"
              f"{r_['win_rate']:>7.1%}{r_['wilson_low']:>7.1%}{r_['exam_win_rate']:>7.1%}{mark}")
    print("(safe% = cautious win rate with 95% confidence; exam% = newest 20% of candles; ✓ = recommended)")
    good = res[res["recommended"]]
    if len(names) * len(frames) > 12 and len(good):
        print(f"\nNote: {len(names) * len(frames)} combinations were searched - re-check picks on NEW data.")
    if len(good):
        top = good.iloc[0]
        pairs_ = ",".join(good[good["strategy"] == top["strategy"]]["pair"])
        print(f"\nBEST for {a.expiry} min: {top['pair']} with {top['strategy']} "
              f"({top['win_rate']:.1%} over {top['trades']} trades, final exam {top['exam_win_rate']:.1%})")
        print(f"Run it live on demo:\n  python main.py live --strategy {top['strategy']} --asset {pairs_} "
              f"--expiry {a.expiry} --dashboard")
    else:
        print(f"\nNO pair passed for {a.expiry} min{f' in the {session} session' if session else ''}. "
              "Nothing is recommended - the top rows above are most likely luck.")


def rule_verified_pairs(strategy, expiry, tf):
    """Pairs where `strategy` passed the backtest at this expiry (from strategy_results_<tf>m.csv)."""
    import pandas as pd
    f = Path(f"strategy_results_{tf}m.csv")
    if not f.exists():
        return set()
    r_ = pd.read_csv(f)
    ok = r_[(r_["strategy"] == strategy) & (r_["expiry"] == f"{expiry}m") & (r_["pass"].astype(str) == "True")]
    return set(ok["asset"])


def cmd_strategy(a):
    import pandas as pd
    from otcagent.strategies import STRATEGIES, test_strategy
    if a.list:
        for k, (_, desc) in STRATEGIES.items():
            print(f"{k:<22} {desc}")
        return
    names = list(STRATEGIES) if a.name == "all" else [x.strip() for x in a.name.split(",")]
    bad = [n for n in names if n not in STRATEGIES]
    if bad:
        raise SystemExit(f"unknown strategy {bad}. See: python main.py strategy --list")
    if a.assets:
        assets = [x.strip() for x in a.assets.split(",")]
    else:
        assets = sorted(p.name[: -len(f"_{a.tf}m.csv")] for p in Path("data").glob(f"*_{a.tf}m.csv"))
    if not assets:
        raise SystemExit(f"No {a.tf}-min data in data/. Run collect or scan with --tf {a.tf} first.")
    horizons = expiries_to_candles(a)
    frames = {}
    for asset in assets:
        try:
            frames[asset] = data.load_csv(paths(asset, a.tf)[0])
        except (Exception, SystemExit) as e:
            print(f"skip {asset}: {e}")
    print(f"Testing {len(names)} strateg{'y' if len(names) == 1 else 'ies'} on {len(frames)} assets, "
          f"{a.tf}-min candles, break-even {1 / (1 + a.payout):.2%}")
    import pandas as pd_
    since = pd_.Timestamp(a.since, tz="UTC") if a.since else None
    if since is not None:
        print(f"Only trades from {since.date()} on are counted (signals still use earlier "
              f"candles for context). This whole period is the exam.")
    rows = []
    for name in names:
        fn, desc = STRATEGIES[name]
        for asset, df in frames.items():
            sig = fn(df)
            if since is not None:
                keep = df.index >= since
                if keep.sum() < 50:
                    continue
                df_t, sig_t, exam = df[keep], sig[keep], 1.0
            else:
                df_t, sig_t, exam = df, sig, 0.2
            for r_ in test_strategy(df_t, sig_t, horizons, a.tf, a.payout, exam_frac=exam):
                rows.append({"strategy": name, "asset": asset, **r_})
    res = pd.DataFrame(rows)
    out_csv = Path(f"strategy_results_{a.tf}m.csv")
    if out_csv.exists() and since is None:  # keep results of other strategies (used for 'tested' labels)
        old = pd.read_csv(out_csv)
        old = old[~old["strategy"].isin(names)]
        pd.concat([old, res], ignore_index=True).to_csv(out_csv, index=False)
    elif since is None:
        res.to_csv(out_csv, index=False)
    print(f"\n{'strategy':<22}{'exp':>4}{'trades':>8}{'win%':>7}{'pass':>5}")
    for (name, exp), g in res.groupby(["strategy", "expiry"], sort=False):
        n, w = g["trades"].sum(), g["wins"].sum()
        print(f"{name:<22}{exp:>4}{n:>8}{(w / n if n else 0):>7.1%}{int(g['pass'].sum()):>3}/{len(g)}")
    good = res[res["pass"]]
    print(f"\n(win% = all assets together; pass = assets where it beat break-even with "
          f"95% confidence AND on the newest 20%)")
    if len(good):
        print("\nPASSED:")
        for _, g in good.iterrows():
            print(f"  {g['strategy']} {g['asset']} {g['expiry']}: {g['win_rate']:.1%} over "
                  f"{g['trades']} trades, newest 20%: {g['exam_win_rate']:.1%}")
        print("Several strategies x assets were tested - re-check any pass on NEW data before trusting it.")
    else:
        print("No strategy/asset/expiry beat break-even.")
    print(f"Full details: strategy_results_{a.tf}m.csv")


def forex_model_path(tf):
    return Path("models") / f"FOREX_AGENT_{tf}m.pkl"


def real_pairs_with_data(tf):
    return sorted(p.name[: -len(f"_{tf}m.csv")] for p in Path("data").glob(f"*_{tf}m.csv")
                  if "-OTC" not in p.name and p.name[: -len(f"_{tf}m.csv")] in REAL_SCAN)


def cmd_forex(a):
    from otcagent.forex_agent import train_forex
    pairs = [x.strip() for x in a.assets.split(",")] if a.assets else REAL_SCAN
    if a.download:
        src = data.IQOptionSource(account=a.account).connect()
        for p_ in pairs:
            try:
                collect_asset(src, p_, default_days(a), a.tf)
            except (Exception, SystemExit) as e:
                print(f"  skipped {p_}: {e}")
    have = set(real_pairs_with_data(a.tf))
    pairs = [p_ for p_ in pairs if p_ in have]
    if len(pairs) < 2:
        raise SystemExit(f"Need data for at least 2 real pairs ({a.tf}-min). Run with --download, "
                         f"or: python main.py scan --market real --tf {a.tf}")
    frames = {p_: data.load_csv(paths(p_, a.tf)[0]) for p_ in pairs}
    bundle = train_forex(frames, tf=a.tf, horizons=expiries_to_candles(a), payout=a.payout,
                         n_folds=a.folds, max_rows=a.max_rows)
    Path("models").mkdir(exist_ok=True)
    save_bundle(bundle, forex_model_path(a.tf))
    print("\n================ FOREX AGENT SUMMARY ================")
    for h, e in bundle["horizons"].items():
        ex = e.get("exam") or {}
        verdict = f"TRADE all pairs at conf >= {e['threshold']:.2f}" if e["threshold"] else "NO TRADE (all pairs)"
        if e.get("pair_thresholds"):
            verdict += " | pairs that passed: " + ", ".join(
                f"{k} >= {v['threshold']:.2f} ({v['win_rate']:.0%}/{v['trades']})" for k, v in e["pair_thresholds"].items())
        extra = f", exam {ex['win_rate']:.1%} over {ex['trades']}" if ex else ""
        print(f"  {h * a.tf:>3}m: {verdict}  (walk-forward accuracy {e['oos_accuracy']:.1%}{extra})")
    print(f"Break-even at {a.payout:.0%} payout: {1 / (1 + a.payout):.2%}. Model: {forex_model_path(a.tf)}")


def cmd_forex_live(a):
    import time as _t
    from otcagent.forex_agent import analyse, format_analysis
    mp = forex_model_path(a.tf)
    if not mp.exists():
        raise SystemExit(f"No model {mp}. Run first:  python main.py forex --tf {a.tf}")
    bundle = load_bundle(mp)
    if a.asset not in bundle["pairs"]:
        print(f"note: {a.asset} was not in training ({', '.join(bundle['pairs'])}); "
              "analysis still works but is less reliable.")
    src = data.IQOptionSource(account=a.account).connect_retry()
    src.tries, src.timeout = 2, 20
    publish = None
    if a.dashboard:
        from otcagent import dashboard
        dashboard.serve(a.host, a.port)
        publish = dashboard.publish
    from otcagent.tracker import Tracker
    tracker = Tracker(a.tf, "results_log.jsonl", bundle["payout"])
    notifier = make_notifier(tracker)
    sec = 60 * a.tf
    lookback = 3000 if a.tf == 1 else 2000
    log = Path("forex_signals_log.jsonl")
    print(f"Forex agent live on {a.asset}, {a.tf}-min candles. Ctrl+C to stop.")
    beat = {}
    start_watchdog(beat)
    if a.show_all:
        print(f"  --show-all: the AI's lean is also shown as a PAPER signal whenever its confidence "
              f">= {a.show_all:.2f}, even if that expiry did not pass the backtest. These are marked "
              "'(unverified)' and scored separately.")
    while True:
        _t.sleep(sec - (_t.time() % sec) + 1.0)
        beat["beat"] = _t.time()
        try:
            df = src.candles(a.asset, lookback, size=sec)
            if len(df) and df.index[-1].timestamp() > _t.time() - sec:
                df = df.iloc[:-1]
            if not len(df) or df.index[-1].timestamp() < _t.time() - 3 * sec:
                print(f"{a.asset}: market closed / no fresh candles - no signals", flush=True)
                if publish:
                    from otcagent.signals import market_closed_text
                    publish({"status": market_closed_text(a.asset)})
                continue
            for line in tracker.update(df, a.asset):
                print(line, flush=True)
            res = analyse(df, bundle, a.asset)
            stamp, price = df.index[-1], float(df["close"].iloc[-1])
            extra = []
            for k, sg in res["signals"].items():
                mins = int(k[:-1])
                if sg["action"] in ("CALL", "PUT"):
                    tracker.add(f"AI {k}", a.asset, stamp, price, sg["action"], mins)
                    if notifier:
                        notifier.signal(a.asset, sg["action"], mins, price, True,
                                        f"AI confidence {sg['confidence']:.0%}.")
                    extra.append(f"\a  >>> {sg['action']} {k} on your DEMO now")
                elif a.show_all and sg["confidence"] >= a.show_all:
                    tracker.add(f"AI {k} (unverified)", a.asset, stamp, price, sg["lean"], mins)
                    extra.append(f"  paper: {sg['lean']} {k} (unverified, conf {sg['confidence']:.0%})")
            res.update(tracker.snapshot())
            res["tf"] = a.tf
            print(format_analysis(res), flush=True)
            for line in extra:
                print(line, flush=True)
            with log.open("a") as fh:
                fh.write(json.dumps(res) + "\n")
            if publish:
                publish(res)
        except (Exception, SystemExit) as e:  # keep running through network hiccups
            print(f"live error: {e} - retrying at the next candle", flush=True)
            if publish:
                publish({"status": "Connection lost - reconnecting automatically…", "offline": True})


def cmd_demo(a):
    print("Demo on synthetic candles with a hidden pattern (no login needed).")
    df = data.synthetic(n=a.rows, edge=0.65, seed=3)
    bundle = train_and_validate(df, payout=a.payout, n_folds=4)
    print("\nSignal for the last candle:\n" + format_signal(generate(df, bundle, "SYNTH-OTC")))


def main():
    p = argparse.ArgumentParser(description="OTC CALL/PUT signal agent")
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("collect", "train", "live"):
        s = sub.add_parser(name)
        s.add_argument("--asset", default="EURUSD-OTC")
        s.add_argument("--account", default="PRACTICE", choices=["PRACTICE", "REAL"])
        s.add_argument("--tf", type=int, choices=[1, 5], default=1,
                       help="candle size in minutes: 1 (expiries 1/2/3/5) or 5 (expiries 5/10/15)")
    op = sub.add_parser("optimize", help="keep only winning strategy/pair/expiry/session combos -> playbook.json")
    op.add_argument("--payout", type=float, default=0.85)
    op.add_argument("--download", action="store_true", help="download fresh candles for all pairs first")
    op.add_argument("--days", type=float, default=20)
    op.add_argument("--account", default="PRACTICE", choices=["PRACTICE", "REAL"])
    rp = sub.add_parser("report", help="your real live results by session / pair / expiry")
    rp.add_argument("--file", default="results_log.jsonl")
    rp.add_argument("--payout", type=float, default=0.80)
    rp.add_argument("--since", help="only results from this date, e.g. 2026-11-30")
    sub.choices["collect"].add_argument("--days", type=float,
                                        help="default 10 (1-min) or 60 (5-min candles)")
    t = sub.choices["train"]
    t.add_argument("--csv", help="train from a CSV instead of data/<asset>_1m.csv")
    t.add_argument("--payout", type=float, default=0.85, help="0.85 = 85%% payout")
    t.add_argument("--folds", type=int, default=5)
    t.add_argument("--min-trades", type=int, default=100)
    t.add_argument("--expiries", help="minutes, default 1,2,3,5 (--tf 1) or 5,10,15 (--tf 5)")
    lv = sub.choices["live"]
    lv.add_argument("--dashboard", action="store_true")
    lv.add_argument("--host", default="127.0.0.1")
    lv.add_argument("--port", type=int, default=8080)
    lv.add_argument("--strategy", help="run a rule from 'strategy --list' instead of the AI model; "
                    "--asset can then be a comma list, 'all', or 'auto' (all pairs, best expiry each)")
    lv.add_argument("--expiry", type=int, help="expiry in minutes to show with rule signals")
    lv.add_argument("--payout", type=float, default=0.80,
                    help="your real IQ Option payout, e.g. 0.85 - decides which pairs have an edge")
    lv.add_argument("--playbook", action="store_true",
                    help="trade ONLY the combinations kept by 'optimize' (playbook.json)")
    lv.add_argument("--sessions", help="only give signals in these sessions: asia,london,overlap,newyork")
    lv.add_argument("--all-signals", action="store_true",
                    help="also show signals from unverified pairs (default: strict, proven pairs only)")
    sc = sub.add_parser("scan", help="collect + test many OTC assets, list the ones with an edge")
    sc.add_argument("--market", choices=["otc", "real"], default="otc",
                    help="otc = broker OTC pairs (default), real = real forex pairs (Mon-Fri)")
    sc.add_argument("--assets", help="comma list, default: 12 pairs of the chosen --market")
    sc.add_argument("--tf", type=int, choices=[1, 5], default=1,
                    help="candle size in minutes: 1 (expiries 1/2/3/5) or 5 (expiries 5/10/15)")
    sc.add_argument("--days", type=float, help="default 10 (1-min) or 60 (5-min candles)")
    sc.add_argument("--payout", type=float, default=0.85)
    sc.add_argument("--folds", type=int, default=3)
    sc.add_argument("--expiries", help="minutes, default 1,2,3,5 (--tf 1) or 5,10,15 (--tf 5)")
    sc.add_argument("--account", default="PRACTICE", choices=["PRACTICE", "REAL"])
    sc.add_argument("--no-download", action="store_true", help="use CSVs already in data/")
    sc.add_argument("--resume", action="store_true", help="skip assets already in scan_results.csv")
    sc.add_argument("--verbose", action="store_true", help="print full reports")
    st = sub.add_parser("strategy", help="test rule-based strategies on downloaded candles")
    st.add_argument("--name", default="all", help="strategy name(s), comma list, or 'all'")
    st.add_argument("--list", action="store_true", help="show available strategies")
    st.add_argument("--assets", help="comma list, default: every asset with data for --tf")
    st.add_argument("--tf", type=int, choices=[1, 5], default=1)
    st.add_argument("--expiries", help="minutes, default 1,2,3,5 (--tf 1) or 5,10,15 (--tf 5)")
    st.add_argument("--payout", type=float, default=0.85)
    st.add_argument("--since", help="only count trades from this date (YYYY-MM-DD), e.g. new data")
    fx = sub.add_parser("forex", help="train + backtest the big forex agent on all real pairs")
    fx.add_argument("--tf", type=int, choices=[1, 5], default=1)
    fx.add_argument("--expiries", help="minutes, default 1,2,3,5 (--tf 1) or 5,10,15 (--tf 5)")
    fx.add_argument("--assets", help="comma list, default: the 12 real pairs")
    fx.add_argument("--payout", type=float, default=0.80)
    fx.add_argument("--folds", type=int, default=3)
    fx.add_argument("--max-rows", type=int, default=60000, help="most recent rows used to train")
    fx.add_argument("--download", action="store_true", help="download fresh candles first")
    fx.add_argument("--days", type=float, help="history to download, default 10 (1m) / 60 (5m)")
    fx.add_argument("--account", default="PRACTICE", choices=["PRACTICE", "REAL"])
    fl = sub.add_parser("forex-live", help="live analysis + CALL/PUT from the forex agent")
    fl.add_argument("--asset", default="EURUSD")
    fl.add_argument("--tf", type=int, choices=[1, 5], default=1)
    fl.add_argument("--account", default="PRACTICE", choices=["PRACTICE", "REAL"])
    fl.add_argument("--dashboard", action="store_true")
    fl.add_argument("--host", default="127.0.0.1")
    fl.add_argument("--port", type=int, default=8080)
    fl.add_argument("--show-all", type=float, nargs="?", const=0.55, default=None,
                    help="also paper-track the AI lean when confidence >= this (default 0.55)")
    bs = sub.add_parser("best", help="rank pairs for one expiry and recommend the best (if any)")
    bs.add_argument("--expiry", type=int, required=True, help="minutes, e.g. 2, 3, 5, 10 or 15")
    bs.add_argument("--strategy", default="fade_level", help="strategy name(s), comma list, or 'all'")
    bs.add_argument("--session", default="all",
                    help="all, now, asia, london, new york, or 'london-new york overlap'")
    bs.add_argument("--payout", type=float, default=0.80)
    bs.add_argument("--top", type=int, default=12)
    ns = sub.add_parser("notify-setup", help="get signals as push notifications on your phone (ntfy)")
    ns.add_argument("--server", default="https://ntfy.sh")
    d = sub.add_parser("demo")
    d.add_argument("--rows", type=int, default=15000)
    d.add_argument("--payout", type=float, default=0.85)
    a = p.parse_args()
    {"collect": cmd_collect, "train": cmd_train, "live": cmd_live, "demo": cmd_demo,
     "scan": cmd_scan, "strategy": cmd_strategy, "forex": cmd_forex, "forex-live": cmd_forex_live,
     "best": cmd_best, "report": cmd_report, "optimize": cmd_optimize, "notify-setup": cmd_notify_setup}[a.cmd](a)


def supervise():
    """Run the live agent as a child process and start it again if it crashes or freezes
    (watchdog exit, segmentation fault, ...). Ctrl+C stops everything."""
    import os
    import subprocess
    import sys
    import time as _t
    env = dict(os.environ, FX_CHILD="1")
    restarts = 0
    while True:
        try:
            code = subprocess.run([sys.executable] + sys.argv, env=env).returncode
        except KeyboardInterrupt:
            return  # Ctrl+C: the agent already printed "Stopped."
        if code == 0 or code == 2:  # normal stop / bad command line
            return
        restarts += 1
        print(f"\nAgent stopped unexpectedly (code {code}). Restarting in 10 s… (restart #{restarts})",
              flush=True)
        try:
            _t.sleep(10)
        except KeyboardInterrupt:
            print("\nStopped.")
            return


if __name__ == "__main__":
    import os as _os
    import sys as _sys
    if (len(_sys.argv) > 1 and _sys.argv[1] in ("live", "forex-live")
            and _os.environ.get("FX_CHILD") != "1"):
        supervise()
    else:
        try:
            main()
        except KeyboardInterrupt:
            print("\nStopped.")
