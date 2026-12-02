# OTC Signal Agent

A separate project from Premamulu. It shows **CALL / PUT / NO TRADE** signals for IQ Option OTC assets at **1, 2, 3 and 5 minute** expiries. It does **not** place trades. You decide and click.

## How it decides

Each closed 1-minute candle is passed through three layers:

1. **Indicators (about 30 of them):** EMA 5/9/21/50, MACD, RSI 7/14, Stochastic, Williams %R, CCI, ADX/DI, ROC, SuperTrend, Heikin-Ashi, Bollinger %B and width, ATR, Donchian and z-score.
2. **Candlestick patterns (19 of them):** doji (plain, dragonfly and gravestone), hammer, hanging man, inverted hammer, shooting star, marubozu, engulfing, harami, piercing line, dark cloud cover, morning star and evening star, three white soldiers and three black crows, tweezer top/bottom, three inside up/down, three outside up/down, kicker and belt hold.
3. **AI ensemble, one per expiry:**
   - gradient boosting on every feature
   - logistic regression on the same features
   - **history matching**: a k-nearest-neighbours model that finds the past moments whose last 10 candles looked most like now, and checks what happened next

## The safety gate (the most important part)

The model is tested **walk-forward**: it is always scored on candles it never trained on. An expiry is marked TRADABLE only if, at some confidence level, the out-of-sample win rate stays above break-even with 95% statistical confidence. At an 85% payout, break-even is a 54.05% win rate. A live signal must also meet all of these:

- confidence ≥ the validated threshold
- all 3 models agree on the direction

If any check fails, the agent shows **NO TRADE**. Seeing NO TRADE often is normal. It means the gate is working.

## Setup (Termux on Android)

Type the commands **one line at a time** and press Enter after each one. Do not paste the whole block at once.

```bash
pkg update
pkg install python git tur-repo
pkg install python-numpy python-pandas
pip install -r requirements-iq.txt
```

The repo is private, so `git clone` asks for a username and password:
- **Username:** `premkumarsmart5-hub`
- **Password:** a GitHub *token*, not your GitHub password. Create one in GitHub → Settings → Developer settings → Personal access tokens → Fine-grained tokens → Generate new token. Set Repository access to *Only select repositories* → `premtheking`, and set Permissions → Contents to *Read-only*.

```bash
git clone https://github.com/premkumarsmart5-hub/premtheking
cd premtheking
cp .env.example .env
nano .env        # your IQ Option email + password, stays on your phone
```

Only numpy and pandas are needed, and the AI models are written in plain numpy, so scikit-learn is not required.
To update later, run `git pull` inside the `premtheking` folder.

On a PC or VPS: `pip install -r requirements.txt -r requirements-iq.txt`

## Use

```bash
python main.py demo                                   # offline test, no login
python main.py collect --asset EURUSD-OTC --days 7    # download history (more is better)
python main.py train   --asset EURUSD-OTC --payout 0.85
python main.py live    --asset EURUSD-OTC --dashboard # open http://127.0.0.1:8080
python main.py scan    --days 10                      # test 12 OTC pairs, list any with an edge
python main.py scan    --market real --days 14        # test 12 REAL forex pairs (EURUSD, GBPUSD…)
python main.py scan    --tf 5                         # 5-minute candles: 5 / 10 / 15 min expiries
```

**5 / 10 / 15 minute expiries:** add `--tf 5` to `collect`, `train`, `scan` and `live`. Signals then come at each 5-minute candle close. The expiry is 1, 2 or 3 candles later, which lines up with IQ Option's clock-based expiries. By default this downloads 60 days of history, because there are 5× fewer candles per day. Pick your own expiries with `--expiries 5,10,15,30`; each one must be a multiple of 5. Files for 1-min and 5-min candles are kept apart (`data/<asset>_1m.csv` and `data/<asset>_5m.csv`).

**Real markets vs OTC:** real pairs (names without `-OTC`) come from actual interbank trading and are open Monday to Friday only. History can still be downloaded at the weekend. Trades are never scored across a weekend or holiday gap. In live mode, a closed market shows "market closed" instead of signals. IQ Option's payout on real pairs is often lower than on OTC, so pass the real number with `--payout`.

`scan` downloads and tests each asset. Only an asset/expiry that passes **both** checks gets a TRADE verdict:
1. the walk-forward test on the older 80% of candles
2. a final exam on the newest 20% of candles, which are never used to choose any setting

Testing many assets makes lucky passes more likely, and the final exam guards against that. `train` uses the same final exam.
Results go to `scan_results.csv`. Use `--assets GBPUSD-OTC,AUDCAD-OTC` to pick your own list, or `--verbose` to see full reports.

Use the payout IQ Option shows for that asset (for example 0.82 or 0.87). Every signal is also appended to `signals_log.jsonl`, so you can check real results later. Retrain every few days, because OTC behaviour changes.

## Forex AI agent (real forex pairs)

One AI agent that studies all 12 real forex pairs together (EURUSD, GBPUSD, USDJPY, AUDUSD, USDCAD, EURJPY, EURGBP, GBPJPY, AUDCAD, NZDUSD, USDCHF, EURAUD).

**What it looks at on every candle (161+ inputs, never using future candles):**
- **56 candlestick patterns**, modelled on TA-Lib's library: doji family, hammer, takuri, hanging man, inverted hammer, shooting star, marubozu, spinning top, high wave, belt hold, engulfing, harami (+cross), piercing, dark cloud, doji star, kicking, counterattack, homing pigeon, matching low/high, separating lines, on/in-neck, thrusting, tweezer, morning/evening (doji) star, abandoned baby, three white soldiers, three black crows, identical three crows, three inside/outside, two crows, upside-gap two crows, advance block, stalled pattern, unique three river, stick sandwich, tasuki gap, tristar, three-line strike, rising/falling three methods, ladder bottom, breakaway and hikkake. Gap patterns are checked on candle bodies, because 1–5 minute forex candles rarely gap.
- **19 indicator setups with standard settings, each read the textbook way** (buy / sell / neutral vote):
  - RSI(14) 30/70 crosses and zones
  - MACD(12,26,9) signal cross and zero line
  - Bollinger(20,2) re-entry
  - Stochastic(14,3,3) cross below 20 / above 80
  - ADX(14) > 25 with DI direction
  - EMA 9/21 cross and EMA 50/200 trend
  - Ichimoku(9,26,52) TK cross and cloud
  - Parabolic SAR(0.02, 0.2)
  - CCI(20) ±100
  - Williams %R(14) −80/−20
  - SuperTrend(10,3)
  - Keltner(20, 2×ATR)
  - Donchian(20) breakout
  - Heikin-Ashi colour change
  - daily pivot S1/R1 rejection
- **Higher-timeframe trend:** 15m + 1h when trading 1-min candles, or 1h + 4h when trading 5-min candles. It uses closed higher-TF candles only.
- **Session** (Asia, London, New York, London–NY overlap) and day of week.
- **Daily pivot points** (P, R1, S1, R2, S2).
- **Market regime:** trending vs ranging (ADX), volatility rank, efficiency ratio.

The AI is the 3-model ensemble (gradient boosting + logistic regression + history-matching kNN), trained on all pairs pooled. It is tested walk-forward **by time**, then has to pass a final exam on the newest 20% of data. Results are broken down by pair, session and regime.

```bash
python main.py forex --tf 1 --download            # download 12 pairs, train, backtest (1/2/3/5 min)
python main.py forex --tf 5 --download            # 5-min candles: 5/10/15 min expiries
python main.py forex-live --asset EURUSD --tf 1 --dashboard   # live analysis report + CALL/PUT
```

Leave out `--download` to reuse candles you already have. The live report shows the session, regime, higher-TF trend, the patterns found, which indicators are bullish or bearish, and the verdict for each expiry. A verdict is CALL or PUT only when that expiry passed the backtest, the confidence is high enough, and all 3 AI models agree.

**Live signals for your demo account.** Every CALL/PUT is **scored automatically** when it expires. You see `✔ WIN` / `✘ LOSS` and a running score (wins, losses, win %, profit in stakes), so you can compare it with your demo results. Results go to `results_log.jsonl`. The terminal beeps on each signal.

```bash
python main.py live --strategy fade_level --asset EURGBP --expiry 2 --dashboard   # a rule
python main.py forex-live --asset EURGBP --tf 1 --dashboard                      # the AI agent
python main.py forex-live --asset EURGBP --tf 1 --show-all                       # + paper-track the AI's lean
```

**Which pair is best for my expiry?** Run `best` with your expiry (2, 3, 5, 10 or 15 minutes, or any other number):

```bash
python main.py best --expiry 5                          # rank all pairs for fade_level at 5 min
python main.py best --expiry 3 --session now            # only trades in the current session
python main.py best --expiry 2 --strategy all           # search every strategy (more luck risk)
python main.py live --strategy fade_level --asset auto --expiry 5 --dashboard   # trade the pairs that passed
```

Pairs are ranked by a **cautious** win rate (95% confidence), not the raw one, so a lucky 70% on 15 trades never beats a solid 58% on 800. A pair is ✓ recommended only if that cautious win rate beats break-even **and** its newest 20% of candles (final exam) does too. If nothing passes, `best` says so, and `--asset auto` refuses to start. It uses the 1-minute candles already in `data/`. Refresh them with `python main.py scan --market real --days 14`.

**In the app:** when a rule runs live with `--dashboard`, the **Best pair & expiry** panel shows 2m / 3m / 5m / 10m / 15m with the best pair for each (✓) or "none". Tap an expiry to see every pair ranked, switch between **All day** and **This session**, and tap **Use** (or **Use all ✓**) to switch the live agent to that pair and expiry. It applies from the next candle, with no restart. At the top, **Right now** shows the best pair and expiry for the session that is open now (from your phone's clock), with a countdown to the session's end and a **Use** button. **Best by session** lists Asia / London / London–NY overlap / New York in your local time, with the best ✓ pair for each. Rankings refresh every 5 minutes.

**Push notifications to your phone:** run `python main.py notify-setup` once, then install the free **ntfy** app and subscribe to the topic it prints. Every live signal then arrives as a phone notification, even when the dashboard is closed. WIN/LOSS results arrive too, as quieter alerts. Turn those off with `NTFY_RESULTS=0` in `.env`. Only the pair, direction, expiry, price and score are sent, never your login. The topic name works like a password, so keep it private.

**Next 15 minutes (forecast view on the dashboard):** for each watched pair it shows a chart of the last hour and a cone of where price will most likely be over the next 15 minutes (50 / 80 / 95% ranges, from current volatility). It also shows how often that 80% range was actually right lately, the trend on 15m and 1h, trending vs ranging, quiet/normal/wild volatility, and the next typical busy (news) time in your local time. **Direction is not guessed.** It shows "≈ 50/50" unless a proven playbook signal is firing, because 5–15-minute direction tested at 49–52% (a coin flip) on your data.

**PLAYBOOK (keep only what wins):** `python main.py optimize --payout 0.85 --download` refreshes candles for all pairs. It then tests every strategy × pair × expiry (2–15 min) × session, about 7,500 combinations, and keeps only those that beat break-even on **all three periods**: the oldest 50% (at 99% confidence, because so many combinations are searched), the next 25% and the newest 25%. Your **real live results** count too: a combination with 15+ live trades below break-even is removed. The kept combinations go to `playbook.json`, and the removed strategies are listed. `python main.py live --playbook --dashboard` then trades **only** the playbook. Every other pair and strategy shows WAIT. If the playbook is empty, nothing has a proven edge, and it gives no signals. Re-run `optimize` every few days so it learns from new candles and your latest live results.

**STRICT mode (default for live rules):** only pairs that passed the backtest at your payout (✓) give signals. Every other pair shows **WAIT / no edge** and never notifies you. If no pair qualifies, the app says **"No proven edge right now – WAIT, don't trade."** Always pass your real IQ Option payout, for example `--payout 0.85`. Use `--all-signals` only to watch unverified pairs for comparison. No strategy wins every trade: the best edge found (EURGBP) wins about 58%, so about 4 in 10 trades still lose.

**Check your real results:** `python main.py report --payout 0.85` splits your live results (`results_log.jsonl`) by session, pair and expiry. If some sessions lose, trade only the good ones: `--sessions asia` (or london, overlap, newyork, comma separated). Outside those sessions everything shows WAIT.

**AUTO mode (recommended):** `python main.py live --strategy fade_level --asset auto --dashboard` watches **all pairs**, each with **its own best expiry** (2/3/5/10/15 min) from the ranking: the current session's ranking or the all-day one. Pairs are ranked #1, #2, …, and the ranking refreshes every 5 minutes and when the session changes. The **Signal board** shows every pair's expiry and **▲ CALL / ▼ PUT** or **WAIT**. Pairs that passed the backtest show ✓, and the others are labelled unverified. To get notifications only for ✓ pairs, add `NTFY_UNVERIFIED=0` to `.env`. In the app, **Auto: all pairs** turns auto mode back on after you pick a single pair.

**Several pairs at once:** `--asset EURGBP,EURUSD,GBPUSD` or `--asset all` (12 pairs). Each pair is labelled **✓ tested** if the rule passed the backtest on it (read from `strategy_results_1m.csv`) or **unverified**. Each pair gets its own live score, so you can compare them.

`--show-all` also shows the AI's lean whenever its confidence is 55%+, even for expiries that did not pass the backtest. These are marked **(unverified)** and scored separately. Use it to see for yourself how the raw AI does live.

**Rule-based setups** (tested with `strategy`): `trend_pullback` (higher-TF trend + ADX + RSI turn + pattern), `range_reversal` (ADX < 20 range + Bollinger/RSI extreme + reversal pattern), `committee_5` / `committee_7` (5+ / 7+ of the 19 setups agree).

## Test your own strategy idea

```bash
python main.py strategy --list                 # the built-in strategies
python main.py strategy --name all             # test all of them on every 1-min file in data/
python main.py strategy --name all --tf 5      # same on 5-min candles (5/10/15 min expiries)
python main.py strategy --name ema_cross --assets EURUSD-OTC,GBPUSD-OTC
```

`channel_up`, `channel_up_50` and `channel_any` are the **channel bounce** idea: price zig-zags inside a trend channel, PUT at the upper line and CALL at the lower line. The channel is built only from earlier candles. It needs 2+ swing touches on each side, and a signal needs a rejection candle (red at the top, green at the bottom).

`breakout_channel`, `breakout_channel_50`, `breakout_level` and `breakout_level_50` are the **breakout** idea: a channel, or a flat support/resistance level touched 2+ times, then a candle **closes** outside it. A close above is a CALL and a close below is a PUT.
`fade_channel`, `fade_channel_50`, `fade_level` and `fade_level_50` trade the opposite way, betting on a false breakout.

**Testing on new data only:** `--since 2026-12-05` counts only trades from that date on. Download fresh candles first (`collect`), then test a rule that passed earlier on candles it has never seen.
**Live rule signals:** `python main.py live --strategy fade_level --asset EURGBP --expiry 2` prints CALL/PUT the moment the rule fires. Signals are logged to `rule_signals_log.jsonl`. Use the PRACTICE account.

It uses candles already downloaded by `collect`/`scan`, so no internet is needed and results take seconds.
A rule PASSES only if its win rate beats break-even with 95% confidence and also on the newest 20% of candles.
New rules go in `otcagent/strategies.py`: write a function that returns +1 (CALL), -1 (PUT) or 0 for each candle, then add it to `STRATEGIES`.

## Honest limits

- OTC prices are generated by the broker. They are not a real market, and the broker can change how they behave at any time.
- No indicator or AI can promise a fixed win rate. The backtest is an estimate, and live results are usually somewhat worse.
- `iqoptionapi` is unofficial and may break or violate the broker's terms. Use the PRACTICE account.
- Forward-test on the demo account for at least 1–2 weeks and compare `signals_log.jsonl` with real outcomes before you risk money.

## Tests

`python -m pytest -q`: checks that there is no look-ahead in features, that the agent finds a planted pattern, and that it refuses to trade on pure noise.
