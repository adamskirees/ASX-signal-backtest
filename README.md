# ASX Signal Backtest

Research, backtest and live-scan trading signals on ASX stocks, with alerts to Discord / IFTTT.
The first strategy family is the **golden cross** in two views:

| View | Bars | Default | Holding | Config name |
|---|---|---|---|---|
| Long-term investing | Weekly (Fri close) | 10/40 SMA, slow MA rising, liquid stocks only | Years | `weekly_long` |
| Short-term trading | Daily | 20/50 EMA, long only (shorts lost money in testing) | Days-weeks | `daily_fast` |

Also configured as comparisons: `weekly_15_60`, `weekly_5_55` (the old Colab versions) and `daily_50_200` (the textbook cross).
All settings live in [`config/strategies.yaml`](config/strategies.yaml). Add a variant by copying a block and renaming it.

## How signals are defined

* **Golden cross**: the fast MA closes above the slow MA on a **completed** bar. **Death cross** is the reverse.
* Weekly bars only count once Friday's close is in, so a mid-week run never acts on a half-built week.
  Daily bars count after 5pm Sydney time.
* Trades are filled at the **next bar's open**, never the signal bar's close. That's the price you could actually get.
* Prices are dividend- and split-adjusted, which matters for high-yield ASX stocks.
* Filters only gate *entries*: `slope_bars` (the slow MA must be trending your way) and `min_turnover`
  (the median daily $ turnover must be large enough that a $10k order doesn't move the price).

## Entry filters (confirmation)

Any strategy can require extra evidence before buying. Set it under `filters:` in `config/strategies.yaml`
([details](src/asx_signals/signals/filters.py)):

| Filter | Meaning |
|---|---|
| `weekly_trend` | weekly fast MA above slow MA (`within_weeks: N` = weekly golden cross in the last N weeks; `exit: true` = also sell on a weekly death cross) |
| `market_trend` | benchmark above its N-week average (bull market only) |
| `relative_strength` | stock beating the benchmark over the last N bars |
| `volume` | signal-bar volume at least `mult` × its recent average |

`entry: cross` (default) buys only on the cross bar. `entry: state` buys on the first bar where the trend **and every
filter** agree, whichever turns true last. For example, the weekly trend turns up while the daily is already up.

## How results are measured

`backtest` writes four CSVs per strategy to `reports/<strategy>/`:

* `events.csv` / `event_summary.csv`: an **event study**. Every entry signal across the whole universe is pooled, and
  returns are measured 6m/1y/2y/3y later (weekly) or 1w/2w/1m/3m (daily), **vs the ASX 200 over the same window**.
  `mean_excess` and `beat_index_rate` are the numbers to watch: a positive raw return in a rising market proves nothing.
* `trades.csv` / `trade_summary.csv`: trade-by-trade results (enter on the cross, exit on the opposite cross), after commission and slippage.
* `portfolio_*.csv`: a **portfolio simulation**. It starts with $250k, runs 25 slots × $10k, and every stock competes for the slots.
  Signals are filled at the next open, the strongest 6-month momentum wins when slots run out, and cash drag and skipped
  signals are included. Results include CAGR, max drawdown, Sharpe and calendar-year returns vs the benchmark.
  This is the closest thing to "what would my account have done".
* The benchmark is **STW** (the ASX 200 ETF), whose adjusted prices include dividends like the stock prices do.
* Every summary is split into **train** (before `train_test_split`) and **test** (after). Tune on train only. If an edge
  disappears in test, it was curve-fitted.

Known limitation: Yahoo only serves stocks that are still listed, so failed/delisted companies are missing. This
flatters results (survivorship bias). A survivorship-free source (e.g. Norgate) is on the roadmap.

## Quick start (Cloud Shell, laptop or Colab)

```bash
git clone https://github.com/adamskirees/ASX-signal-backtest.git
cd ASX-signal-backtest
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest -q                                            # unit tests, synthetic data, ~5s

python -m asx_signals strategies                     # list strategies
python -m asx_signals update-data                    # first run downloads ~25y of history (several minutes)
python -m asx_signals backtest --strategy weekly_long
python -m asx_signals backtest --strategy all
python -m asx_signals scan --strategy weekly_long    # what crossed on the latest completed bar?
python -m asx_signals check-tickers                  # any watchlist codes renamed/delisted?
```

Later `update-data` runs only fetch the last few days.

### Alerts

```bash
export DISCORD_WEBHOOK_URL="https://discord.com/api/webhooks/..."
export IFTTT_KEY="..."            # from https://ifttt.com/maker_webhooks -> Documentation
export IFTTT_EVENT="asx_signal"
python -m asx_signals scan --strategy weekly_long --update --notify discord ifttt
```

IFTTT receives `value1` = title, `value2` = the signal list, `value3` = strategy, so one applet can send a phone
notification *and* add a row to a Google Sheet.

### Run backtests on GitHub instead

Go to **Actions → backtest → Run workflow** and pick a strategy. When it finishes, download `backtest-reports` from the run page.
It also runs automatically every Saturday.

## Repo layout

```
config/strategies.yaml     strategy parameters, costs, position sizing
config/watchlist.txt       tickers (one per line), auto-checked against Yahoo when changed
config/ticker_changes.yaml renamed / merged / delisted codes removed from the watchlist, and why
src/asx_signals/
  data/     yahoo.py (download), store.py (local cache + incremental update), bars.py (adjust, weekly, completed-bar logic)
  signals/  indicators.py, golden_cross.py
  backtest/ events.py (forward returns vs index), trades.py (per-stock trades + costs), portfolio.py (25-slot account), runner.py
  live/     scan.py (latest-bar alerts), notify.py (Discord, IFTTT)
  cli.py    command line
tests/      unit tests on synthetic prices (crosses, no look-ahead, weekly completeness, costs, cache)
legacy/     original Colab code, kept for reference only
Dockerfile  Cloud Run Job image
```

## Roadmap

1. ✅ Golden cross (weekly + daily), honest baseline backtest
2. ✅ Entry filters: weekly confirmation, market trend, relative strength, volume
3. Walk-forward parameter selection (choose MA windows on past data only, test on the next window)
4. ✅ Portfolio simulation: 25 slots × $10k, momentum ranking when more signals fire than slots are free
5. Oversold-reversal (CSL-type) signals; candlestick pattern library; feature store + ML
6. Signal tracking sheet (auto-updated), full-ASX universe, survivorship-free data
7. Interactive Brokers paper trading, then live
