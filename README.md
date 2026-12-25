# ASX Signal Backtest

Research, backtest and live-scan trading signals on ASX stocks, with alerts to Discord / IFTTT.
The first strategy family is the **golden cross** in two views:

| View | Bars | Default | Holding | Config name |
|---|---|---|---|---|
| Long-term investing | Weekly (Fri close) | 10/40 SMA trend up and slow MA rising, whichever comes last; liquid stocks only | Years | `weekly_long_state` (live; `weekly_long` = buy only on the cross week) |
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

## Daily live signals (GitHub Actions)

[`.github/workflows/daily-scan.yml`](.github/workflows/daily-scan.yml) runs every weekday evening (6:47pm Brisbane via the exact-time trigger below):

1. refreshes prices
2. scans the live strategies (`daily_fast_wk_state`, `reversal_daily_selloff`, plus `weekly_long_state` on Fridays)
3. sends BUY/SELL alerts to Discord and IFTTT (on Fridays it always sends, as a heartbeat)
4. appends every signal to `live/signal_log.csv` on the `backtest-results` branch
5. rebuilds the **Google Sheet** from that log (see below)

Each BUY alert says how many shares make one $10k position and the next close that would sell it, for example:

```
#1 BUY ARG.AX     9.200  score 0.95, 6m +12%
      ~1,086 shares ($9,991) | sells if next close < 8.950 (-2.7%, 20/50 EMA cross)
```

For trend strategies, that price is solved exactly from today's moving averages and moves daily. For reversal strategies, it's
the stop loss, or the trailing stop once that is higher. The sheet's **Open positions** tab shows the same exit price
for every position, and how far away it is. A signal blocked by the built-in rules now says which one blocked it
(`50-day avg not rising`, `turnover < $500k/day`).

The log works as a **paper portfolio**. SELL alerts are only sent for stocks the scan told you to BUY, either on the
strategy's exit signal or on its stop-loss rules. Crosses blocked by filters are logged as `BUY_FILTERED`, so the filters
can be judged live too. The run page shows the **live track record**: every paper position's return compared with STW
over the same dates.

Setup: add `DISCORD_WEBHOOK_URL` and/or `IFTTT_KEY` (and optionally `IFTTT_EVENT`) under **Settings → Secrets and
variables → Actions**. To change which strategies are live, edit `DAILY_STRATEGIES` / `FRIDAY_STRATEGIES` at the top of
the workflow. To run it now, use **Actions → daily-scan → Run workflow**.

### Exact-time trigger (recommended)

GitHub starts scheduled runs late, sometimes by hours. So an external timer starts the scan at an exact
time, and GitHub's own schedule is kept only as a fallback. Whichever arrives second sees that the bar was
already scanned (`live/last_scan.txt`) and stops, so alerts never come twice.

1. **GitHub token:** GitHub → your profile → Settings → Developer settings → Personal access tokens →
   *Fine-grained tokens* → Generate. Repository access: only `ASX-signal-backtest`. Permissions: **Actions: Read
   and write**. Set an expiry, then copy the token.
2. **Timer:** Google Cloud Scheduler (in your existing Google Cloud project; a few jobs are free) or cron-job.org:
   - schedule `47 18 * * 1-5`, timezone `Australia/Brisbane`
   - **POST** `https://api.github.com/repos/adamskirees/ASX-signal-backtest/actions/workflows/daily-scan.yml/dispatches`
   - headers: `Authorization: Bearer <token>`, `Accept: application/vnd.github+json`,
     `Content-Type: application/json`
   - body: `{"ref": "main", "inputs": {"timer": "true"}}`

`timer: true` makes the run behave like the scheduled one: there's no "nothing new" message on quiet weekdays,
and it skips if the bar was already scanned. Runs started by hand from the Actions tab always run and always send.

### Friday reversal radar

Every Friday (and on manual runs) a second Discord message lists the stocks that are **set up** for the reversal BUY but
haven't triggered yet. "Set up" means the stock fell 25%+ below its 200-day average in the last 60 days after a long
uptrend, and is still below that average. For each one it gives the exact **trigger price**: tomorrow's close above
this puts the stock back over its 20-day average, which is the BUY signal. It also gives how far away that is, how far
the stock is off its 1-year high, and how many days are left before the setup lapses. The top line says whether the
market filter is on (ASX 200 below its 40-week average). If it isn't, a trigger doesn't count, so the list is watch-only.

```
Ticker      Close  Trigger    Gap vs 200d  off hi  left
CSL.AX    142.100  149.338  +5.1%    -35%    -43%   60d
```

The sheet's **Radar** tab is rebuilt every day with the full list. Run it any time with
`python -m asx_signals radar --log live/signal_log.csv`.

### Seeding the paper portfolio from the backtest

Live tracking began on 30 Sep 2026, so stocks bought before that (Domino's, GrainCorp, ...) were never logged.
`python -m asx_signals seed --reports reports --strategy daily_fast_wk_state,reversal_daily_selloff,weekly_long_state`
copies the backtest portfolio's still-open positions into the log as BUYs with reason `seeded from backtest`. The
signal date is the original one, and the price is the backtest fill. Stocks already held live, and slots beyond the limit (35),
are left out. From then on they're managed like any other position: SELL alerts, stops, and the exit price in the
sheet. The sheet marks each position's **Origin** (live or seeded). The Summary has an extra
"… - live signals only" row, so the record of signals actually sent stays separate.

### Dividends and franking (reversal and weekly strategies)

Dividends are worked out from the stored prices: each ex-dividend date shows up as a step in AdjClose/Close.
- **Reversal and weekly BUY alerts** get an extra line, for example
  `yield 5.3% (gross 7.5%) | next ex-div ~Dec 2026 (3 mo) *window*`.
- The **Open positions** and **Radar** tabs get columns for yield, grossed-up yield, the estimated next ex-date and
  "Within 3 months".
- The **next ex-date** is last year's matching ex-date moved forward a year, so each company's own cycle is used.
- **Franking** comes from `config/franking.csv` (one row per watchlist stock, blank = unknown). Fill in the % to see
  the grossed-up yield (30% company tax rate).

These are estimates: check the company's announcements for the real dates. Special dividends inflate the trailing
yield.

### Google Sheet tracking

After each scan, `python -m asx_signals sync-sheet` rebuilds four tabs from the log:

| Tab | What's in it |
|---|---|
| **Summary** | per strategy: open positions and their average return vs index; closed trades, win rate, average return vs index, average days held; how many BUYs were skipped (no free slot) or blocked by filters |
| **Open positions** | every paper position marked to the latest close, with the index return over the same dates |
| **Closed trades** | finished paper trades with return, vs index, days held and exit reason |
| **Radar** | reversal setups not triggered yet, with trigger prices (see above) |
| **Signals** | every logged row, newest first |

Those four tabs are overwritten every run, because the log is the master copy. Other tabs you add are left alone, so
build your own charts on a separate tab. Setup:

1. Google Cloud Console → enable the **Google Sheets API**, then create a **service account** and download a JSON key.
2. Share the sheet with the service account's email (`...@...iam.gserviceaccount.com`) as **Editor**.
3. Add repo secrets `GOOGLE_SERVICE_ACCOUNT_JSON` (the whole key file) and `GOOGLE_SHEET_ID` (the id from the sheet's URL; the
   full URL works too).

If the secrets aren't set, the step is skipped. `sync-sheet --dry-run DIR` writes the tabs as CSVs instead.

### Holdings watch (shock drops on what you own)

Each scan also checks every stock you own: the stocks in a **MY HOLDINGS** tab you create (only a **STOCK** column
is needed; ACCOUNT, SHARES, BUY PRICE and NOTES are optional) plus every open row of REAL LIFE TRADES. Both tabs
are only read. Stocks that aren't on the watchlist are downloaded too. Discord alerts:

| Alert | When | Why |
|---|---|---|
| **SHOCK** | the close fell 8%+ on 3x+ its normal (20-day median) volume | check the news; watch the next day |
| **DAY 2** | the day after a shock, it closed lower again | since 2018, uptrend stocks doing this lagged the index by ~14% over the next year (no dividend: ~27%) |
| **TREND** | the 20-day EMA crossed below the 50-day | the trend strategy's sell rule; MY HOLDINGS and "own pick" trades only (strategy trades get their own SELL) |

The numbers come from `analysis/shock_drop_study.txt` (research log finding 16): PEXA on 1–2 April 2026 is the
example. Quiet days send nothing; Fridays and manual runs send the full list. The **Holdings watch** tab is rebuilt
every scan. Locally: `python -m asx_signals holdings --from-csv holdings.csv --trades-csv trades.csv`.

## Ranking (and your fundamentals score)

When more stocks signal BUY than there are free slots, the best score wins, in both the backtest and the live
alerts. The score is a weighted average of percentile ranks across the watchlist ([`ranking.py`](src/asx_signals/ranking.py)):

```yaml
ranking:
  weights:
    momentum: 1.0       # 6-month price return
    fundamentals: 0.0   # your own score, see below
```

Live BUY alerts are listed best first, e.g. `#1 BUY WOW 39.200  score 0.81, 6m +12%, fund 72`. BUYs beyond the
free slots (35 per strategy) are shown as `[paper full - signal still valid]` and logged as `BUY_SKIPPED`, so the paper
portfolio follows the backtest exactly. The label is about the paper portfolio only: the signal itself is as valid as
one that got a slot, and it is still logged and measured.

**Best signals of the week (Fridays, Dec 2026).** After the Friday scan (and on manual runs) a second Discord message lists
the past week's trend and weekly BUYs - taken or `[paper full]` - one line per stock, ranked by points: 50 × momentum
score + half the fundamentals score (no file counts as 45), +15 for a ⭐ North Star, −15 if under $1. Each line shows the signals and dates, the price
move since the first signal, the fundamentals score, the yield, and flags (LIC, under $1 = speculative, in the paper
portfolio or not). It only reads the signal log, so the paper portfolio and its results are untouched. Run it any time:
`python -m asx_signals best-week --log live/signal_log.csv --top 10`; the latest copy is saved as
`live/latest_best_week.txt` on `backtest-results`.

**⭐ NORTH STAR (Dec 2026).** A BUY is tagged `⭐ NORTH STAR` when the other strategy of the pair
(`daily_fast_wk_state` ↔ `weekly_long_state`) also gave the same stock a BUY (taken or `[paper full]`) within the
4 weeks before, or in the same scan, e.g. `⭐ NORTH STAR: daily trend BUY 07 Dec as well`. The log's reason gets
`, north star`, so it also shows in the Signals tab. It is a tag only: ranking, slots and exits are unchanged.
Why: trend BUYs with a weekly BUY within ±4 weeks did better than lone ones in both periods (2005–2017: win 47% vs 37%,
avg trade +6.8% vs +3.9%, PF 2.86 vs 2.12; 2018+: win 40% vs 31%, +4.1% vs +2.4%, PF 1.84 vs 1.52; better in 7 of 9
years since 2018), see `analysis/dual_signal.txt` on `backtest-results`. Better odds, not a sure thing.

**Adding fundamentals:** put your scores in [`config/fundamentals.csv`](config/fundamentals.csv), one row per ticker
per date (`date,ticker,score`, higher = better, any scale), then set `fundamentals` to a weight such as `0.5`. Scores
are point-in-time: each applies from its date until that ticker's next row. If the file includes history, backtests
can test whether your score adds value without any look-ahead.

### Importing the broker exports from Google Drive

The **fundamentals** workflow (Actions tab → fundamentals → Run workflow) reads every spreadsheet in your Drive
folder ([`fundamentals/`](src/asx_signals/fundamentals)) and writes two Sheet tabs: **Fundamentals** (one row per
stock: latest annual and half-year periods, dividend file, results dates, status, anything that looks wrong) and
**Fundamentals files** (how each file was recognised). Setup: the Drive API enabled in the service account's
project, the folder shared with the service account's email, and its id in the `GOOGLE_DRIVE_FOLDER_ID` secret.

- `.xls` (Excel 2003 XML or old binary) and `.xlsx` both work; the type is read from the file contents.
- Financial downloads can have any name - the stock code is inside the file. Annual vs half-year is read from the
  ratio sheet (`Year End` vs `Interim`). Bank and insurer layouts are recognised.
- **Dividend and announcement exports must start with the stock code**: `WTC_dividends.xls`,
  `WTC_announcements.xlsx`. No dividend file = the company pays nil (checked against the DPS line).
- Several downloads of the same stock are fine: the one covering the latest period wins (restatements).
- Results dates: the price-sensitive results announcement when the announcements file has it, otherwise
  period end + 2 months (the ASX deadline), so backtests only use a result once it was public.
- The files are only downloaded for the run; nothing from them is committed and the run log shows periods and
  flags only, never the figures. Locally: `python -m asx_signals fundamentals --source path/to/folder`.

## Strategy types

| `kind:` | Idea | Key settings |
|---|---|---|
| `golden_cross` (default) | trend-following: fast MA crosses above slow MA | `fast`, `slow`, `ma_type`, `filters`, `entry` |
| `oversold_reversal` | the "CSL setup": a stock with a prior long-term uptrend falls far below its long-term average, then turns | `reversal: {min_discount, lookback, trigger, quality_bars, target_pct}` ([details](src/asx_signals/signals/reversal.py)) |
| `combo` | several strategies share one 35-slot portfolio; each position keeps its own strategy's exits | `combine: [strategy, strategy, ...]` (first = first pick of slots) |

Any strategy can add price-based exits: `exits: {stop_loss_pct: 0.15, trailing_stop_pct: 0.2, max_hold_bars: 250}`.

## Walk-forward testing (the honest scorecard)

`python -m asx_signals walk-forward` runs every candidate in `walk_forward.families`: named strategies,
parameter grids, and "just hold the index". Each January it picks the one with the best Sharpe ratio over the
previous 5 years, using only past data, and trades it for that year. The chained years are a genuine
out-of-sample record, compared with sticking to any single strategy. If the walk-forward line can't beat the
index, the good-looking backtests were luck or hindsight.

## Candlestick patterns

[`signals/candles.py`](src/asx_signals/signals/candles.py) detects 17 patterns (hammer, engulfing, morning star,
three white soldiers and more), each checked against the prior trend. Use them as an entry filter
(`filters: {candle: {patterns: [...], within: 3}}`), or measure them:
`python -m asx_signals candle-study --timeframe daily` pools every occurrence across the watchlist and reports
returns vs the index afterwards, split into train and test periods.

## How results are measured

`backtest` writes four CSVs per strategy to `reports/<strategy>/`:

* `events.csv` / `event_summary.csv`: an **event study**. Every entry signal across the whole universe is pooled, and
  returns are measured 6m/1y/2y/3y later (weekly) or 1w/2w/1m/3m (daily), **vs the ASX 200 over the same window**.
  `mean_excess` and `beat_index_rate` are the numbers to watch: a positive raw return in a rising market proves nothing.
* `trades.csv` / `trade_summary.csv`: trade-by-trade results (enter on the cross, exit on the opposite cross), after commission and slippage.
* `portfolio_*.csv`: a **portfolio simulation**. It starts with $350k, runs 35 slots × $10k, and every stock competes for the slots.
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
python -m asx_signals walk-forward                   # out-of-sample strategy selection (slow)
python -m asx_signals candle-study                   # how candlestick patterns performed
python -m asx_signals scan --strategy daily_fast_wk_state --log live/signal_log.csv   # live scan + log
python -m asx_signals track-record --log live/signal_log.csv                          # live results so far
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
config/watchlist.txt       tickers (one per line), auto-checked against Yahoo when changed. Nov 2026: widened to the
                           whole S&P/ASX 300 plus other stocks trading $500k+/day (no listed funds), ~430 stocks
config/ticker_changes.yaml renamed / merged / delisted codes removed from the watchlist, and why
src/asx_signals/
  data/     yahoo.py (download), store.py (local cache + incremental update), bars.py (adjust, weekly, completed-bar logic)
  signals/  indicators.py, golden_cross.py, reversal.py, candles.py, filters.py, strategy.py (build_signals)
  backtest/ events.py, trades.py, portfolio.py (25-slot account, multi-strategy sleeves), exits.py, walkforward.py, runner.py
  live/     scan.py (latest-bar alerts), notify.py (Discord, IFTTT)
  cli.py    command line
tests/      unit tests on synthetic prices (crosses, no look-ahead, weekly completeness, costs, cache)
legacy/     original Colab code, kept for reference only
Dockerfile  Cloud Run Job image
```

## Roadmap

1. ✅ Golden cross (weekly + daily), honest baseline backtest
2. ✅ Entry filters: weekly confirmation, market trend, relative strength, volume
3. ✅ Walk-forward selection (choose strategy/settings on past data only, trade the next year)
4. ✅ Portfolio simulation: 35 slots × $10k (25 until Nov 2026), momentum ranking when more signals fire than slots are free
5. ✅ Oversold-reversal (CSL-type) signals, combo portfolios, candlestick library; next: feature store + ML
6. ✅ Signal tracking sheet (auto-updated Google Sheet); next: full-ASX universe, survivorship-free data
7. Interactive Brokers paper trading, then live
