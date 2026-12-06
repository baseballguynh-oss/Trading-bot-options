# valbot: a valuation-driven options bot

valbot values every S&P 500 company (minus REITs) each day with several
fundamental models (DCF, residual income, dividend discount, comparables, Graham,
EPV, with a reverse DCF as a sanity check). It combines them into a consensus fair
value with a confidence score. When a stock trades well below that value, it buys a
call option that expires after the gap is expected to close. The strike is picked by
expected value. Positions are closed on target, on a broken thesis, at a premium
stop, or at the hold cap. Each position can roll once; the new contract is bought only
at the session after the old one has sold in full, so a roll never leaves two
positions open. Every decision (buy, skip,
sell, roll, N/A model) is stored with a plain-language reason. A daily Markdown
summary explains what the bot did and why.

**PAPER TRADING ONLY by default.** The bot is built for an Alpaca paper account
(for example the $100k paper account). Live trading needs three separate deliberate
steps (see [Live trading](#live-trading-and-why-it-is-gated)).

## Risks: read this first

- Long calls can and often do expire worthless. Each trade can lose 100% of its
  premium. The premium stop (50%) needs a quote to trigger; gaps and halts skip past it.
- Valuation models can be wrong for long periods. "Cheap" stocks can stay cheap or
  get cheaper, and a gap that closes after the option expires is still a loss.
- The backtest is optimistic. Options before 2024 are synthetic, and the universe
  has survivorship bias (see [Known limitations](#known-limitations)). Expect live
  results to be worse than the backtest.
- Alpaca's free option data is indicative and delayed. Fills can differ from the
  quotes the bot saw.
- This is software. It has bugs. Watch the daily summaries and the account, and use
  the kill switch when anything looks wrong.

## Install

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e .            # or: pip install -e ".[dev]" to run the tests
cp .env.example .env        # then edit .env
```

Fill in `.env` (never commit it; it is in `.gitignore`):

| Variable | Value |
|---|---|
| `ALPACA_API_KEY` | your Alpaca **paper** API key (Alpaca dashboard, Paper account, API keys) |
| `ALPACA_SECRET_KEY` | the matching paper secret |
| `ALPACA_PAPER` | `true` (keep it) |
| `SEC_CONTACT_EMAIL` | your email address. SEC EDGAR requires a contact email in the `User-Agent` of every request. |

Keys are read only from the environment or `.env`, never from code or config files.
Prices, fundamentals extras, rates and earnings dates come from yfinance and need no
key. Fundamentals come from SEC EDGAR (no key, but the email above is required).
Option chains, quotes and orders come from Alpaca.

Run the tests (offline; network tests are skipped):

```bash
pip install -e ".[dev]"
pytest -q
```

## Workflow

1. **Backtest:** `valbot backtest`. This runs the walk-forward backtest
   (train 2010-2018, test 2019 to today). It writes `calibration.json` and a report
   under `reports/backtest/<date>/report.md`. The first run downloads a lot of data
   and takes hours. Later runs reuse the cache in `data/cache/`.
2. **Read the report.** Check the gate verdict, the out-of-sample metrics, the
   survivorship note and the known limitations. Buys (new entries and the buy leg of
   a roll) are blocked unless `calibration.json` has `gate_passed: true`. Sells (exits
   and roll-outs) are never blocked by the gate: closing risk is always allowed.
3. **Scan:** `valbot scan` (after the close). It values the universe, decides exits,
   rolls and entries, saves them as pending intents, and writes and prints the daily
   summary. **It never places orders.** It works without a passing gate, so you can
   watch what the bot *would* do.
4. **Trade:** `valbot trade` (next morning, market open). It executes the previous
   trading day's pending intents as limit orders at live quotes. Buys need a passing
   backtest gate; sells always go.
5. **Run:** `valbot run`. This starts the scheduler, which does steps 3-4 every
   trading day by itself.

## CLI commands

All commands accept `--config PATH` (a YAML file merged over
`config/default.yaml`) and `-v` (debug logging). Exit codes: `0` ok, `1` error
(for example missing keys or email), `2` blocked (buys blocked by the backtest gate,
live confirmation refused, `--force` in live mode, or a database holding open positions
or pending intents of the other trading mode).

| Command | What it does |
|---|---|
| `valbot scan` | Refreshes EDGAR data for companies with new filings, records the day's fills, values the universe, decides exits/rolls/entries, and saves them as pending intents. Writes `reports/daily/YYYY-MM-DD.md` and prints it. **Never places orders.** |
| `valbot trade [--force]` | Executes the pending intents of the **previous trading day** (Alpaca calendar), sells first, as DAY limit orders priced from live quotes and rounded to the option tick ($0.01 below $3, $0.05 from $3; buys round up, sells down). Buys are blocked unless the backtest gate passed; sells (exits, roll-outs) always execute. Each buy is re-checked at its execution limit: its quantity is capped at the per-trade budget and the risk limits are checked again. `--force` overrides a failed or missing gate **in paper mode only**; the override is stored in `runs` and shown in every daily summary. Intents older than the previous trading day are never executed, so a stale backlog can't trade at old prices. Fills are recorded first. A sell for a position that is already closed is dropped, and a sell is never larger than the open quantity minus the bot's other working sells. Does nothing on a market holiday. |
| `valbot run [--force]` | Scheduler (America/New_York, Mon-Fri, trading days only per the Alpaca calendar): 07:00 refresh data; 09:45 execute (as `trade`, gate re-checked every day); 16:30 cancel the bot's unfilled orders, record fills, scan, and write the daily summary. |
| `valbot backtest [--start YYYY-MM-DD] [--end YYYY-MM-DD] [--skip-sensitivity]` | Walk-forward backtest and calibration. Writes `calibration.json` and the report (Markdown + PNG). `--end` defaults to today. Prints a warning when the train window is shorter than 3x the 548-day horizon. The IV-multiplier sensitivity (re-runs of the test window at 0.9 and 1.3) adds about 50% to the runtime; `--skip-sensitivity` leaves it out of the report. |
| `valbot report [--date YYYY-MM-DD]` | Writes and prints the daily summary for a date (default today) from the local database. |
| `valbot status` | Mode, kill switch, buy gate and open positions. Offline (local database only). |
| `valbot kill [--flatten]` | Turns the kill switch on (a `KILL` file in the data dir) and cancels the bot's open orders. Your own orders on the account are left alone. `--flatten` also sells every open position with limit orders. See [Kill switch](#kill-switch). |
| `valbot unkill` | Clears the kill switch. |

## Configuration

Every threshold lives in [`config/default.yaml`](config/default.yaml): valuation,
consensus and trade gate, options (timing, strike, filters), exits, risk limits,
backtest, backtest gate, trading (mode, timezone, job times) and paths. Override
values with your own YAML file and `--config`, for example:

```yaml
# my.yaml
risk: {max_positions: 5}
paths: {data_dir: /srv/valbot/data, db: /srv/valbot/data/valbot.sqlite}
```

```bash
valbot --config my.yaml status
```

Paths in the config are relative to the directory you run `valbot` from.

## Survivorship note

Universe = today's index members; companies that failed or left the index are absent, so results are optimistic.

## Live trading and why it is gated

Live trading uses real money and can lose all of it. It needs **all three** of these:

1. `trading.mode: live` in your config file,
2. `ALPACA_PAPER=false` in `.env` (with live keys), and
3. typing `I UNDERSTAND THIS USES REAL MONEY` at the prompt. Each process asks once,
   when it first connects to Alpaca. `valbot run` asks before the scheduler starts.

If any one is missing, the bot refuses live trading or stays on the paper account. A
mismatch (for example `ALPACA_PAPER=false` with mode `paper`) fails closed to paper.
An unreadable `ALPACA_PAPER` value is an error. Without a terminal to type into (for
example a service with no stdin), live mode is refused.

On top of that, live buys still need a passing backtest gate (sells that close risk
never do). `--force` is always
refused in live mode. The gate is there because a strategy that does not beat the bar
on out-of-sample data should not trade real money. The bar is at least 30 trades,
average return per trade above 0, and max drawdown under 35%.

Every intent and position records the trading mode it was made in. Any command that
connects to Alpaca (`scan`, `trade`, `run`, `kill`) refuses to run (exit code 2) when
the database holds open positions or pending intents of the other mode. Close them in
their own mode first, or point `paths.db` at a separate database per mode. Orders are
sent as buy-to-open and sell-to-close, so a sell can never open a short.

## Kill switch

- `valbot kill` creates `data/KILL`. While it exists, **all new orders are
  blocked**: entries, rolls and the exits from the daily scan. Scans still run and
  record what they would do. The command also cancels the bot's open orders.
- `valbot kill --flatten` also closes every position. After cancelling, it waits up
  to `trading.cancel_wait_seconds` (default 10 s) for the cancels to settle, and
  records any fills that arrive meanwhile. It supersedes all other pending intents,
  then submits one sell limit order per open position at the live quote. It only
  sells. A position whose old order is still working after the wait is skipped and
  reported; run the command again shortly. Positions without a quote are left open.
  Running it again the same day re-submits sells that failed. Run it during market
  hours, then check `valbot status`.
- The kill switch never checks the backtest gate: closing risk is always possible. It
  goes through the same Alpaca connection as every other order, so live mode still
  asks for the confirmation phrase. The `KILL` file is created before Alpaca is
  contacted, so new orders are blocked even if that connection fails.
- `valbot unkill` removes the file.

## Known limitations

- **Synthetic options before 2024:** backtest option prices are Black-Scholes on
  30-day realized volatility times an IV multiplier (default 1.1), with a modeled
  spread. They are not real quotes. From 2024 on, the report compares them with
  Alpaca's real option bars, when keys are set.
- **Earnings dates from filings:** in the backtest, earnings dates are approximated
  by 10-Q/10-K filing dates.
- **No forward EPS in the backtest:** forward EPS and analyst targets do not exist
  historically. Those inputs are N/A in the backtest but used live.
- **DTE multiplier chosen on the test window:** the expiry multiplier (1.5/1.75/2.0)
  is picked by out-of-sample average return. That makes the out-of-sample numbers
  mildly optimistic; the report says so.
- **Survivorship bias:** see the note above.
- Alpaca's free option data is indicative and delayed, and once-a-day decisions
  ignore intraday moves.
