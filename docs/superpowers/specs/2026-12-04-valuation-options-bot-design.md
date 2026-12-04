# Valuation-Driven Call Options Bot — Design

Date: 2026-12-04
Status: ready for user approval

## 1. Intent

A Python bot that values S&P 500 stocks with every mainstream valuation model,
blends them into one **consensus fair price**, buys **call options** on stocks
trading well below that price, and sells when the stock reaches it. It picks
each option's expiration and strike itself and writes down why. It trades on
an Alpaca **paper** account; live trading is possible only behind an explicit
flag plus a typed confirmation.

Before any paper trading, a backtester replays history through the *same code*
the live bot runs, reports how the strategy and each model performed, and
writes a calibration file (model weights, gap-closing speed) the live bot reads.

Every decision the bot makes — skip, buy, roll, sell — is logged with a
human-readable reason.

## 2. Goals, non-goals, anti-goals

**Goals**
- One module per valuation model; each returns a fair value or `N/A` + reason.
- Consensus price, model spread, confidence score per stock.
- Automatic expiry and strike selection by expected value, with written reasons.
- Hard risk limits, kill switch, paper by default.
- Point-in-time fundamentals backtest (2010–present) with per-model attribution.
- Daily summary of new trades, open positions and reasoning.
- Unit tests for every valuation model against hand-worked examples.

**Non-goals**
- Intraday trading, puts, spreads, short selling, non-US markets.
- A web UI or dashboard (Markdown reports + SQLite are enough).
- ML price prediction.
- Paid data feeds.

**Anti-goals (failure even if it "works")**
- A backtest that sees data before it was public (look-ahead) and therefore
  flatters results. (Survivorship bias is knowingly accepted, see §3; it must
  be stated in every backtest report, never hidden.)
- Any trade, roll or exit without a stored reason.
- Any path to live orders without the config flag *and* the typed confirmation.
- API keys in code or in git.
- Backtest logic that differs from live logic.

## 3. Decisions made with the user

| Topic | Decision |
|---|---|
| Universe | Today's S&P 500 members, live **and** in backtest (no historical membership). The user accepted that this survivorship bias makes backtest results optimistic. |
| Backtest gate | A minimum out-of-sample backtest result is required before the bot will paper trade (§12.2) |
| Account | $100,000 Alpaca paper account |
| Live data | yfinance (prices, fundamentals, earnings dates, analyst targets) + Alpaca (option chains, orders) — $0/month |
| Backtest fundamentals | SEC EDGAR XBRL (free, filing-dated, ~2009+) |
| Risk per trade | max 2% of account in premium ($2,000 at start) |
| Max open positions | 8 |
| N-days-to-expiry exit | **Roll once at most** if the thesis still holds, else close |
| Architecture | **Approach A**: one shared engine for backtest and live |

## 4. Approaches considered

- **A. Shared engine (chosen).** Valuation, consensus, option selection, risk
  and exit logic are written once. Backtest and live differ only in the data
  provider and broker plugged underneath (`HistoricalProvider` + `SimBroker`
  vs. `LiveProvider` + `AlpacaBroker`). Event-driven, one step per trading day.
  More code up front; the backtest tests the real bot.
- **B. Existing framework (backtrader / vectorbt / LEAN).** Rejected: none
  models point-in-time fundamentals plus synthetic option chains well, and the
  live bot would become a second copy of the logic.
- **C. Vectorized pandas backtest.** Rejected as the main engine (path-dependent
  stops, rolls and changing consensus are awkward). Used *inside* A only for the
  fast "each model alone" attribution study.

## 5. Architecture

```
valbot/
  config.py            # YAML config + .env (pydantic); paper/live gate
  data/
    base.py            # DataProvider protocol (prices, fundamentals, chains, calendar, rates)
    yfinance_live.py   # LiveProvider
    edgar.py           # EDGAR companyfacts download, XBRL tag mapping, filing dates
    historical.py      # HistoricalProvider: point-in-time view "as of date D"
    universe.py        # current S&P 500 members (Wikipedia list), REITs removed
    rates.py           # 10y Treasury (^TNX), AAA corporate yield (FRED CSV, no key)
    cache.py           # on-disk cache (parquet) for downloads
  valuation/
    base.py            # ModelResult(value | None, reason, inputs, model_name)
    inputs.py          # CompanySnapshot: normalized fundamentals as of a date
    wacc.py            # CAPM cost of equity, cost of debt, WACC
    dcf.py             # FCFF 2-stage DCF
    reverse_dcf.py     # implied growth (sanity check, no vote)
    ddm.py
    residual_income.py
    comparables.py     # P/E, Fwd P/E, EV/EBITDA, P/S, P/B, PEG vs peers
    graham.py          # Graham Number, Graham growth formula
    epv.py
    analyst.py         # analyst target (check only, no vote)
  consensus.py         # classification, fit weights, MAD filter, consensus, confidence
  options/
    pricing.py         # Black-Scholes price/greeks, implied vol solver
    timing.py          # gap-close time estimate -> target expiry
    strike.py          # Monte Carlo EV of candidate strikes
    filters.py         # IV rank, liquidity, spread filters
    chain.py           # OptionChain model; synthetic chain builder for backtest
  strategy.py          # daily step: scan -> candidates -> decisions (pure, no I/O)
  exits.py             # exit + roll rules
  risk.py              # sizing, position/sector caps, daily loss limit, kill switch
  broker/
    base.py            # Broker protocol
    alpaca_broker.py
    sim_broker.py      # fills with modeled spread/slippage
  store.py             # SQLite: snapshots, valuations, decisions, orders, positions, IV history
  backtest/
    engine.py          # day loop over HistoricalProvider + SimBroker
    attribution.py     # per-model alone vs. consensus (vectorized)
    calibrate.py       # writes calibration.json
    report.py          # Markdown + PNG charts
  reporting/daily.py   # daily summary Markdown
  scheduler.py         # APScheduler daily jobs
  cli.py               # valbot scan | trade | backtest | report | kill | status
tests/
config/default.yaml
calibration.json       # produced by backtest; read by live
.env.example
README.md
```

`strategy.py`, `consensus.py`, `valuation/*`, `options/*`, `exits.py` and
`risk.py` contain no network or clock calls; they take a provider/snapshot and
a date. That is what makes backtest == live.

## 6. Data

**One fundamentals pipeline (builder-check call).** Live and backtest both
build `CompanySnapshot` from EDGAR, so the same stock gets the same inputs,
profile and peers in both. yfinance only has ~4 years of statements, which is
too short for the 5-year inputs, and a second pipeline would break
"backtest == live". yfinance stays the source for prices and for what EDGAR
doesn't have.

### Live (daily)
- **Prices / history:** yfinance daily OHLCV (adjusted).
- **Fundamentals:** EDGAR companyfacts (refreshed daily for tickers with new
  filings), the same code path as the backtest, evaluated "as of today".
- **From yfinance `info`:** forward EPS, `targetMeanPrice`, current shares
  outstanding (cross-checked against EDGAR).
- **Earnings dates:** yfinance calendar.
- **Option chains / quotes:** Alpaca options data (free plan = indicative,
  delayed; acceptable for a once-a-day scan). Daily ATM IV per ticker is stored
  in SQLite to build true IV rank over time.
- **Rates:** ^TNX via yfinance; Moody's AAA yield from FRED CSV download.

### Backtest
- **Fundamentals:** EDGAR `companyfacts` JSON per CIK. Each fact is usable
  only from its `filed` date + 1 trading day. A tag-mapping layer normalizes
  XBRL concepts (e.g. `Revenues` / `RevenueFromContractWithCustomer...`) into
  the same `CompanySnapshot` fields the live path produces. TTM values built
  from 10-Q/10-K. Requests carry `User-Agent: <app> <SEC_CONTACT_EMAIL>` and
  stay under 10 req/s.
- **Universe:** today's S&P 500 members for every backtest date (user
  decision). A stock is included from the first date it has both price
  history and enough EDGAR data. Every report carries a fixed note: "Universe =
  today's index members; companies that failed or left the index are absent,
  so results are optimistic."
- **Sectors and industries (builder-check call):** derived from each company's
  EDGAR SIC code through one SIC → sector/industry mapping table in the repo,
  used live and in the backtest alike. This drives the `financial` profile,
  the REIT exclusion, peer groups, sector caps, volatility medians and κ
  buckets. yfinance's sector is shown in reports only.
- **Prices:** yfinance history for current members.
- **Options:** synthetic chains (see §8.6). From 2024 onward, synthetic prices
  are compared against Alpaca historical option bars and the error is reported.
- **Earnings dates:** derived from EDGAR 10-Q/10-K filing dates (filing date ≈
  earnings announcement window; good enough for "a catalyst falls before expiry").
- **Analyst targets / forward EPS:** not available historically → those
  models are `N/A` in backtest (stated in report).

## 7. Valuation engine

All models consume a `CompanySnapshot` (as of a date) and return
`ModelResult(value_per_share | None, reason, inputs)`. Defaults live in config.

### 7.1 Shared inputs
- **Cost of equity (CAPM):** `ke = rf + β × ERP`. `rf` = 10y Treasury;
  `ERP` = 5.5%; `β` = 5-year monthly regression vs. SPY, computed by us (same
  live and backtest), clamped to [0.5, 2.5].
- **Cost of debt:** interest expense / average total debt, clamped to
  [rf, rf + 6%]; tax rate = effective rate clamped to [0%, 30%], default 21%
  if unavailable.
- **WACC:** market-value weights (market cap, book debt).
- **Growth input:** 5-year revenue CAGR (or as many years as available, min 3),
  clamped to [−5%, 20%].

### 7.2 DCF (FCFF, 2-stage)
- FCFF = CFO + interest × (1 − t) − capex; base = 3-year average FCFF.
- Stage 1: 5 years, growth starts at the growth input and fades linearly to
  terminal growth `g = 2.5%` by year 5.
- Terminal value: Gordon growth on year-6 FCFF. Requires `WACC − g ≥ 2%`.
- Equity = EV − total debt + cash; ÷ diluted shares.
- `N/A` if base FCFF ≤ 0, or if financial sector (FCFF not meaningful for banks/insurers).

### 7.3 Reverse DCF (sanity check, no vote)
- Solve for the stage-1 starting growth that makes DCF value = market price
  (bisection on [−20%, 60%]).
- Output: implied growth vs. growth input. Feeds the confidence score
  (§8.3): if the market already implies *less* growth than history, a
  "cheap" verdict is plausible; if it implies far more, confidence drops.

### 7.4 Dividend Discount Model
- Eligible only if dividends paid in each of the last 5 years and payout ratio
  ≤ 100%.
- Two-stage: 5 years at dividend growth = 5-year DPS CAGR clamped to [0%, 10%],
  then terminal `g = 2.5%`; discount at `ke`; requires `ke − g ≥ 2%`.

### 7.5 Residual Income
- `V = BV₀ + Σ (ROEₜ − ke) × BVₜ₋₁ / (1+ke)ᵗ` over 10 years, ROE fading
  linearly from current (3-yr avg) ROE to `ke` by year 10; BV grows by
  retained earnings (ROE × (1 − payout)). No terminal value after fade.
- `N/A` if book value ≤ 0.

### 7.6 Comparables
- Peer group: universe members in the same industry (yfinance `industry` live;
  SIC code mapping in backtest), min 5 peers, else fall back to sector.
- For each multiple: fair price = peer median multiple × company metric.
  Peer multiples outside [1st, 99th] pct or negative are excluded.
  - P/E (TTM EPS > 0), Forward P/E (live only), EV/EBITDA (EBITDA > 0;
    convert EV to equity), P/S, P/B, PEG (peer median PEG × company EPS growth × EPS;
    growth = 3-yr EPS CAGR, must be > 0).
- Each multiple is reported separately and weighted separately (§8.1), but for
  the "≥ 4 valid models" rule all comparables together count as **one** model
  family (otherwise six multiples alone could satisfy the rule).

### 7.7 Graham
- **Graham Number:** `√(22.5 × EPS × BVPS)`; `N/A` if either ≤ 0.
- **Graham growth formula:** `V = EPS × (8.5 + 2g) × 4.4 / Y`, `g` = 3-yr EPS
  CAGR in percent clamped to [0, 15], `Y` = current AAA corporate yield.
- Two separate model families.

### 7.8 EPV (Earnings Power Value)
- Normalized EBIT = 5-yr average operating margin × current revenue.
- Adjust: maintenance capex = D&A (so add back nothing further); EPV =
  EBIT × (1 − t) / WACC; equity = EPV + cash − debt; ÷ shares.
- `N/A` if normalized EBIT ≤ 0 or financial sector.

### 7.9 Analyst consensus target (check only)
- yfinance `targetMeanPrice` (live only). Shown next to the consensus; flagged
  if it differs from consensus by > 30%. Never votes, never counts.

### Model families that vote
DCF, DDM, Residual Income, Comparables, Graham Number, Graham growth, EPV
→ max 7 families.

## 8. Consensus

### 8.1 Company classification and fit weights
Each stock gets one profile: `financial` (Financials sector, banks/insurers),
`unprofitable_growth` (TTM EPS < 0 and revenue growth > 15%), `dividend`
(DDM-eligible), `standard`. REITs are **excluded** from the universe (none of
these models fit FFO-based businesses).

Base fit weights (0 = not used), config-editable:

| Model | standard | dividend | financial | unprofitable_growth |
|---|---|---|---|---|
| DCF | 1.0 | 1.0 | 0 | 0.5 |
| DDM | 0 | 1.0 | 1.0 (if eligible) | 0 |
| Residual Income | 0.8 | 0.8 | 1.5 | 0.3 |
| Comps: P/E | 0.6 | 0.6 | 0.6 | 0 |
| Comps: Fwd P/E | 0.6 | 0.6 | 0.6 | 0.3 |
| Comps: EV/EBITDA | 0.8 | 0.8 | 0 | 0.5 |
| Comps: P/S | 0.3 | 0.3 | 0 | 1.5 |
| Comps: P/B | 0.2 | 0.2 | 1.5 | 0 |
| Comps: PEG | 0.4 | 0.4 | 0.3 | 0 |
| Graham Number | 0.5 | 0.5 | 0.7 | 0 |
| Graham growth | 0.4 | 0.4 | 0.3 | 0 |
| EPV | 0.8 | 0.8 | 0 | 0 |

Final weight = base fit weight × calibration multiplier (from `calibration.json`,
default 1.0, derived from each model's standalone backtest accuracy).

### 8.2 Outlier removal
Modified z-score over valid values: `z = 0.6745 × |x − median| / MAD`; drop
results with `z > 3.5`. If MAD = 0, drop nothing. Dropped models are logged
with their z-score.

### 8.3 Consensus, spread, confidence
- **Consensus** = weighted mean of surviving values.
- **Spread** = weighted coefficient of variation (weighted std / consensus);
  also report min/max.
- **Confidence (0–1)** =
  `0.4 × min(n_families / 6, 1)` +
  `0.4 × (1 − min(CV / 0.5, 1))` +
  `0.2 × reverse_dcf_score`,
  where `reverse_dcf_score` = 1 if implied growth ≤ growth input, falling
  linearly to 0 when implied growth exceeds it by 10 points (0.5 if reverse DCF
  is `N/A`). Weights in config.

### 8.4 Trade gate
Candidate only if: `n_families ≥ 4`, `confidence ≥ 0.70`,
`margin_of_safety = (consensus − price) / consensus ≥ 25%` (configurable `X`).

Consequence (worth knowing): unprofitable growth stocks will rarely reach 4
valid families (Graham, EPV, P/E, DDM are all `N/A`), so they will rarely trade.

## 9. Options logic

### 9.1 Gap-close time estimate
- Model the log gap `ln(price / consensus)` as mean-reverting with speed `κ`.
  Time for the gap to close to within 5%: `T = ln(gap₀ / 0.05) / κ`
  (with gap₀ as fraction). `κ` comes from `calibration.json`, bucketed by
  sector × gap size (25–40%, 40–60%, >60%); before calibration exists,
  default half-life = 9 months.
- Adjustments (multiplicative on T, each logged): 12-1 month momentum
  positive ×0.85 / negative ×1.2; 60-day realized vol above sector median
  ×0.9 / below ×1.1.
- Catalyst: the chosen expiry must include at least one earnings date; if
  the next earnings is beyond the T-based expiry, extend to cover it.

### 9.2 Expiration choice
- Target DTE = `1.75 × T` (configurable range 1.5–2.0), minimum 60 days.
- Use **LEAPS** (≥ 365 DTE, January expirations) when gap ≥ 40% or T ≥ 200 days.
- Pick the listed expiry closest to and not before the target; prefer monthly
  expirations. Reason string records T, adjustments, catalyst and rule fired.

### 9.3 Strike choice (expected value)
- Candidates: ATM (nearest strike to spot), slightly ITM (nearest strike
  with delta ≈ 0.65–0.70), and the listed strike nearest the consensus price.
- For each, Monte Carlo (5,000 daily paths to expiry):
  - With probability `confidence`, log price reverts toward consensus at
    speed `κ`; otherwise it follows a driftless walk. Volatility = option IV.
  - Apply the real exit rules on each path (target hit, premium stop,
    roll/close at N DTE, expiry), revaluing the option with Black-Scholes at
    the then-current IV.
  - Entry cost = ask (or mid + modeled half-spread); exit = bid.
  - EV = mean P&L / premium paid. Theta decay is captured by the revaluation.
- Pick the highest EV; require EV ≥ +20% (configurable) or skip. Reason string
  lists all three candidates' EV, probability of hitting consensus, cost, and spread.

### 9.4 Skip filters
- IV rank > 50 (configurable). IV rank needs 252 days of stored IV; until
  then, proxy = where current ATM IV sits within the last 252 days' range of
  30-day realized vol.
- Open interest < 100 or today's volume < 10 on the chosen contract.
- Bid/ask spread > 10% of mid.

## 10. Exits and the single roll

Checked daily on each open position, in this order:
1. **Kill switch** / manual close.
2. **Target:** stock ≥ current consensus price → sell.
3. **Thesis broken:** recomputed consensus < stock price at entry → sell.
4. **Premium stop:** option mid ≤ 50% of entry premium → sell.
5. **Time:** DTE ≤ 21 (N, configurable):
   - If not yet rolled **and** the trade still passes the trade gate (§8.4,
     using the current consensus) **and** the roll fits risk limits → roll:
     sell this contract, buy a new one chosen by §9.2–9.3 (expiry capped so
     total holding ≤ 18 months). Logged with reason.
   - Otherwise → sell.

Orders: limit at mid + 25% of spread toward the unfavorable side; unfilled
orders cancel at day end and are re-evaluated next day.

## 11. Risk management

- **Per trade:** premium ≤ 2% of account equity; contracts = floor(budget / (ask × 100)); skip if 0.
  A roll's new premium is limited to the same budget.
- **Max open positions:** 8.
- **Max sector exposure:** total premium at cost in one GICS sector ≤ 6% of
  equity (≈ 3 positions).
- **Daily loss limit:** if equity drops ≥ 3% from the day's open, no new
  entries or rolls for the rest of the day; exits still run.
- **Kill switch:** `valbot kill` (or a `KILL` file in the data dir) cancels
  open orders and blocks all new orders until `valbot unkill`;
  `valbot kill --flatten` also closes every position.
- **Paper/live gate:** paper unless `trading.mode: live` in config **and**
  `ALPACA_PAPER=false` **and** the user types `I UNDERSTAND THIS USES REAL MONEY`
  at process start. The scheduler refuses to start in live mode without that
  interactive confirmation. Every order record stores the mode.

## 12. Backtester

- Period: 2010-01-01 to latest available; daily steps; scans on each trading
  day after close, fills at next day's open-derived option price.
- Point-in-time: fundamentals only after filing; rates as of date. The
  universe is fixed to today's members (§6).
- **Synthetic options:** strikes on standard grids ($1/$2.5/$5 by price),
  monthly third-Friday expirations + January LEAPS up to ~2.5 years out;
  IV = 30-day realized vol × IV multiplier (default 1.1); spread = max($0.05,
  5% of mid); OI/volume filters assumed passed; IV rank proxy as in §9.4.
  Sensitivity runs at multipliers 0.9 / 1.1 / 1.3.
- **Validation (2024+):** compare synthetic vs. Alpaca historical option bars
  for traded contracts; report median absolute % error.
- **Walk-forward calibration:** fit on 2010–2018, evaluate on 2019–present;
  calibration fitted on the full period is written for live use, the report
  shows the out-of-sample numbers.
- **Report (Markdown + PNG):** win rate, average and median return per trade,
  total return, CAGR, max drawdown, equity curve; distribution of gap-close
  times (actual vs. estimated); per-exit-reason breakdown; rolls and their
  outcomes; per-model standalone accuracy (how often a model's "≥ 25% cheap"
  signal saw price reach that model's value within 18 months, and median
  time) vs. consensus; the survivorship note; IV-multiplier sensitivity;
  pass/fail against the trading gate (§12.2).
- **calibration.json:** model weight multipliers, κ per bucket, recommended
  DTE multiplier; versioned with backtest date range and git commit.

### 12.1 Calibration method (builder-check call)
- **Signal events:** every (stock, date) where the *gate* passes (§8.4), at
  most one event per stock per 30 days.
- **κ:** for each event, track the days until price ≥ consensus at event time,
  censored at 18 months. A Kaplan–Meier median time `T½` per bucket gives
  `κ = ln(gap₀/0.05) / T½`, using the bucket's median gap₀. Buckets with
  fewer than 30 events fall back to the gap-size bucket across all sectors,
  then to the global value.
- **Model multipliers:** a model's standalone hit rate is the share of that
  model's own "≥ 25% cheap" signals where price reached that model's value
  within 18 months. Multiplier = hit rate ÷ median hit rate across models,
  clamped to [0.5, 2.0]. Models with fewer than 50 signals get 1.0.
- **Breaking the circularity:** pass 1 runs on 2010–2018 with every
  multiplier at 1.0 and fits the calibration; pass 2 runs on 2019–present
  using that calibration, which gives the out-of-sample report. A final fit
  over the full period is written for live use.
- **DTE multiplier:** chosen from {1.5, 1.75, 2.0} by out-of-sample average
  return.

### 12.2 Backtest gate before paper trading (user decision; bar values are builder-check calls)
- `calibration.json` records the out-of-sample (2019–present) results and a
  `gate_passed` flag. The bar (configurable) is:
  - at least 30 trades
  - average return per trade > 0
  - max drawdown < 35%
- `valbot trade` / `valbot run` refuse to place orders if
  `calibration.json` is missing, malformed, or has `gate_passed: false`.
  They print the reason.
- `--force` overrides the gate **in paper mode only**. The override is
  stored in `runs` and shown in every daily summary. Live mode can never be
  forced past the gate.
- Scanning and the daily summary still work without a passing gate, so the
  user can watch what the bot *would* do.

## 13. Storage and reporting

SQLite tables: `snapshots`, `valuations` (one row per model per stock per day),
`consensus`, `decisions` (scan outcomes incl. skip reasons), `orders`,
`positions`, `fills`, `iv_history`, `daily_equity`, `runs`.

**Daily summary** (`reports/daily/YYYY-MM-DD.md`, also printed): account and
risk usage; new trades with full reasoning (consensus table per model,
confidence, why this expiry, why this strike vs. alternatives); exits and
rolls with reasons; open positions (entry, current, consensus, P&L, DTE,
progress to target); top skipped candidates and why.

## 14. Scheduler and CLI

APScheduler, US/Eastern, trading days only (Alpaca calendar):
- 07:00 refresh data; 09:45 place entries/exits from prior evening's
  decisions using live quotes; 16:30 scan + decide + daily summary.
CLI: `valbot scan`, `valbot trade`, `valbot run` (scheduler), `valbot backtest`,
`valbot report`, `valbot status`, `valbot kill [--flatten]`, `valbot unkill`.

## 15. Tech stack and config

Python 3.11+, `pyproject.toml` (pip installable), yfinance, alpaca-py,
pandas, numpy, scipy, requests, pydantic, PyYAML, python-dotenv, APScheduler,
matplotlib, pytest. `.env.example`: `ALPACA_API_KEY`, `ALPACA_SECRET_KEY`,
`ALPACA_PAPER=true`, `SEC_CONTACT_EMAIL`. All thresholds in `config/default.yaml`.

## 16. Testing

- Every valuation model: unit tests with hand-worked examples (numbers worked
  out in the test docstring) plus `N/A` cases.
- Consensus: MAD filter, weights, confidence formula, trade gate.
- Options: Black-Scholes against known values, IV solver round-trip, timing
  rules, strike EV with a fixed RNG seed, filters.
- Exits/roll and risk: table-driven tests.
- EDGAR mapping and point-in-time: fixtures of saved JSON; test that a fact is
  invisible before its filing date.
- Broker: `SimBroker` tests; `AlpacaBroker` tested with mocks; live gate tests.
- No network in unit tests.

## 17. Left to the builder
- Exact XBRL tag fallback lists and TTM assembly details.
- SIC → industry mapping for backtest peers.
- Internal module boundaries below the level in §5, file formats for caches.
- Chart styling, report formatting.
- Monte Carlo performance tuning (vectorization), as long as results are seed-reproducible.
