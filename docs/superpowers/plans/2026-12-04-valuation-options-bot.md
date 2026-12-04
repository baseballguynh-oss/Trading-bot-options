# Valuation-Driven Call Options Bot Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A Python bot that values S&P 500 stocks with seven model families, forms a weighted consensus price, buys call options on stocks well below it (choosing expiry and strike by expected value, with written reasons), exits at consensus, and is backtested and gated before it may paper trade on Alpaca.

**Architecture:** One shared engine (valuation → consensus → options → risk → exits → strategy) with no network or clock calls. It runs over either `HistoricalProvider` + `SimBroker` (backtest) or `LiveProvider` + `AlpacaBroker` (live). Fundamentals come from SEC EDGAR in both modes; prices, forward EPS, analyst targets and earnings dates from yfinance; option chains and orders from Alpaca. SQLite stores everything; Markdown reports.

**Tech Stack:** Python 3.11+, numpy, pandas, scipy, requests, pydantic v2, PyYAML, python-dotenv, yfinance, alpaca-py, APScheduler 3.x, matplotlib, lxml, pytest.

**Spec:** `docs/superpowers/specs/2026-12-04-valuation-options-bot-design.md` — executors read both. Section numbers below (§n) refer to the spec.

## Global Constraints

- Python `>=3.11`; package name `valbot`; installed with `pip install -e ".[dev]"`; CLI entry point `valbot`.
- No API key, email or secret in code or git. Keys only via `.env`: `ALPACA_API_KEY`, `ALPACA_SECRET_KEY`, `ALPACA_PAPER=true`, `SEC_CONTACT_EMAIL`.
- Paper by default. Live requires `trading.mode: live` **and** `ALPACA_PAPER=false` **and** typed phrase `I UNDERSTAND THIS USES REAL MONEY`.
- Orders are blocked unless `calibration.json` has `gate_passed: true`. `--force` overrides in paper only, is logged in `runs`, and is shown in every daily summary.
- Modules under `valbot/valuation`, `valbot/consensus.py`, `valbot/options`, `valbot/exits.py`, `valbot/risk.py`, `valbot/strategy.py` make no network calls and never read the clock (dates are passed in).
- Every decision (skip, buy, roll, sell, N/A model) carries a human-readable `reason` string that is stored.
- Unit tests make no network calls. Live-network tests are marked `@pytest.mark.network` and skipped by default (`addopts = "-m 'not network'"`).
- EDGAR requests send `User-Agent: valbot <SEC_CONTACT_EMAIL>` and stay ≤ 10 requests/second.
- Universe = today's S&P 500 members minus REITs, live and in backtest. Every backtest report includes verbatim: `Universe = today's index members; companies that failed or left the index are absent, so results are optimistic.`
- All thresholds come from `config/default.yaml` (values listed in Task 1); no magic numbers in logic.
- Days are **calendar days** everywhere in options/timing math (σ_daily = IV·√(1/365)).
- Commit after each task with a conventional message. End each commit message with the session's attribution lines.

## Review Focus

1. **Missing or partial data for one ticker** (EDGAR lacks a tag, yfinance returns NaN): every model returns `N/A` with a reason and the scan continues for other tickers. It never crashes. Test: Task 2 `test_all_models_na_on_empty_snapshot` and Task 19 `test_scan_survives_provider_exception`.
2. **Stock splits** (EDGAR per-share facts are pre-split, while yfinance prices are split-adjusted): per-share history is adjusted by the split ratio, so multiples don't jump 4× at a split. Test: Task 20 `test_per_share_facts_split_adjusted`.
3. **No quote or price for a held contract on a day** (holiday, halt, synthetic chain gap): the position is carried unchanged and no exit fires on a missing price. Test: Task 16 `test_missing_quote_holds_position`.
4. **Partial or rejected fills**: positions reflect the filled quantity only; unfilled remainder is cancelled at day end and re-evaluated next day. Test: Task 18 `test_partial_fill_records_filled_qty_only`.
5. **Running the same day twice** (scheduler restart, manual rerun): no duplicate orders for the same ticker and day. Test: Task 19 `test_execute_is_idempotent_per_day`.

---

## File map

```
pyproject.toml, .env.example, README.md, config/default.yaml, calibration.json (generated, gitignored)
valbot/__init__.py
valbot/config.py                  Task 1
valbot/valuation/{inputs,base,wacc,growth}.py   Task 2
valbot/valuation/{dcf,reverse_dcf}.py           Task 3
valbot/valuation/ddm.py                         Task 4
valbot/valuation/residual_income.py             Task 5
valbot/valuation/comparables.py                 Task 6
valbot/valuation/graham.py                      Task 7
valbot/valuation/{epv,analyst,registry}.py      Task 8
valbot/consensus.py                             Task 9
valbot/options/pricing.py                       Task 10
valbot/options/chain.py                         Task 11
valbot/options/timing.py                        Task 12
valbot/options/strike.py                        Task 13
valbot/options/filters.py                       Task 14
valbot/risk.py                                  Task 15
valbot/exits.py                                 Task 16
valbot/orders.py, store.py, schema.sql              Task 17
valbot/broker/{base,sim_broker}.py              Task 18
valbot/data/base.py, valbot/strategy.py         Task 19
valbot/data/{edgar,sic_map,snapshot_builder}.py Task 20
valbot/data/{cache,universe,rates,prices,historical}.py  Task 21
valbot/backtest/engine.py                       Task 22
valbot/backtest/{attribution,calibrate}.py      Task 23
valbot/backtest/{report,validate}.py            Task 24
valbot/data/yfinance_live.py, valbot/broker/alpaca_broker.py  Task 25
valbot/reporting/daily.py                       Task 26
valbot/{cli,scheduler,gate}.py, README.md       Task 27
tests/ mirrors the package; tests/conftest.py holds the ACME fixture.
```

---

### Task 1: Project scaffold and configuration

**Files:**
- Create: `pyproject.toml`, `.gitignore`, `.env.example`, `config/default.yaml`, `valbot/__init__.py`, `valbot/config.py`
- Test: `tests/test_config.py`

**Interfaces:**
- Produces: `Settings` (pydantic model) with sections `valuation, consensus, options, exits, risk, backtest, gate, trading, paths`; `load_settings(path: Path | None = None, env: Mapping[str,str] | None = None) -> Settings` (defaults to `config/default.yaml`, env defaults to `os.environ` after `load_dotenv()`); `Secrets(alpaca_key: str|None, alpaca_secret: str|None, alpaca_paper: bool, sec_email: str|None)` at `Settings.secrets`.

`config/default.yaml` must contain exactly these defaults:

```yaml
valuation: {erp: 0.055, beta_min: 0.5, beta_max: 2.5, kd_spread_max: 0.06, tax_default: 0.21, tax_max: 0.30,
            growth_min: -0.05, growth_max: 0.20, terminal_growth: 0.025, min_spread_over_g: 0.02,
            dcf_years: 5, ri_years: 10, ddm_growth_max: 0.10, graham_g_max: 15, aaa_fallback: 0.05,
            comps_min_peers: 5, reverse_dcf_bounds: [-0.20, 0.60]}
consensus: {mad_z_max: 3.5, w_count: 0.4, w_dispersion: 0.4, w_reverse_dcf: 0.2, cv_cap: 0.5,
            full_count_families: 6, reverse_dcf_fade_pts: 0.10, min_families: 4, min_confidence: 0.70,
            min_margin_of_safety: 0.25, analyst_flag_diff: 0.30}
options:   {dte_multiplier: 1.75, min_dte: 60, leaps_gap: 0.40, leaps_t_days: 200, leaps_min_dte: 365,
            default_close_days: 273, default_close_gap_mos: 0.30, close_band: 0.05,
            mom_pos_mult: 0.85, mom_neg_mult: 1.20, vol_high_mult: 0.90, vol_low_mult: 1.10,
            itm_delta_lo: 0.65, itm_delta_hi: 0.70, mc_paths: 5000, min_ev: 0.20,
            max_iv_rank: 50, min_open_interest: 100, min_volume: 10, max_spread_pct: 0.10,
            limit_spread_frac: 0.25}
exits:     {premium_stop: 0.50, roll_dte: 21, max_rolls: 1, max_hold_days: 548}
risk:      {max_trade_pct: 0.02, max_positions: 8, max_sector_pct: 0.06, daily_loss_pct: 0.03}
backtest:  {start: "2010-01-01", train_end: "2018-12-31", iv_multiplier: 1.1, sensitivity: [0.9, 1.3],
            spread_pct: 0.05, spread_min: 0.05, fee_per_contract: 0.65, scan_every_n_days: 1,
            horizon_days: 548, min_bucket_events: 30, min_model_signals: 50, mult_clamp: [0.5, 2.0],
            dte_multiplier_choices: [1.5, 1.75, 2.0], event_cooldown_days: 30, initial_equity: 100000}
gate:      {min_trades: 30, min_avg_return: 0.0, max_drawdown: 0.35}
trading:   {mode: paper, timezone: America/New_York, refresh_time: "07:00", execute_time: "09:45", scan_time: "16:30"}
paths:     {data_dir: data, db: data/valbot.sqlite, reports_dir: reports, calibration: calibration.json}
```

- [ ] **Step 1: Write failing tests** in `tests/test_config.py`:
  - `test_defaults_load`: `s = load_settings(env={})` → `s.risk.max_trade_pct == 0.02`, `s.risk.max_positions == 8`, `s.consensus.min_margin_of_safety == 0.25`, `s.exits.roll_dte == 21`, `s.trading.mode == "paper"`.
  - `test_secrets_from_env`: `env={"ALPACA_API_KEY":"k","ALPACA_SECRET_KEY":"s","ALPACA_PAPER":"false","SEC_CONTACT_EMAIL":"a@b.c"}` → `s.secrets.alpaca_paper is False`, `s.secrets.sec_email == "a@b.c"`.
  - `test_paper_defaults_true_when_unset`: `load_settings(env={}).secrets.alpaca_paper is True`.
  - `test_invalid_mode_rejected`: YAML override `trading: {mode: yolo}` in a tmp file → `pydantic.ValidationError` (mode is `Literal["paper","live"]`).
- [ ] **Step 2:** Run `pytest tests/test_config.py -v` → FAIL (`ModuleNotFoundError: valbot`).
- [ ] **Step 3:** Create `pyproject.toml` (deps from Tech Stack; extras `dev = ["pytest"]`; `[project.scripts] valbot = "valbot.cli:main"`; pytest `addopts = "-m 'not network'"`, marker `network`). Create `.gitignore` (`.env`, `data/`, `reports/`, `calibration.json`, `__pycache__/`, `.venv/`). Create `.env.example` with the four keys blank except `ALPACA_PAPER=true`. Create the YAML above and `config.py`. A YAML file given to `load_settings` is deep-merged over the defaults.
- [ ] **Step 4:** `pip install -e ".[dev]" && pytest tests/test_config.py -v` → 4 passed.
- [ ] **Step 5:** Commit `chore: scaffold valbot package and configuration`.

---

### Task 2: Valuation inputs, result type, rates and growth helpers

**Files:**
- Create: `valbot/valuation/__init__.py`, `inputs.py`, `base.py`, `wacc.py`, `growth.py`
- Create: `tests/conftest.py` (fixtures), `tests/valuation/test_wacc.py`, `tests/valuation/test_growth.py`

**Interfaces:**
- Produces:
  - `@dataclass(frozen=True) CompanySnapshot`. Fields: `ticker: str, as_of: date, sector: str, industry: str, sic: int|None, price: float, shares: float, total_debt: float, cash: float, beta: float, rf: float, aaa_yield: float, tax_rate: float|None`. Annual tuples, oldest→newest: `revenue, cfo, capex, ebit, da, net_income, interest_expense, eps, book_value, dps: tuple[float, ...]`. TTM: `ttm_eps: float|None, ttm_revenue: float|None, ttm_ebitda: float|None`. Optional: `forward_eps: float|None = None, analyst_target: float|None = None, revenue_growth_yoy: float|None = None`. Properties: `market_cap`, `bvps` (latest book value / shares), `is_financial` (sector == "Financials").
  - `@dataclass(frozen=True) ModelResult(model: str, family: str, value: float|None, reason: str, inputs: dict)`. Helper constructors `ModelResult.na(model, family, reason)` and `ModelResult.ok(model, family, value, reason, **inputs)`.
  - `@dataclass(frozen=True) Rates(ke: float, kd_after_tax: float, wacc: float, tax_rate: float)`. `compute_rates(snap, cfg: ValuationConfig) -> Rates`.
  - `regress_beta(stock_monthly_returns: Sequence[float], market_monthly_returns: Sequence[float], cfg) -> float` (OLS slope, clamped to [0.5, 2.5]).
  - `growth.cagr(first: float, last: float, years: int) -> float|None` (None if either ≤ 0 or years < 1). `growth.clamp(x, lo, hi)`. `growth.revenue_growth_input(snap, cfg) -> float|None` (CAGR over up to 5 years, at least 3, clamped to [growth_min, growth_max]). `growth.eps_cagr_3y(snap) -> float|None`.

**ACME fixture** (`tests/conftest.py`, `acme()` returns a `CompanySnapshot`; all valuation tests use it). Sector "Industrials", industry "Machinery", sic 3550, price 12.0, shares 100, total_debt 300, cash 100, beta 1.1, rf 0.04, aaa_yield 0.05, tax_rate 0.21. Annual series:
- revenue (800, 860, 920, 990, 1060, 1130)
- cfo (110, 120, 130, 140, 150, 160)
- capex (40, 42, 44, 46, 48, 50)
- ebit (120, 130, 135, 145, 155, 165)
- da (30, 31, 32, 33, 34, 35)
- net_income (80, 86, 90, 97, 104, 111)
- interest_expense (15,)×6
- eps = net_income/100
- book_value (600, 640, 680, 720, 760, 800)
- dps (0.30, 0.32, 0.34, 0.36, 0.38, 0.40)

TTM: ttm_eps 1.11, ttm_revenue 1130, ttm_ebitda 200. forward_eps 1.20, analyst_target 16.0. Also `empty_snapshot()`: same identity fields, every tuple empty, every optional None.

- [ ] **Step 1: Write failing tests:**
  - `test_compute_rates_acme`: ke = 0.04 + 1.1×0.055 = **0.1005**. kd = 15/300 = 0.05, inside [0.04, 0.10], so after tax 0.05×0.79 = **0.0395**. E = 1200, D = 300, so wacc = 0.1005×0.8 + 0.0395×0.2 = **0.0883**. Assert all three with `approx(rel=1e-9)`.
  - `test_kd_clamped_to_rf_floor`: interest 3 on debt 300 → kd = rf = 0.04.
  - `test_tax_default_and_cap`: `tax_rate=None` → 0.21; `tax_rate=0.45` → 0.30.
  - `test_regress_beta_exact_and_clamped`: market returns r, stock = 1.5·r → 1.5; stock = 4·r → 2.5.
  - `test_cagr`: `cagr(800, 1130, 5) == approx(0.0715136, rel=1e-6)`; `cagr(-1, 5, 3) is None`.
  - `test_revenue_growth_input_acme == approx(0.0715136, rel=1e-6)`; a series of 2 years → None; growth 50% → clamped 0.20.
  - `test_eps_cagr_3y_acme`: (1.11/0.90)^(1/3) − 1 = **0.0724083**.
- [ ] **Step 2:** `pytest tests/valuation -v` → FAIL (import errors).
- [ ] **Step 3:** Implement the dataclasses and functions above. `ValuationConfig` is the `Settings.valuation` sub-model.
- [ ] **Step 4:** `pytest tests/valuation -v` → all pass.
- [ ] **Step 5:** Commit `feat(valuation): snapshot, rates, growth helpers`.

---

### Task 3: DCF (FCFF, 2-stage) and reverse DCF

**Files:**
- Create: `valbot/valuation/dcf.py`, `valbot/valuation/reverse_dcf.py`
- Test: `tests/valuation/test_dcf.py`

**Interfaces:**
- Consumes: `CompanySnapshot`, `Rates`, `growth.revenue_growth_input`.
- Produces: `dcf_value(snap, rates, cfg, growth_override: float|None = None) -> ModelResult` (model "dcf", family "dcf"); `reverse_dcf(snap, rates, cfg) -> ReverseDcfResult(implied_growth: float|None, growth_input: float|None, reason: str)`.

Algorithm (§7.2):
1. FCFFᵢ = cfoᵢ + interestᵢ·(1−t) − capexᵢ. Base = mean of the last 3 FCFF values.
2. Year y = 1..5 growth: gᵧ = g₀ + (g_T − g₀)·(y−1)/4. FCFFᵧ = FCFFᵧ₋₁·(1+gᵧ), discounted at (1+WACC)^y.
3. TV = FCFF₅·(1+g_T)/(WACC−g_T), discounted at year 5.
4. Per-share value = (EV − debt + cash)/shares.

`reverse_dcf` bisects g₀ on [−0.20, 0.60] (100 iterations) until `dcf_value(..., growth_override=g)` equals price. It returns None with a reason if price is outside the values at the bounds.

- [ ] **Step 1: Failing tests** (docstrings show the arithmetic):
  - `test_dcf_acme`: FCFF last three = 105.85, 113.85, 121.85, so base = 113.85. g₀ = 0.0715136, WACC = 0.0883. Value **18.48402** `approx(rel=1e-5)`. `result.inputs` holds `base_fcff, g0, wacc`.
  - `test_dcf_na_negative_fcff`: cfo all 10 → `value is None`, reason contains "FCFF".
  - `test_dcf_na_financial`: sector "Financials" → N/A, reason contains "financial".
  - `test_dcf_na_wacc_minus_g_too_small`: rates.wacc = 0.04 → N/A, reason contains "WACC".
  - `test_reverse_dcf_acme`: implied growth **−0.089785** `approx(abs=1e-5)`; growth_input 0.0715136.
  - `test_reverse_dcf_out_of_bounds`: price 10_000 → implied_growth None, with a reason.
- [ ] **Step 2:** Run `pytest tests/valuation/test_dcf.py -v` → FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run → PASS.
- [ ] **Step 5:** Commit `feat(valuation): FCFF two-stage DCF and reverse DCF`.

---

### Task 4: Dividend Discount Model

**Files:** Create `valbot/valuation/ddm.py`; Test `tests/valuation/test_ddm.py`

**Interfaces:** Produces `ddm_value(snap, rates, cfg) -> ModelResult` (model/family "ddm") and `ddm_eligible(snap) -> tuple[bool, str]`. Eligible means: at least 6 dps entries, the last 5 all > 0, and payout ratio (dps[-1]/eps[-1]) ≤ 1.0 with eps > 0.

Algorithm: g_d = clamp(CAGR(dps[-6] → dps[-1], 5 years), 0, 0.10). D₁..D₅ grow at g_d from dps[-1] and are discounted at ke. TV = D₅·(1+g_T)/(ke−g_T), discounted at year 5. Requires ke − g_T ≥ 0.02.

- [ ] **Step 1: Failing tests:**
  - `test_ddm_acme`: g_d = (0.40/0.30)^(1/5) − 1 = 0.0592238, ke = 0.1005 → **6.271552** `approx(rel=1e-5)`.
  - `test_ddm_na_non_payer`: dps all 0 → None, reason contains "dividend".
  - `test_ddm_na_payout_over_100pct`: dps[-1] = 2.0 → None, reason contains "payout".
  - `test_ddm_growth_capped`: dps doubling every year → `inputs["g_div"] == 0.10`.
- [ ] **Step 2–4:** Run (FAIL) → implement → run (PASS).
- [ ] **Step 5:** Commit `feat(valuation): dividend discount model`.

---

### Task 5: Residual Income model

**Files:** Create `valbot/valuation/residual_income.py`; Test `tests/valuation/test_residual_income.py`

**Interfaces:** Produces `residual_income_value(snap, rates, cfg) -> ModelResult` (model/family "residual_income").

Algorithm (§7.5):
1. ROEᵢ = NIᵢ / BVᵢ₋₁. ROE₀ = mean of the last 3.
2. payout = dps[-1]/eps[-1], or 0 if there are no dividends.
3. b₀ = BVPS. For y = 1..10: ROEᵧ = ROE₀ + (ke − ROE₀)·y/10. V += (ROEᵧ − ke)·bᵧ₋₁/(1+ke)^y, then bᵧ = bᵧ₋₁·(1 + ROEᵧ·(1−payout)).
4. V starts at b₀. There is no terminal value.

- [ ] **Step 1: Failing tests:**
  - `test_ri_acme`: ROE₀ = mean(97/680, 104/720, 111/760) = 0.1443814, payout = 0.360360, b₀ = 8.00 → **9.381920** `approx(rel=1e-5)`.
  - `test_ri_na_negative_book`: book_value[-1] = −50 → None, reason contains "book value".
  - `test_ri_equals_book_when_roe_equals_ke`: NI set so every ROE = ke → value == b₀ `approx(rel=1e-9)`.
- [ ] **Step 2–4:** Run (FAIL) → implement → run (PASS).
- [ ] **Step 5:** Commit `feat(valuation): residual income model`.

---

### Task 6: Comparable multiples vs. peers

**Files:** Create `valbot/valuation/comparables.py`; Test `tests/valuation/test_comparables.py`

**Interfaces:**
- Produces:
  - `MULTIPLES = ("pe", "fwd_pe", "ev_ebitda", "ps", "pb", "peg")`.
  - `company_multiples(snap) -> dict[str, float|None]`.
  - `PeerTable.from_snapshots(snaps: Iterable[CompanySnapshot], cfg) -> PeerTable`.
  - `PeerTable.medians_for(snap) -> tuple[dict[str, float|None], str]`. The `str` names the group used, e.g. "industry:Machinery (7 peers)" or "sector:Industrials (fallback)". The snap itself is excluded.
  - `comparables_values(snap, medians: dict[str, float|None], group: str) -> list[ModelResult]`: one result per multiple, model = `"comps_" + name`, family = "comps".

Rules (§7.6):
- Peer group: same `industry` with ≥ 5 other members, else same `sector`.
- Before taking the median, drop peer multiples that are ≤ 0 or outside the [1st, 99th] percentile.
- Company multiples:
  - pe = price/ttm_eps
  - fwd_pe = price/forward_eps
  - ev_ebitda = (mcap + debt − cash)/ttm_ebitda
  - ps = mcap/ttm_revenue
  - pb = price/bvps
  - peg = pe/(eps_cagr_3y·100)
  - Each is None when its denominator is ≤ 0 or missing.
- Fair values:
  - pe: med·ttm_eps
  - fwd_pe: med·forward_eps
  - ev_ebitda: (med·ttm_ebitda − debt + cash)/shares
  - ps: med·ttm_revenue/shares
  - pb: med·bvps
  - peg: med·(eps_cagr_3y·100)·ttm_eps

- [ ] **Step 1: Failing tests:**
  - `test_comps_acme`: medians {pe 14, fwd_pe 12, ev_ebitda 8, ps 1.5, pb 2.0, peg 1.5} → values pe **15.54**, fwd_pe **14.40**, ev_ebitda (8·200 − 300 + 100)/100 = **14.00**, ps 1.5·1130/100 = **16.95**, pb **16.00**, peg 1.5·7.24083·1.11 = **12.05598** (rel 1e-5). All have family "comps".
  - `test_comps_na_when_negative_eps`: ttm_eps −1 → pe and peg None, with reasons.
  - `test_peer_group_falls_back_to_sector`: 3 industry peers + 10 sector peers → group string starts with "sector:".
  - `test_peer_median_excludes_self_and_negatives`: build 6 peer snapshots with known P/E values (one negative) → median equals hand-computed value.
- [ ] **Step 2–4:** Run (FAIL) → implement → run (PASS).
- [ ] **Step 5:** Commit `feat(valuation): comparable multiples vs peers`.

---

### Task 7: Graham Number and Graham growth formula

**Files:** Create `valbot/valuation/graham.py`; Test `tests/valuation/test_graham.py`

**Interfaces:** Produces `graham_number(snap) -> ModelResult` (model/family "graham_number") and `graham_growth(snap, cfg) -> ModelResult` (model/family "graham_growth").

Formulas:
- Graham Number: √(22.5·EPS·BVPS), using ttm_eps.
- Graham growth: V = EPS·(8.5 + 2g)·4.4/Y, where g = eps_cagr_3y·100 clamped to [0, 15], and Y = aaa_yield·100. If aaa_yield is missing, use the config fallback.

- [ ] **Step 1: Failing tests:**
  - `test_graham_number_acme`: √(22.5·1.11·8.00) = √199.8 = **14.13506**.
  - `test_graham_growth_acme`: g = 7.240827, 1.11·(8.5 + 14.481655)·4.4/5.0 = **22.44848**.
  - `test_graham_na_negative_eps_or_book`: each → None, with a reason.
  - `test_graham_growth_g_capped`: eps CAGR 40% → `inputs["g"] == 15`.
- [ ] **Step 2–4:** Run (FAIL) → implement → run (PASS).
- [ ] **Step 5:** Commit `feat(valuation): Graham number and growth formula`.

---

### Task 8: EPV, analyst check, and model registry

**Files:**
- Create: `valbot/valuation/epv.py`, `valbot/valuation/analyst.py`, `valbot/valuation/registry.py`
- Test: `tests/valuation/test_epv.py`, `tests/valuation/test_registry.py`

**Interfaces:**
- Produces:
  - `epv_value(snap, rates, cfg) -> ModelResult` (model/family "epv").
  - `analyst_check(snap, consensus: float|None, cfg) -> AnalystCheck(target: float|None, diff_pct: float|None, flagged: bool, reason: str)`.
  - `run_all_models(snap, rates, peer_medians, peer_group, cfg) -> ValuationRun(results: list[ModelResult], reverse: ReverseDcfResult)`. It calls every voting model (dcf, ddm, residual_income, the six comps, graham_number, graham_growth, epv) and wraps each call in try/except. An exception becomes `ModelResult.na(..., reason=f"error: {exc}")`.

EPV (§7.8):
- margin = mean(ebit/revenue) over the last 5 years.
- EPV = margin·revenue[-1]·(1−t)/WACC.
- Value per share = (EPV + cash − debt)/shares.
- N/A if normalized EBIT ≤ 0 or the company is financial.

- [ ] **Step 1: Failing tests:**
  - `test_epv_acme`: margin = 0.1473221 → **12.89405** (rel 1e-5).
  - `test_epv_na_financial`.
  - `test_analyst_flag`: target 16, consensus 11 → diff 0.4545, flagged True; consensus 15 → not flagged.
  - `test_run_all_models_acme_has_12_results` (dcf, ddm, ri, 6 comps, graham ×2, epv).
  - `test_all_models_na_on_empty_snapshot` (Review Focus 1): `run_all_models(empty_snapshot(), ...)` → 12 results, all `value is None`, all with a non-empty reason, no exception.
- [ ] **Step 2–4:** Run (FAIL) → implement → run (PASS).
- [ ] **Step 5:** Commit `feat(valuation): EPV, analyst check, model registry`.

---

### Task 9: Consensus — classification, weights, MAD filter, confidence, trade gate

**Files:** Create `valbot/consensus.py`; Test `tests/test_consensus.py`

**Interfaces:**
- Consumes: `ModelResult`, `ReverseDcfResult`, `CompanySnapshot`, `Settings.consensus`, a calibration multipliers dict.
- Produces:
  - `classify(snap) -> Literal["financial","unprofitable_growth","dividend","standard"]`. Order of checks: financial first; then unprofitable_growth (ttm_eps < 0 and revenue_growth_yoy > 0.15); then dividend (ddm_eligible); else standard. REITs never reach this function (excluded by universe).
  - `BASE_WEIGHTS: dict[str, dict[str, float]]`: the §8.1 table verbatim, keyed by profile then model name.
  - `Consensus` dataclass with fields `consensus, spread_cv, min_value, max_value, n_families, confidence, profile, used: list[ModelResult], dropped: list[tuple[ModelResult, str]], weights: dict[str, float], reverse_dcf_score`.
  - `build_consensus(snap, run: ValuationRun, cfg, multipliers: dict[str, float]) -> Consensus | None`. Returns None (with a reason via `ConsensusFailure`) if no weighted valid value remains.
  - `trade_gate(price: float, c: Consensus, cfg) -> GateResult(passed: bool, margin_of_safety: float, reason: str)`.

Rules:
- A model is used only if its value is non-None and weight = base × multiplier > 0.
- MAD filter: modified z = 0.6745·|x − median|/MAD. Drop if z > 3.5. If MAD == 0, drop nothing.
- consensus = weighted mean.
- CV = weighted std/consensus.
- n_families = distinct `family` among the used models.
- confidence = 0.4·min(n/6, 1) + 0.4·(1 − min(CV/0.5, 1)) + 0.2·rdcf.
- rdcf:
  - 1.0 if implied ≤ growth_input
  - 1 − (implied − input)/0.10, floored at 0, if implied is higher
  - 0.5 if implied is None
- Gate: n_families ≥ 4, confidence ≥ 0.70, and mos = (consensus − price)/consensus ≥ 0.25. Each failure is named in the reason.

- [ ] **Step 1: Failing tests:**
  - `test_classify_profiles`: four snapshots, one per profile.
  - `test_mad_drops_outlier`: values [100, 105, 110, 95, 300] all weight 1 → median 105, MAD 5, z(300) = 26.3 → dropped; z(95) = 1.349 → kept; consensus = 102.5.
  - `test_mad_zero_keeps_all`: [100, 100, 100, 130] → MAD 0 → none dropped.
  - `test_ddm_weight_zero_for_standard`: profile standard ignores a valid ddm value.
  - `test_comps_count_as_one_family`: six comps values plus dcf → n_families == 2.
  - `test_confidence_formula`: n = 5, CV = 0.10, rdcf = 1 → 0.4·5/6 + 0.4·0.8 + 0.2 = **0.853333**.
  - `test_rdcf_score_partial`: implied = input + 0.05 → 0.5.
  - `test_gate_passes_and_fails_with_reasons`: consensus 100, price 70, n = 5, conf 0.85 → passed, mos 0.30. Price 80 → fail, reason contains "margin". n = 3 → reason contains "models".
  - `test_multipliers_scale_weights`: a multiplier of 2.0 on dcf doubles its weight entry.
- [ ] **Step 2–4:** Run (FAIL) → implement → run (PASS).
- [ ] **Step 5:** Commit `feat: consensus with fit weights, MAD filter, confidence, trade gate`.

---

### Task 10: Black-Scholes pricing, greeks, implied volatility

**Files:** Create `valbot/options/__init__.py`, `valbot/options/pricing.py`; Test `tests/options/test_pricing.py`

**Interfaces:** Produces:
- `bs_call(S, K, T_years, r, sigma) -> float`. Vectorized: accepts numpy arrays and broadcasts. When T ≤ 0 it returns max(S − K, 0).
- `bs_delta(S, K, T_years, r, sigma) -> float`.
- `implied_vol(price, S, K, T_years, r, lo=1e-4, hi=5.0) -> float|None` (Brent via `scipy.optimize.brentq`; None if price is outside arbitrage bounds).

- [ ] **Step 1: Failing tests:**
  - `test_bs_textbook`: S = 100, K = 100, T = 1, r = 0.05, σ = 0.2 → **10.45058** (abs 1e-4); delta **0.63683**.
  - `test_bs_expired_intrinsic`: T = 0, S = 110, K = 100 → 10.
  - `test_bs_vectorized_shape`: S array shape (3, 4) → output shape (3, 4).
  - `test_iv_roundtrip`: σ = 0.35 → price → `implied_vol` ≈ 0.35 (abs 1e-6).
  - `test_iv_none_below_intrinsic`.
- [ ] **Step 2–4:** Run (FAIL) → implement → run (PASS).
- [ ] **Step 5:** Commit `feat(options): Black-Scholes pricing and IV solver`.

---

### Task 11: Option chain model and synthetic chain builder

**Files:** Create `valbot/options/chain.py`; Test `tests/options/test_chain.py`

**Interfaces:** Produces:
- `@dataclass(frozen=True) OptionContract(underlying: str, expiry: date, strike: float, right: str = "C")` with `.symbol`: Alpaca/OCC compact form, e.g. `AAPL250117C00150000` (strike × 1000, zero-padded to 8 digits).
- `@dataclass(frozen=True) OptionQuote(contract, bid: float, ask: float, iv: float|None, delta: float|None, open_interest: int|None, volume: int|None)` with properties `mid`, `spread_pct = (ask − bid)/mid`.
- `@dataclass OptionChain(underlying, as_of: date, spot: float, quotes: list[OptionQuote])` with methods `expiries() -> list[date]`, `for_expiry(d) -> list[OptionQuote]`, `nearest_strike(expiry, target) -> OptionQuote`, `atm_iv(target_dte_days) -> float|None`.
- `synthetic_expiries(as_of: date) -> list[date]`: the third Fridays of the next 6 months plus third Fridays of January for the next 3 years, but only those ≤ as_of + 913 days. Returns a sorted, de-duplicated list.
- `strike_step(spot) -> float`: <25 → 1.0, <100 → 2.5, else 5.0.
- `build_synthetic_chain(underlying, as_of, spot, iv, r, cfg_backtest) -> OptionChain`:
  - strikes on the grid from 0.5·spot to 1.5·spot;
  - mid = bs_call;
  - spread = max(0.05, 0.05·mid); bid = max(mid − spread/2, 0.01); ask = mid + spread/2;
  - open_interest = 1000, volume = 100; delta from bs_delta; iv as given.

- [ ] **Step 1: Failing tests:**
  - `test_occ_symbol`: AAPL, 2025-01-17, 150 → `"AAPL250117C00150000"`; strike 72.5 → `...C00072500`.
  - `test_third_fridays`: as_of 2026-12-04 → first expiry 2026-12-18; includes 2027-01-15, 2028-01-21 and 2029-01-19 (all ≤ 2026-12-04 + 913 days = 2029-06-05); nothing later than 2029-06-05.
  - `test_synthetic_chain_prices`: spot 100, iv 0.2, r 0.05 → the quote at K = 100 for the expiry nearest 1 year has mid within 1% of bs_call for its exact T; spread == max(0.05, 0.05·mid).
  - `test_strike_grid`: spot 40 → steps of 2.5; first strike ≥ 20.
- [ ] **Step 2–4:** Run (FAIL) → implement → run (PASS).
- [ ] **Step 5:** Commit `feat(options): chain model and synthetic chain builder`.

---

### Task 12: Gap-close timing and expiration choice

**Files:** Create `valbot/options/timing.py`; Test `tests/options/test_timing.py`

**Interfaces:**
- Consumes: `OptionChain.expiries()`; a calibration dict `{"kappa": {bucket_key: float}, "dte_multiplier": float}`.
- Produces:
  - `gap_bucket(mos: float) -> str`: "25-40" (<0.40), "40-60" (<0.60), ">60".
  - `kappa_for(sector: str, mos: float, calibration: dict|None, cfg) -> tuple[float, str]`. Looks up `f"{sector}|{bucket}"`, then `f"*|{bucket}"`, then `"*|*"`. With no calibration it uses the default κ = ln(ln(1/(1−0.30))/0.05)/273 = **0.0071970**.
  - `estimate_close_days(price, consensus, kappa, momentum_12_1: float|None, rv60: float|None, sector_median_rv60: float|None, cfg) -> TimingEstimate(days: float, base_days: float, adjustments: list[str])`. gap₀ = ln(consensus/price). T = ln(gap₀/0.05)/κ. Then the momentum and vol multipliers from §9.1.
  - `choose_expiry(as_of, expiries, est: TimingEstimate, mos: float, next_earnings: date|None, cfg, dte_multiplier: float) -> ExpiryChoice(expiry: date|None, target_dte: int, leaps: bool, reason: str)`. Rules:
    1. target = max(dte_multiplier·T, 60).
    2. LEAPS if mos ≥ 0.40 or T ≥ 200; then target = max(target, 365).
    3. If next_earnings is after as_of + target, target = (next_earnings − as_of).days + 7.
    4. Cap target at 548 days.
    5. Choose the first expiry with DTE ≥ target. If none exists, choose the longest available expiry when its DTE ≥ 60, otherwise expiry None with reason "no expiry ≥ 60 days".

Note: the spec's "default half-life = 9 months" is implemented as "a 30% gap closes in 273 days". That matches how calibration defines κ (§12.1).

- [ ] **Step 1: Failing tests:**
  - `test_default_kappa`: ≈ 0.0071970 (rel 1e-5).
  - `test_close_days_default`: price 70, consensus 100 → **273.0** (rel 1e-6).
  - `test_adjustments_multiply`: momentum +0.1 and rv60 > sector median → 273·0.85·0.9 = **208.845**; both adjustments named in `adjustments`.
  - `test_expiry_leaps_when_slow`: T = 208.8 → leaps True, chosen expiry DTE ≥ 365; reason mentions "LEAPS".
  - `test_expiry_min_60`: T = 20, mos 0.26 → target 60.
  - `test_expiry_extends_past_earnings`: next earnings at as_of + 120, T = 40 → chosen DTE ≥ 127.
  - `test_no_long_enough_expiry`: expiries only 30 days out → expiry None.
  - `test_kappa_lookup_fallbacks`: sector key, then wildcard, then default; the source string says which was used.
- [ ] **Step 2–4:** Run (FAIL) → implement → run (PASS).
- [ ] **Step 5:** Commit `feat(options): gap-close timing and expiry choice`.

---

### Task 13: Strike selection by Monte Carlo expected value

**Files:** Create `valbot/options/strike.py`; Test `tests/options/test_strike.py`

**Interfaces:**
- Consumes: `OptionChain`, `OptionQuote`, `bs_call`, `bs_delta`, `Settings.options`, `Settings.exits`.
- Produces:
  - `candidate_strikes(chain, expiry, spot, consensus, cfg) -> dict[str, OptionQuote]` with keys "atm", "itm", "consensus". "itm" is the strike below spot whose delta is nearest 0.675 within [0.65, 0.70], else the nearest strike ≈ 7.5% ITM. Duplicate strikes collapse; the dict keeps the first label.
  - `simulate_ev(quote, spot, consensus, kappa, confidence, r, as_of, cfg_options, cfg_exits, rng: np.random.Generator) -> StrikeEval(label, strike, ev, p_hit_consensus, entry_cost, exit_mean, reason)`.
  - `choose_strike(...) -> StrikeChoice(quote: OptionQuote|None, evals: list[StrikeEval], reason: str)`. It picks the max EV and requires EV ≥ 0.20; otherwise quote None, with the reason listing all EVs.

Simulation, per candidate (vectorized over paths):
```
n = cfg_options.mc_paths; days = (expiry - as_of).days; σ = quote.iv; dt = 1/365
revert = rng.random(n) < confidence                    # path type
x0 = ln(spot); xc = ln(consensus)
each day: x += where(revert, kappa*(xc - x), 0) - 0.5*σ²*dt + σ*sqrt(dt)*Z
entry = quote.ask ; half = (ask - bid)/2
option value each day V = bs_call(exp(x), K, T_rem/365, r, σ)
exit on first of: exp(x) >= consensus  -> proceeds = V - half
                  V <= premium_stop*entry -> proceeds = V - half
                  T_rem <= roll_dte       -> proceeds = V - half   (roll not simulated)
                  expiry                  -> proceeds = max(S-K,0) - half (floored at 0)
ev = mean(proceeds)/entry - 1 ; p_hit = mean(hit consensus before exit)
```

- [ ] **Step 1: Failing tests** (all use `np.random.default_rng(7)` and `mc_paths=2000`):
  - `test_deterministic_with_seed`: two runs → identical EV.
  - `test_no_edge_no_trade`: confidence 0, consensus = spot·1.4 → every candidate EV < 0.20; `choose_strike(...).quote is None`; reason lists three EVs.
  - `test_strong_edge_trades`: confidence 1, κ = 0.02, consensus = spot·1.4, iv 0.25, 365-day expiry → chosen quote not None, best EV ≥ 0.20, p_hit > 0.8.
  - `test_candidates_labels`: chain from Task 11 with spot 100, consensus 140 → keys {"atm", "itm", "consensus"}; strikes 100, <100, 140.
  - `test_wide_spread_lowers_ev`: same quote with a 4× spread → lower EV.
- [ ] **Step 2–4:** Run (FAIL) → implement → run (PASS).
- [ ] **Step 5:** Commit `feat(options): Monte Carlo EV strike selection`.

---

### Task 14: Skip filters — IV rank, liquidity, spread

**Files:** Create `valbot/options/filters.py`; Test `tests/options/test_filters.py`

**Interfaces:** Produces:
- `iv_rank(current_iv: float, iv_history: Sequence[float], rv30_history: Sequence[float]) -> tuple[float|None, str]`.
  - When `len(iv_history) ≥ 252`, use the true rank: 100·(iv − min)/(max − min) over the last 252 values.
  - Otherwise use the proxy, the same formula over the last 252 values of rv30_history.
  - The str says "true" or "proxy". Returns None if the range is 0 or there is no data.
- `liquidity_ok(quote, cfg) -> tuple[bool, str]`: OI ≥ 100, volume ≥ 10, spread_pct ≤ 0.10. If OI or volume is None, the check fails with a reason.
- `passes_filters(quote, rank, cfg) -> tuple[bool, list[str]]`: rank > 50 fails.

- [ ] **Step 1: Failing tests:**
  - `test_true_rank`: history 0.2..0.4 (252 values), iv 0.35 → 75.0, "true".
  - `test_proxy_rank_when_short_history`: 10 IV values plus 252 rv30 values in 0.1..0.3, iv 0.25 → 75.0, "proxy".
  - `test_liquidity_fail_reasons`: OI 50 → reason contains "open interest"; spread 15% → reason contains "spread".
  - `test_iv_rank_blocks`: rank 60 → fail, reason contains "IV rank".
- [ ] **Step 2–4:** Run (FAIL) → implement → run (PASS).
- [ ] **Step 5:** Commit `feat(options): IV rank and liquidity filters`.

---

### Task 15: Risk manager, kill switch, live gate

**Files:** Create `valbot/risk.py`; Test `tests/test_risk.py`

**Interfaces:** Produces:
- `@dataclass PortfolioState(equity: float, open_equity: float, positions: list[PositionView])` where `PositionView(ticker, sector, premium_cost: float)`.
- `size_trade(ask: float, equity: float, cfg) -> tuple[int, str]`: contracts = floor(0.02·equity/(ask·100)); 0 means skip, with a reason.
- `check_new_trade(ticker, sector, premium_cost, state, cfg, is_roll: bool = False) -> tuple[bool, str]`. Checks:
  - max positions 8 (a roll doesn't add a position);
  - sector premium + new ≤ 0.06·equity (for a roll, the outgoing position's cost is excluded);
  - daily loss: equity ≤ open_equity·0.97 blocks entries and rolls;
  - kill switch;
  - one position per ticker.
- `kill_switch_active(data_dir: Path) -> bool` (the `KILL` file exists); `activate_kill(data_dir)`, `clear_kill(data_dir)`.
- `assert_live_allowed(settings, input_fn: Callable[[str], str] = input) -> None`. It returns silently if mode is paper. In live mode it raises `LiveTradingRefused` unless `settings.secrets.alpaca_paper is False` and `input_fn(prompt).strip() == "I UNDERSTAND THIS USES REAL MONEY"`.

- [ ] **Step 1: Failing tests:**
  - `test_size_trade`: ask 4.10, equity 100_000 → floor(2000/410) = 4; ask 25 → 0, reason contains "2%".
  - `test_max_positions`: 8 positions → blocked; a roll is allowed.
  - `test_sector_cap`: two Tech positions of $2,500 each, new $1,500 → 6,500 > 6,000 → blocked.
  - `test_daily_loss_blocks_entries`: open 100k, equity 96.9k → blocked, reason contains "daily loss".
  - `test_kill_switch_file`: `activate_kill(tmp)` → active, and `check_new_trade` is blocked; `clear_kill` → inactive.
  - `test_live_gate`: paper → no raise. Live + ALPACA_PAPER true → raises. Live + paper false + wrong phrase → raises. Correct phrase → ok.
- [ ] **Step 2–4:** Run (FAIL) → implement → run (PASS).
- [ ] **Step 5:** Commit `feat: risk limits, kill switch, live trading gate`.

---

### Task 16: Exit and single-roll rules

**Files:** Create `valbot/exits.py`; Test `tests/test_exits.py`

**Interfaces:**
- Consumes: `GateResult` from Task 9 (passed in as a bool plus reason), `Settings.exits`.
- Produces:
  - `@dataclass OpenPosition(id, ticker, sector, contract: OptionContract, qty: int, entry_premium: float, entry_spot: float, entry_date: date, first_entry_date: date, rolls: int)`.
  - `decide_exit(pos, as_of, spot: float|None, option_mid: float|None, consensus: float|None, gate_passed_now: bool, kill: bool, cfg) -> ExitDecision(action: Literal["hold","sell","roll"], reason: str)`.

Order (§10):
1. kill → sell.
2. spot or option_mid is None → hold, reason "no quote" (Review Focus 3).
3. spot ≥ consensus → sell "target".
4. consensus < entry_spot → sell "thesis broken". A consensus of None counts as thesis broken.
5. option_mid ≤ 0.5·entry_premium → sell "premium stop".
6. DTE ≤ 21:
   - roll if rolls < 1, gate_passed_now, and (as_of − first_entry_date) < 548 − 60;
   - else sell, with the reason naming which roll condition failed.
7. Otherwise hold.

- [ ] **Step 1: Failing tests** (one per branch, table-driven):
  - `test_target_hit`
  - `test_thesis_broken`
  - `test_consensus_na_is_thesis_broken`
  - `test_premium_stop`
  - `test_roll_once`
  - `test_no_second_roll`
  - `test_no_roll_when_gate_fails`
  - `test_no_roll_past_hold_cap`
  - `test_kill_sells`
  - `test_missing_quote_holds_position` (Review Focus 3)
  - `test_order_target_beats_stop`: target hit and stop hit on the same day → "target".
- [ ] **Step 2–4:** Run (FAIL) → implement → run (PASS).
- [ ] **Step 5:** Commit `feat: exit rules with single roll`.

---

### Task 17: SQLite store

**Files:** Create `valbot/orders.py`, `valbot/schema.sql`, `valbot/store.py`; Test `tests/test_store.py`

**Interfaces:** Produces `Store(path: Path | ":memory:")`, which creates the schema on open, with methods:

- `start_run(mode: str, kind: str, forced: bool, note: str) -> int`.
- `save_valuations(run_id, as_of, ticker, results: list[ModelResult])`.
- `save_consensus(run_id, as_of, ticker, price, c: Consensus | None, gate: GateResult | None)`.
- `save_decision(run_id, as_of, ticker, action: str, reason: str, details: dict)` (JSON).
- `save_intent(as_of, intent: OrderIntent) -> int`. Unique on (as_of, ticker, side); returns the existing id if one is already present.
- `pending_intents(as_of) -> list[OrderIntent]`; `mark_intent(id, status)`.
- `record_fill(intent_id, filled_qty, price, as_of)`.
- `open_position(...) -> int`; `close_position(id, as_of, proceeds, reason)`; `open_positions() -> list[OpenPosition]`.
- `save_iv(ticker, as_of, atm_iv)`; `iv_history(ticker, end, n=252) -> list[float]`.
- `save_equity(as_of, equity, open_equity)`; `equity_curve() -> pd.Series`; `closed_trades() -> pd.DataFrame`.

Tables: `runs, valuations, consensus, decisions, intents, fills, positions, iv_history, daily_equity` (§13), each with an `as_of TEXT` ISO date. 

`valbot/orders.py` (this task) defines `@dataclass OrderIntent(as_of: date, ticker: str, side: Literal["buy","sell"], contract: OptionContract, qty: int, limit_price: float, reason: str, kind: Literal["entry","exit","roll_out","roll_in"], position_id: int|None = None, id: int|None = None)` and `@dataclass Fill(intent_id, filled_qty: int, price: float)`.

- [ ] **Step 1: Failing tests:**
  - `test_roundtrip_position`: open → open_positions has 1 → close → closed_trades has 1 row with return computed.
  - `test_intent_unique_per_day`: saving the same (as_of, ticker, side) twice → same id, one row.
  - `test_iv_history_order_and_limit`.
  - `test_valuations_persist_na_reason`.
- [ ] **Step 2–4:** Run (FAIL) → implement → run (PASS).
- [ ] **Step 5:** Commit `feat: SQLite store`.

---

### Task 18: Broker protocol and SimBroker

**Files:** Create `valbot/broker/__init__.py`, `valbot/broker/base.py`, `valbot/broker/sim_broker.py`; Test `tests/broker/test_sim_broker.py`

**Interfaces:** Produces:
- Consumes `OrderIntent` and `Fill` from `valbot/orders.py` (Task 17).
- `class Broker(Protocol)`: `account() -> Account(equity, cash)`, `submit(intent) -> str` (order id), `poll_fills() -> list[Fill]`, `cancel_open() -> None`.
- `limit_price(quote, side, cfg) -> float`: buy = mid + 0.25·(ask − bid); sell = mid − 0.25·(ask − bid).
- `SimBroker(quote_fn: Callable[[OptionContract], OptionQuote|None], fee_per_contract: float, starting_cash: float, fill_ratio_fn=None)`:
  - buys fill if limit ≥ quote.mid; sells fill if limit ≤ quote.mid;
  - fills at the limit price; cash is adjusted by price·100·qty ± fees;
  - `fill_ratio_fn` (tests only) can cause partial fills; unfilled quantity is cancelled by `cancel_open`;
  - equity = cash + Σ marked positions (mid).

- [ ] **Step 1: Failing tests:**
  - `test_buy_fills_at_limit_and_debits_cash`: limit 4.10, qty 2, fee 0.65 → cash −(820 + 1.30).
  - `test_no_quote_no_fill`.
  - `test_limit_price_buy_sell`: bid 4, ask 4.4 → buy 4.30, sell 4.10.
  - `test_partial_fill_records_filled_qty_only` (Review Focus 4): fill ratio 0.5 on qty 4 → Fill.filled_qty 2; after `cancel_open`, nothing more fills.
- [ ] **Step 2–4:** Run (FAIL) → implement → run (PASS).
- [ ] **Step 5:** Commit `feat(broker): broker protocol and simulated broker`.

---

### Task 19: Data provider protocol and the daily strategy

**Files:** Create `valbot/data/__init__.py`, `valbot/data/base.py`, `valbot/strategy.py`; Test `tests/test_strategy.py` (with an in-memory `FakeProvider` in `tests/fakes.py`)

**Interfaces:**
- Produces `class DataProvider(Protocol)` with methods:
  - `universe(as_of) -> list[str]`
  - `snapshot(ticker, as_of) -> CompanySnapshot | None`
  - `spot(ticker, as_of) -> float | None`
  - `closes(ticker, end: date, days: int) -> pd.Series`
  - `option_chain(ticker, as_of) -> OptionChain | None`
  - `quote(contract, as_of) -> OptionQuote | None`
  - `next_earnings(ticker, as_of) -> date | None`
  - `risk_free(as_of) -> float`
- Produces in `strategy.py`:
  - `@dataclass Calibration(multipliers: dict[str, float], kappa: dict[str, float], dte_multiplier: float, gate_passed: bool, meta: dict)` with `Calibration.default()` (all multipliers 1.0, empty kappa, dte 1.75, gate_passed False) and `Calibration.load(path) -> Calibration` (raises `CalibrationError` on malformed JSON).
  - `scan(as_of, provider, store, settings, calib, rng) -> list[OrderIntent]` performs, in order:
    1. `PeerTable` from all snapshots.
    2. Per ticker: rates, `run_all_models`, `build_consensus`, `trade_gate`, `analyst_check`.
    3. For gate passers: timing → chain → `choose_expiry` → `candidate_strikes` → filters (iv_rank from `store.iv_history` and 30-day realized vol computed from `provider.closes`) → `choose_strike` → `size_trade` → `check_new_trade`.
    4. Saves every valuation, consensus and decision with a reason.
    5. Returns entry intents.

    A provider exception for one ticker is caught, recorded as decision "error", and the scan continues.
  - `manage_positions(as_of, provider, store, settings, calib, rng, kill: bool) -> list[OrderIntent]`: applies `decide_exit` per open position. A roll produces a `roll_out` sell plus a `roll_in` buy chosen by the same expiry/strike logic, with `first_entry_date` carried over.
  - `execute(as_of, provider, broker, store, settings, allow_orders: bool) -> list[Fill]`:
    - re-quotes each pending intent for `as_of`, recomputes the limit, and submits;
    - intents already marked submitted are skipped (idempotent);
    - if `allow_orders` is False, intents are marked "blocked" with the reason "backtest gate not passed".

- [ ] **Step 1: Failing tests** (FakeProvider with ACME-like snapshots for 6 tickers; synthetic chains from Task 11):
  - `test_scan_creates_entry_with_reasons`: one cheap ticker (price 60% of consensus) → one buy intent; the decisions table has a reason for every ticker.
  - `test_scan_survives_provider_exception` (Review Focus 1): a provider that raises for one ticker → decision "error" for it, others processed.
  - `test_manage_positions_target_sells`.
  - `test_manage_positions_roll_creates_two_intents`.
  - `test_execute_is_idempotent_per_day` (Review Focus 5): call `execute` twice → broker received each intent once.
  - `test_execute_blocked_without_gate`: allow_orders False → no broker submits; intents status "blocked".
- [ ] **Step 2–4:** Run (FAIL) → implement → run (PASS).
- [ ] **Step 5:** Commit `feat: daily strategy scan, position management, execution`.

---

### Task 20: EDGAR client, SIC mapping, point-in-time snapshot builder

**Files:** Create `valbot/data/edgar.py`, `valbot/data/sic_map.py`, `valbot/data/snapshot_builder.py`; Test `tests/data/test_edgar.py`, `tests/data/test_snapshot_builder.py`, fixtures `tests/fixtures/companyfacts_sample.json`, `tests/fixtures/submissions_sample.json` (hand-written, small)

**Interfaces:**
- Produces in `edgar.py`:
  - `EdgarClient(email: str, cache_dir: Path, session=None)`. Sends header `User-Agent: valbot <email>`; a token-bucket limiter allows ≤ 10 req/s; caches JSON on disk; raises `ValueError` if email is empty.
  - `ticker_to_cik() -> dict[str, int]` from `https://www.sec.gov/files/company_tickers.json`.
  - `companyfacts(cik) -> dict` from `https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010d}.json`.
  - `submissions(cik) -> dict` (for `sic` and filing dates) from `https://data.sec.gov/submissions/CIK{cik:010d}.json`.
  - `refresh_if_new_filing(cik) -> bool`.
- Produces in `sic_map.py`:
  - `sector_for_sic(sic: int) -> str`, returning one of the 11 GICS sector names.
  - `industry_for_sic(sic) -> str` (the SIC 3-digit group description).
  - `is_reit(sic) -> bool` (6798).
  - Ranges: 6000–6299 and 6300–6411 → "Financials"; 6500–6799 except 6798 → "Real Estate"; plus a full table for the rest.
- Produces in `snapshot_builder.py`:
  - `TAGS: dict[str, list[str]]`, the fallback lists. Primary entries:
    - revenue: `Revenues`, `RevenueFromContractWithCustomerExcludingAssessedTax`, `SalesRevenueNet`
    - cfo: `NetCashProvidedByUsedInOperatingActivities`
    - capex: `PaymentsToAcquirePropertyPlantAndEquipment`
    - ebit: `OperatingIncomeLoss`
    - da: `DepreciationDepletionAndAmortization`, `DepreciationAndAmortization`
    - net_income: `NetIncomeLoss`
    - interest_expense: `InterestExpense`
    - eps: `EarningsPerShareDiluted`
    - book_value: `StockholdersEquity`
    - dps: `CommonStockDividendsPerShareDeclared`, `CommonStockDividendsPerShareCashPaid`
    - total_debt: `LongTermDebt`, `LongTermDebtNoncurrent` + `LongTermDebtCurrent`, `DebtCurrent`
    - cash: `CashAndCashEquivalentsAtCarryingValue`
    - tax: `IncomeTaxExpenseBenefit` / `IncomeLossFromContinuingOperationsBeforeIncomeTaxesExtraordinaryItemsNoncontrollingInterest`
    - shares: `dei:EntityCommonStockSharesOutstanding`, `WeightedAverageNumberOfDilutedSharesOutstanding`
  - `FactTable.from_companyfacts(json) -> FactTable`, normalized rows `(tag, start, end, value, form, fy, fp, filed)`.
  - `FactTable.annual(field, as_of) -> list[float]`. Takes 10-K facts with a duration of 350–380 days. Only facts with `filed < as_of` are visible. For each fiscal period end it uses the latest-filed visible value, so a restatement applies only after its own filing. Returns oldest→newest, up to 6 values.
  - `FactTable.ttm(field, as_of) -> float|None`: the latest 10-K plus YTD 10-Q minus the prior-year YTD.
  - `FactTable.instant(field, as_of) -> float|None` (balance sheet).
  - `build_snapshot(ticker, as_of, facts, sic, price, beta, rf, aaa, splits: pd.Series, extras: dict) -> CompanySnapshot | None`. `extras` carries forward_eps, analyst_target and live shares. Per-share facts (eps, dps) dated before a split are divided by the cumulative split ratio after that date (Review Focus 2). Returns None if revenue has fewer than 3 annual values.

- [ ] **Step 1: Failing tests:**
  - `test_user_agent_and_rate_limit`: a fake session records headers and timestamps; 25 calls take ≥ 2.0 s (monkeypatched clock); UA == "valbot a@b.c".
  - `test_requires_email`.
  - `test_fact_invisible_before_filed`: FY2015 revenue filed 2016-02-20 → absent on 2016-02-20, present on 2016-02-21.
  - `test_restatement_applies_after_its_filing`: FY2015 is 100 in the first filing and 90 restated on 2017-02-20 → 100 as of 2016-06-01, 90 as of 2017-06-01.
  - `test_tag_fallback`: revenue only under `SalesRevenueNet` → found.
  - `test_ttm_from_quarters`.
  - `test_per_share_facts_split_adjusted` (Review Focus 2): EPS 4.00 for FY2019 and a 4:1 split on 2020-08-31 → as of 2021-01-01 the EPS series shows 1.00 for FY2019.
  - `test_sic_mapping`: 6022 → Financials; 6798 → is_reit; 3571 → "Information Technology".
- [ ] **Step 2–4:** Run (FAIL) → implement → run (PASS).
- [ ] **Step 5:** Commit `feat(data): EDGAR client, SIC mapping, point-in-time snapshots`.

---

### Task 21: Universe, rates, prices, HistoricalProvider

**Files:** Create `valbot/data/cache.py`, `valbot/data/universe.py`, `valbot/data/rates.py`, `valbot/data/prices.py`, `valbot/data/historical.py`; Test `tests/data/test_historical.py`

**Interfaces:**
- `cache.disk_cache(dir, key, max_age_days, loader) -> Any` (parquet for DataFrames, JSON otherwise).
- `universe.current_sp500(cache_dir) -> pd.DataFrame[ticker, name, cik]`. Reads the Wikipedia "List of S&P 500 companies" table via `requests` with a UA header and `pd.read_html(StringIO(...))`. Tickers are normalized: "." → "-" for yfinance. REITs are dropped later via SIC.
- `rates.treasury_10y(start, end) -> pd.Series` (yfinance `^TNX`/100); `rates.aaa_yield(start, end) -> pd.Series` (FRED CSV `https://fred.stlouisfed.org/graph/fredgraph.csv?id=AAA`, /100). On download failure, use a constant series at `aaa_fallback` and log a warning. Both are as-of lookups that forward-fill and never look ahead.
- `prices.load_history(tickers, start, end, cache_dir) -> dict[str, pd.DataFrame[open, close]]`; `prices.splits(ticker) -> pd.Series`.
- `HistoricalProvider(settings, edgar: EdgarClient, prices, rates, universe_df, sic_by_ticker, iv_multiplier: float)` implements `DataProvider`:
  - `snapshot` uses `FactTable` as of the date, beta from 60 monthly returns vs. SPY up to `as_of`, and rf/aaa as of the date. forward_eps and analyst_target are None.
  - `option_chain` = `build_synthetic_chain` with iv = rv30 × iv_multiplier.
  - `quote` is priced from the same day's close. An `open_quote(contract, as_of)` variant prices from the open, for executions.
  - `next_earnings` = the next 10-Q/10-K filing date after as_of from submissions. It uses future filing dates only as an approximate calendar, never their contents. This is the only allowed look-forward, and it is documented in the code comment and the report.
  - `spot` returns None on non-trading days.

- [ ] **Step 1: Failing tests** (offline, with small synthetic price frames and the Task 20 fixtures):
  - `test_rates_no_lookahead`: a series that changes on 2015-06-01 → value as of 2015-05-31 is the old one.
  - `test_snapshot_uses_only_past_prices_for_beta`: altering prices after as_of doesn't change beta.
  - `test_option_chain_iv_multiplier`: rv30 0.2, multiplier 1.1 → quotes' iv 0.22.
  - `test_spot_none_on_holiday`.
  - `test_universe_parse` from a saved HTML fixture `tests/fixtures/sp500_wiki.html` (5 rows).
  - `@pytest.mark.network test_live_wikipedia_and_fred` (skipped by default).
- [ ] **Step 2–4:** Run (FAIL) → implement → run (PASS).
- [ ] **Step 5:** Commit `feat(data): universe, rates, prices, historical provider`.

---

### Task 22: Backtest engine

**Files:** Create `valbot/backtest/__init__.py`, `valbot/backtest/engine.py`; Test `tests/backtest/test_engine.py`

**Interfaces:**
- Consumes: `scan`, `manage_positions`, `execute`, `SimBroker`, `Store`, `DataProvider`.
- Produces:
  - `run_backtest(provider, settings, calib: Calibration, start: date, end: date, store: Store, seed: int = 42) -> BacktestResult(run_id, metrics: dict, trades: pd.DataFrame, equity: pd.Series)`.

    Loop over trading days (the days SPY has a price). On day D:
    1. `execute` the intents from D−1, priced at D's open via `provider.open_quote`, with `allow_orders=True`.
    2. Mark to market and `save_equity`.
    3. Run `manage_positions`, then `scan` (every `scan_every_n_days`) on D's close.

    At `end`, close all positions at the close.
  - `compute_metrics(trades: pd.DataFrame, equity: pd.Series) -> dict` with keys `n_trades, win_rate, avg_return, median_return, total_return, cagr, max_drawdown, avg_days_held, exits_by_reason, rolls, roll_win_rate`.

- [ ] **Step 1: Failing tests:**
  - `test_metrics_hand_example`: trades with returns [0.5, −0.5, 1.0, −0.2] → win_rate 0.5, avg 0.2, median 0.15. Equity [100, 120, 90, 135] → max_drawdown 0.25.
  - `test_engine_end_to_end_tiny`: FakeProvider, 3 tickers, 60 trading days, one ticker scripted to rise to consensus → exactly one trade, exit reason "target", positive return. Store has equity rows for every day.
  - `test_next_day_execution`: an intent created on D is filled at D+1's open quote, not D's.
  - `test_engine_deterministic`: same seed → identical metrics.
- [ ] **Step 2–4:** Run (FAIL) → implement → run (PASS).
- [ ] **Step 5:** Commit `feat(backtest): event-driven daily engine and metrics`.

---

### Task 23: Attribution, calibration, walk-forward, gate decision

**Files:** Create `valbot/backtest/attribution.py`, `valbot/backtest/calibrate.py`; Test `tests/backtest/test_calibrate.py`

**Interfaces:**
- Produces in `attribution.py`:
  - `model_signals(valuations: pd.DataFrame, closes: dict[str, pd.Series], mos: float, horizon_days: int) -> pd.DataFrame`. Input columns are as_of, ticker, model, value, price. A row is a signal when (value − price)/value ≥ 0.25. Output columns: `model, ticker, as_of, hit: bool, days_to_hit: float|NaN`. It is vectorized per ticker using a rolling forward max of closes.
  - `model_scorecard(signals, consensus_signals) -> pd.DataFrame`: per model n_signals, hit_rate, median_days, plus a "consensus" row.
- Produces in `calibrate.py`:
  - `gate_events(consensus_rows: pd.DataFrame, closes, cooldown_days=30, horizon_days=548) -> pd.DataFrame` with columns `ticker, sector, as_of, mos, gap0, duration, observed`. Each row is one event per ticker per 30 days; duration is the days until close ≥ consensus at the event, censored at 548 or at data end.
  - `kaplan_meier_median(durations, observed) -> float|None`.
  - `fit_kappa(events, min_events=30) -> dict[str, float]`, with keys `"{sector}|{bucket}"`, `"*|{bucket}"` and `"*|*"`. κ = ln(median gap0/0.05)/T½; a bucket is skipped if it has fewer than min_events or T½ is None.
  - `fit_multipliers(scorecard, min_signals=50, clamp=(0.5, 2.0)) -> dict[str, float]`: hit_rate/median hit_rate across models, clamped; models with < 50 signals → 1.0.
  - `gate_check(metrics, cfg_gate) -> tuple[bool, list[str]]`.
  - `walk_forward(provider_factory, settings, store) -> Calibration`:
    1. Pass 1 on start..train_end with `Calibration.default()`; fit.
    2. Pass 2 on train_end+1..end with each `dte_multiplier_choices` value; the best avg_return gives the OOS metrics.
    3. Final fit on events and signals from both passes.
    4. Return a `Calibration` with `gate_passed` and `meta` = {date ranges, oos metrics, gate reasons, git commit (`git rev-parse HEAD`), created}.

    `Calibration.save(path)` writes JSON.

- [ ] **Step 1: Failing tests:**
  - `test_km_median_with_censoring`: durations [30, 60, 90, 120, 150], observed [1, 1, 1, 0, 1] → S(30) = 0.8, S(60) = 0.6, S(90) = 0.4 → median **90**.
  - `test_km_none_when_never_below_half`.
  - `test_fit_kappa_formula_and_fallback`: 40 events in "Industrials|25-40" with median gap0 0.3567 and T½ 273 → κ ≈ 0.0071970. A bucket with 10 events is absent; "*|25-40" is present.
  - `test_multipliers_clamped`: hit rates {a: 0.9, b: 0.3, c: 0.6, d: 0.6} with median 0.6 → a 1.5, b 0.5, c 1.0. A model with 20 signals → 1.0.
  - `test_model_signals_hit_and_days`: a scripted price path that hits the value on day 40 → hit True, days 40.
  - `test_gate_check`: metrics {n_trades 40, avg_return 0.05, max_drawdown 0.2} → pass. n 20 → fail, reason mentions "trades". dd 0.4 → fail.
  - `test_calibration_json_roundtrip`.
- [ ] **Step 2–4:** Run (FAIL) → implement → run (PASS).
- [ ] **Step 5:** Commit `feat(backtest): attribution, calibration, walk-forward gate`.

---

### Task 24: Backtest report and synthetic-price validation

**Files:** Create `valbot/backtest/report.py`, `valbot/backtest/validate.py`; Test `tests/backtest/test_report.py`

**Interfaces:**
- `validate.synthetic_vs_real(trades: pd.DataFrame, provider, alpaca_bars_fn) -> pd.DataFrame | None`. For traded contracts with entry ≥ 2024-02-01, it compares the synthetic entry price with the Alpaca daily option bar close on the same date. It returns per-trade abs % error, or None if there are no keys or no rows. `alpaca_bars_fn` is injected; the real one uses `OptionHistoricalDataClient.get_option_bars`.
- `report.write_backtest_report(out_dir: Path, results: dict[str, BacktestResult], calib: Calibration, scorecard: pd.DataFrame, events: pd.DataFrame, validation: pd.DataFrame|None, sensitivity: dict[float, dict]) -> Path`. It writes `reports/backtest/YYYY-MM-DD/report.md` plus `equity.png` and `gap_close.png`. Sections, in order:
  1. Summary + PASS/FAIL gate with reasons.
  2. The survivorship note (exact text from Global Constraints).
  3. Out-of-sample metrics table.
  4. In-sample metrics.
  5. Equity curve.
  6. Exits by reason, and rolls.
  7. Gap-close times: KM median actual vs. estimated per bucket.
  8. Model scorecard, alone vs. consensus.
  9. Calibration values.
  10. IV-multiplier sensitivity.
  11. Synthetic vs. real option prices.
  12. Known limitations: synthetic options pre-2024, earnings dates from filings, no forward EPS or analyst targets in the backtest.

- [ ] **Step 1: Failing tests:**
  - `test_report_contains_sections`: small fake results → file exists; contains the survivorship sentence verbatim, "PASS" or "FAIL", "Model scorecard", "Sensitivity"; PNG files exist.
  - `test_validation_error_pct`: synthetic 2.0 vs. real 2.5 → 20% error.
- [ ] **Step 2–4:** Run (FAIL) → implement (matplotlib `Agg` backend) → run (PASS).
- [ ] **Step 5:** Commit `feat(backtest): Markdown report and synthetic price validation`.

---

### Task 25: Live data provider and Alpaca broker

**Files:** Create `valbot/data/yfinance_live.py`, `valbot/broker/alpaca_broker.py`; Test `tests/data/test_live_provider.py`, `tests/broker/test_alpaca_broker.py` (mocks only)

**Interfaces:**
- `LiveProvider(settings, edgar, store, yf_module=yfinance, alpaca_data=None)` implements `DataProvider`:
  - `snapshot` = `build_snapshot` from EDGAR facts as of today, plus yfinance price, splits, `info["forwardEps"]`, `info["targetMeanPrice"]`, `info["sharesOutstanding"]`. Beta uses the same `regress_beta` as the backtest. Sector and industry come from SIC.
  - `option_chain` comes from Alpaca: `OptionHistoricalDataClient.get_option_chain(OptionChainRequest(underlying_symbol=...))` for quotes, IV, delta and daily volume, plus `TradingClient.get_option_contracts(GetOptionContractsRequest(underlying_symbols=[...], status=active))` for open_interest. Results are merged into `OptionChain`. The day's ATM IV is saved via `store.save_iv`.
  - `next_earnings` = yfinance `Ticker.calendar`.
  - `risk_free` = `^TNX`.
- `AlpacaBroker(settings)` implements `Broker`:
  - constructs `TradingClient(key, secret, paper=settings.secrets.alpaca_paper)`;
  - **before constructing, calls `assert_live_allowed(settings)` when mode is live**;
  - `submit` uses `LimitOrderRequest(symbol=contract.symbol, qty, side, time_in_force=TimeInForce.DAY, limit_price=round(limit, 2))`;
  - `poll_fills` maps `filled_qty` and `filled_avg_price`;
  - `cancel_open` = `cancel_orders()`;
  - `account` gives equity, and last_equity as open_equity.

- [ ] **Step 1: Failing tests** (all with `unittest.mock`):
  - `test_live_snapshot_uses_edgar_and_yf_extras`: mocked yf info → forward_eps and analyst_target set; sector from SIC.
  - `test_chain_merge_open_interest`: mocked Alpaca chain + contracts → OptionQuote has OI and volume.
  - `test_alpaca_paper_flag`: settings paper → TradingClient called with `paper=True`.
  - `test_alpaca_live_requires_confirmation`: mode live, wrong phrase → `LiveTradingRefused`, TradingClient never constructed.
  - `test_submit_builds_limit_day_order`.
  - `@pytest.mark.network test_paper_account_reachable` (skipped by default).
- [ ] **Step 2–4:** Run (FAIL) → implement → run (PASS).
- [ ] **Step 5:** Commit `feat: live yfinance/EDGAR provider and Alpaca broker`.

---

### Task 26: Daily summary report

**Files:** Create `valbot/reporting/__init__.py`, `valbot/reporting/daily.py`; Test `tests/reporting/test_daily.py`

**Interfaces:** Produces `write_daily_summary(as_of: date, store: Store, settings, calib: Calibration, out_dir: Path) -> Path`. It writes `reports/daily/YYYY-MM-DD.md` and returns its path. The CLI also prints it. Sections:
1. Header: mode (PAPER/LIVE), gate status, and any `--force` override recorded in `runs`, which is always shown.
2. Account and risk usage: equity, positions n/8, sector premium %, daily loss status, kill switch.
3. New trades: per trade, a model table (value, weight, used or dropped with reason), consensus, spread, confidence, analyst check, and the expiry reason and strike reason (all three EVs).
4. Exits and rolls with reasons.
5. Open positions: entry, spot, consensus, P&L %, DTE, progress to target %.
6. Top 10 skipped gate-passers and why.

- [ ] **Step 1: Failing tests:**
  - `test_summary_sections_and_reasons`: store seeded with one entry, one exit and one skip → file contains each section header, the strike reason text, and the skip reason.
  - `test_force_override_shown`: a run with forced=True → the header contains "GATE OVERRIDDEN (--force)".
- [ ] **Step 2–4:** Run (FAIL) → implement → run (PASS).
- [ ] **Step 5:** Commit `feat(reporting): daily summary`.

---

### Task 27: CLI, gate enforcement, scheduler, README

**Files:** Create `valbot/gate.py`, `valbot/cli.py`, `valbot/scheduler.py`, `README.md`; Test `tests/test_cli.py`, `tests/test_gate.py`

**Interfaces:**
- `gate.orders_allowed(settings, calib_path, force: bool) -> tuple[bool, str]`:
  - missing or malformed calibration → (False, reason);
  - `gate_passed` False and not force → False;
  - force in **live** mode → False, "cannot force in live mode";
  - force in paper → True, with reason "forced".
- `cli.main(argv=None)` (argparse) subcommands:
  - `scan`: refresh, scan, save intents, daily summary. Never orders.
  - `trade [--force]`: execute pending intents and manage positions. Calls `orders_allowed`; records the run with `forced`.
  - `run [--force]`: scheduler.
  - `backtest [--start --end]`: walk-forward, then writes `calibration.json` and the report.
  - `report [--date]`.
  - `status`: positions, gate, kill.
  - `kill [--flatten]`: `activate_kill`, `broker.cancel_open()`, and with `--flatten` submits sell intents for every position at the limit.
  - `unkill`.
  - Every command that builds a broker goes through `AlpacaBroker`, so the live gate applies.
- `scheduler.build_scheduler(settings, jobs) -> BlockingScheduler`. Uses CronTrigger in America/New_York at the refresh, execute and scan times, Mon–Fri. Each job first checks the Alpaca trading calendar and returns if the market is closed. In live mode, `assert_live_allowed` runs once at start, before the scheduler starts.
- README: what the bot does and its risks, setup (venv, `pip install -e .`, Alpaca paper keys, `.env`), the order "backtest → read report → scan → trade", every CLI command, the config reference (point at `config/default.yaml`), the survivorship note, and how live trading is enabled and why it is gated.

- [ ] **Step 1: Failing tests:**
  - `test_orders_allowed_matrix`: the cases above (6 cases).
  - `test_cli_trade_blocked_without_calibration`: `main(["trade"])` with a tmp config and no calibration → exit code 2, message contains "backtest gate"; broker submit not called (mock).
  - `test_cli_trade_force_records_run`: paper, force → `runs.forced == 1`.
  - `test_cli_kill_creates_file_and_cancels`.
  - `test_scheduler_jobs_registered`: three jobs with the configured times and timezone.
- [ ] **Step 2–4:** Run (FAIL) → implement → run (PASS).
- [ ] **Step 5:** Full suite: `pytest -q` → all pass, network tests deselected.
- [ ] **Step 6:** Commit `feat: CLI, backtest gate enforcement, scheduler, README` and push the branch.

---

## Spec coverage check

| Spec § | Task(s) |
|---|---|
| §5 architecture, no I/O in engine | 2–19, Global Constraints |
| §6 data (EDGAR live+backtest, yfinance extras, Alpaca chains, rates, universe, SIC sectors) | 20, 21, 25 |
| §7 models 7.1–7.9 | 2–8 |
| §8 consensus, weights, MAD, confidence, gate | 9 |
| §9 timing, expiry, strike EV, filters | 12, 13, 14 (chain 11, pricing 10) |
| §10 exits + single roll, order limits | 16, 18, 19 |
| §11 risk, kill switch, live gate | 15, 25, 27 |
| §12 backtester, synthetic options, validation, walk-forward, report | 21–24 |
| §12.1 calibration method | 23 |
| §12.2 gate before paper trading | 23, 27, 26 |
| §13 storage + daily summary | 17, 26 |
| §14 scheduler + CLI | 27 |
| §15 stack, .env.example | 1 |
| §16 testing | every task |
