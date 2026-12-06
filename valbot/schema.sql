CREATE TABLE IF NOT EXISTS runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    started TEXT NOT NULL,
    as_of TEXT NOT NULL,
    mode TEXT NOT NULL,
    kind TEXT NOT NULL,
    forced INTEGER NOT NULL DEFAULT 0,
    note TEXT NOT NULL DEFAULT ''
);
CREATE TABLE IF NOT EXISTS valuations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id INTEGER, as_of TEXT NOT NULL, ticker TEXT NOT NULL,
    model TEXT NOT NULL, family TEXT NOT NULL,
    value REAL, reason TEXT NOT NULL, inputs TEXT NOT NULL DEFAULT '{}'
);
CREATE INDEX IF NOT EXISTS ix_val ON valuations(as_of, ticker);
CREATE TABLE IF NOT EXISTS consensus (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id INTEGER, as_of TEXT NOT NULL, ticker TEXT NOT NULL,
    price REAL, consensus REAL, spread_cv REAL, min_value REAL, max_value REAL,
    n_families INTEGER, confidence REAL, profile TEXT, reverse_dcf_score REAL,
    weights TEXT, used TEXT, dropped TEXT,
    gate_passed INTEGER, margin_of_safety REAL, reason TEXT NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS ix_cons ON consensus(as_of, ticker);
CREATE TABLE IF NOT EXISTS decisions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id INTEGER, as_of TEXT NOT NULL, ticker TEXT NOT NULL,
    action TEXT NOT NULL, reason TEXT NOT NULL, details TEXT NOT NULL DEFAULT '{}'
);
CREATE INDEX IF NOT EXISTS ix_dec ON decisions(as_of);
CREATE TABLE IF NOT EXISTS intents (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    as_of TEXT NOT NULL, ticker TEXT NOT NULL,
    side TEXT NOT NULL, kind TEXT NOT NULL,
    underlying TEXT NOT NULL, expiry TEXT NOT NULL, strike REAL NOT NULL,
    right TEXT NOT NULL, qty INTEGER NOT NULL, limit_price REAL NOT NULL,
    reason TEXT NOT NULL, position_id INTEGER,
    status TEXT NOT NULL DEFAULT 'pending', order_id TEXT,
    sector TEXT,
    mode TEXT NOT NULL DEFAULT 'paper',
    UNIQUE (as_of, ticker, side, kind)
);
CREATE TABLE IF NOT EXISTS fills (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    intent_id INTEGER NOT NULL, as_of TEXT NOT NULL,
    filled_qty INTEGER NOT NULL, price REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS positions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ticker TEXT NOT NULL, sector TEXT NOT NULL,
    underlying TEXT NOT NULL, expiry TEXT NOT NULL, strike REAL NOT NULL,
    right TEXT NOT NULL, symbol TEXT NOT NULL,
    qty INTEGER NOT NULL, entry_premium REAL NOT NULL, entry_spot REAL NOT NULL,
    entry_date TEXT NOT NULL, first_entry_date TEXT NOT NULL, rolls INTEGER NOT NULL,
    status TEXT NOT NULL DEFAULT 'open',
    exit_date TEXT, exit_price REAL, return_pct REAL, pnl REAL, exit_reason TEXT,
    mode TEXT NOT NULL DEFAULT 'paper'
);
CREATE TABLE IF NOT EXISTS iv_history (
    ticker TEXT NOT NULL, as_of TEXT NOT NULL, atm_iv REAL NOT NULL,
    PRIMARY KEY (ticker, as_of)
);
CREATE TABLE IF NOT EXISTS daily_equity (
    as_of TEXT PRIMARY KEY, equity REAL NOT NULL, open_equity REAL NOT NULL
);
