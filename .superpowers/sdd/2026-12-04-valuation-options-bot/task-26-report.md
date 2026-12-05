# Task 26 report: daily summary

Implemented `valbot/reporting/daily.py::write_daily_summary(as_of, store, settings, calib, out_dir) -> Path`, writing `<out_dir>/YYYY-MM-DD.md` (date from as_of). Sections: header (PAPER/LIVE, gate status, "GATE OVERRIDDEN (--force)" when any run for as_of has forced), account and risk usage, new trades (model table, consensus line, analyst check, expiry reason, strike reason verbatim plus all candidate EVs), exits and rolls, open positions, top 10 skipped gate-passers (ranked by margin of safety). Empty sections print "none".

Notes
- `runs.forced` and `start_run(forced=...)` already existed; no schema change.
- `kill_switch_active` takes `data_dir`, not settings; called with `Path(settings.paths.data_dir)`.
- open_equity is read via `store.conn` from `daily_equity` (no accessor exists); no store API added.
- Open-position spot/mid/consensus/DTE come from today's decision row details (hold/roll/sell); "n/a" if none. Progress = (spot-entry_spot)/(consensus-entry_spot).
- Analyst check is only stored as a reason string in decision details["analyst"]; shown as-is.

## TDD
RED: `.venv/bin/pytest tests/reporting -q` -> `ModuleNotFoundError: No module named 'valbot.reporting'` (collection error, expected: module not yet created).
GREEN: `3 passed in 5.76s` (test_summary_sections_and_reasons, test_force_override_shown, test_empty_store_degrades).
Full suite: `375 passed, 2 deselected in 10.34s`.

Files: valbot/reporting/__init__.py, valbot/reporting/daily.py, tests/reporting/__init__.py, tests/reporting/test_daily.py.
Concerns: none material; ruff not installed so no lint run.
