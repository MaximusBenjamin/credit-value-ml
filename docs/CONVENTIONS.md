# Conventions

Rules for everyone who builds or tests this project. Read them before your task.

1. Read the plan and your task first. Stay inside the task. If the plan is wrong or a check cannot
   pass, **stop and report**. Do not work around it.
2. A bond-month is identified by (`cusip`, `date`). Every join states its expected cardinality and
   logs the rows before, after and unmatched. An unexplained row change raises an error.
3. Months are calendar months. Never use "the previous row": use an explicit month index.
4. Units: returns and spreads are decimals, per month and per year respectively. `fce_val` is in
   thousand dollars and `sze` in million dollars. Names carry units when they differ.
5. Every input states when it was known. Use only registered inputs.
6. No holdout returns before the holdout is opened. The loader blocks them; do not bypass it.
   The lock is in the code: every public function but one hides holdout returns until the holdout is
   opened. The exception is `published_signal_returns` in `src/cvml/data/calendar.py`. It returns
   bond returns of the whole period and, beside them, only the publisher's own value signals and
   spread and two market values of each bond (`sze`, `mcap_e`), to check the data against the
   publisher's factor returns. Only `evaluate/reconcile.py` may call it, which a test enforces.
   `results/reconciliation.csv` therefore shows mean factor returns of 2002-09 to 2025-11, holdout
   included.
   A test also scans `src/` and `scripts/` for names that lead to the raw files. The scan stops
   accidents, not intent. It does not see a name built from pieces, a module under a second name
   (`d = daily; d._read_days`), a file reader it does not list, or code outside those two folders.
   Whoever reviews a change checks that it opens no data file outside the data modules.
7. No setting is chosen by looking at a return.
8. All randomness has a seed from `config/study.toml`. Never use Python's `hash()` for a seed: it
   changes between runs.
9. Public sources only. Every name, number and piece of code here comes from a cited public source
   or was written for this study. Nothing else goes into files, commit messages or branch names.
10. Done means: format, lint, types and tests pass; then the real thing ran on the compute machine
    with saved output; property tests exist where the task touches ordering, joins or resuming.
    After the last commit, write `test-results.md` beside your task description: `head:` with the
    full commit id, `result: pass`, `fail` or `untested` (with a `reason:` line), then the commands
    and their real output.
11. A fixed bug gets a test that fails without the fix.
12. Testers run every case, report raw output per case, and never fix code or weaken a test.

## Checks

```sh
uv sync
uv run ruff format --check .
uv run ruff check .
uv run mypy src
uv run pytest
```

A test that covers a numbered test case carries the number in its name, for example
`test_C07_gap_is_not_bridged`.

The neural net needs PyTorch, installed on Linux only: `uv sync --extra gpu`.

Settings live in `config/study.toml` and are read with `cvml.config.load_config()`.
