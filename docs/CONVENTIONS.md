# Changing the code

What to keep to when you change something. [README.md](README.md) says which module does what.

## Rules of the code

1. A bond-month is identified by (`cusip`, `date`). Every join states its expected cardinality and
   logs the rows before, after and unmatched. An unexplained row change raises an error.
2. Months are calendar months. Never use "the previous row": use an explicit month index.
3. Units: returns and spreads are decimals, per month and per year respectively. `fce_val` is in
   thousand dollars and `sze` in million dollars. Names carry units when they differ.
4. Every input states when it was known. Use only registered inputs.
5. No setting is chosen by looking at a return.
6. All randomness has a seed from `config/study.toml`. Never use Python's `hash()` for a seed: it
   changes between runs.
7. Public sources only. Every name, number and piece of code here comes from a cited public source
   or was written for this study.
8. A fixed bug gets a test that fails without the fix.

The rules of the study itself (periods, the decision rule, the inputs) are in
[PROTOCOL.md](PROTOCOL.md). Changing one of them after results are seen changes what a result means.

## The holdout lock

No holdout returns are read before the holdout is opened. The loaders block them; do not get around
them.

- Every public function but two hides holdout returns until the holdout is opened. One is
  `published_signal_returns` in `src/cvml/data/calendar.py`. It returns bond returns of the whole
  period and, beside them, only the publisher's own value signals and spread and two market values
  of each bond (`sze`, `mcap_e`), to check the data against the publisher's factor returns. Only
  `evaluate/reconcile.py` may call it, which a test enforces. The other is `rebuild` of that module:
  it returns summaries over the whole period, **the holdout included**, and no monthly value.
  `results/reconciliation.csv` therefore shows mean factor returns of 2002-09 to 2025-11.
- A test also scans `src/` and `scripts/` for names that lead to the raw files. The scan stops
  accidents, not intent. It does not see a name built from pieces, a module under a second name
  (`d = daily; d._read_days`), a file reader it does not list, or code outside those two folders.
  Whoever reviews a change checks that it opens no data file outside the data modules.
- The lock itself opens for whoever writes `results/HOLDOUT_OPENED.json`.

## Checks

```sh
uv sync
uv run ruff format --check .
uv run ruff check .
uv run mypy src
uv run pytest
```

The neural net needs PyTorch, installed on Linux only: `uv sync --extra gpu`. The tests in
`tests/realdata/` need the public files and skip without them. [tests/README.md](../tests/README.md)
says what the numbers in test names mean.

Changes to the data path or to a model should also run on the real data on the compute machine
([BOX.md](BOX.md)), with the output kept.

Settings live in `config/study.toml` and are read with `cvml.config.load_config()`.
