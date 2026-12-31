# How the code is put together

This page says which module does what and in which order a result is made. Also here:

| Page | Says |
|---|---|
| [PAPER.md](PAPER.md) | the paper |
| [PROTOCOL.md](PROTOCOL.md) | the rules of the study and when each was fixed |
| [DATA.md](DATA.md) | the sources, files and columns |
| [TABLES.md](TABLES.md) | every result file, column by column |
| [DEV_RESULTS.md](DEV_RESULTS.md) | what the development results support |
| [BOX.md](BOX.md) | running jobs on the compute machine |
| [CONVENTIONS.md](CONVENTIONS.md) | what to keep to when changing the code |
| [COMMITS.md](COMMITS.md) | the commit ids written inside records, translated |
| [PAPER.template.md](PAPER.template.md), [README_RESULT.template.md](README_RESULT.template.md), [paper_constants.csv](paper_constants.csv) | what `scripts/fill_numbers.py` fills the paper and the README from |

Each module says more about itself at its top. To see the path run on made-up data, in one process
and without a download: `uv run python -m cvml.demo`.

A **month** in the code is `year * 12 + month`. A signal is made in its **formation month** and the
return it is judged on comes in the month after.

## Which module does what

All paths are below `src/cvml/`.

### From the raw files to the inputs

| Module | Does |
|---|---|
| `data/manifest.py` | downloads the pinned raw files and checks their hashes |
| `data/panel.py` | the monthly bond table, with who is eligible and why not |
| `data/calendar.py` | next month's return, and the lock on the holdout |
| `data/equity.py` | the issuer's stock and account signals, as known a month earlier |
| `data/daily.py` | trading costs, the spread at both ends of each return, later prices |
| `features/registry.py` | the approved inputs, when each was known, and what is banned |
| `features/build.py` | the input table, for the tree model and for the linear models and nets |

### Models

| Module | Does |
|---|---|
| `models/protocol.py` | which rows train a model and which it scores |
| `models/linear.py` | L0 (classic least squares) and L1 (ridge with splines) |
| `models/xgb.py` | M1, gradient-boosted trees |
| `models/mlp.py` | M2, a small neural net (needs PyTorch) |
| `models/ordinal.py` | predicting the spread quintile instead of the spread |
| `models/common.py` | the target, the seeds, the retuning calendar and one way to fit |
| `models/tune.py` | choosing a model's settings at one retuning date |

### From a signal to evidence

| Module | Does |
|---|---|
| `portfolio/neutralise.py` | makes a signal neutral to duration-times-spread |
| `portfolio/sorts.py` | the one path from a signal to monthly long-short returns |
| `portfolio/costs.py` | turnover and trading costs |
| `portfolio/longonly.py` | a long-only portfolio held close to a benchmark |
| `evaluate/stats.py` | how uncertain the average of a monthly series is |
| `evaluate/compare.py` | the Sharpe gap at equal risk, and the verdict by rule |
| `evaluate/decompose.py` | splits a return into carry, spread change, defaults and the rest |
| `evaluate/reconcile.py` | rebuilds the publisher's value factors, as a check of data and timing |
| `evaluate/main_result.py` | the main tables: every model, and XGBoost against ridge |
| `evaluate/after_the_fact.py` | checks of a result chosen after it was seen |
| `evaluate/decompose_report.py` | how much of each model's return is carry |
| `evaluate/risk_control.py` | duration-times-spread against duration plus spread |
| `evaluate/missing.py` | what dropping bonds with missing accounts does |
| `evaluate/attrition.py` | what leaving out bonds that vanish does |
| `evaluate/classification.py` | spread quintile against exact spread |
| `evaluate/adapting.py` | whether retuning, or a longer window, helps |
| `evaluate/secondary.py` | the correction over the tests of the secondary questions |
| `figures.py` | the five figures of the paper, from the result tables |

### Running and testing

| Module | Does |
|---|---|
| `run_signals.py` | the long run: tunes L1, M1 and M2 and makes the signals |
| `run_variants.py` | the variant models, the repeated tunings and the swaps of settings |
| `checkpoint.py` | marks a finished unit of work, so that an unfinished one is never read |
| `supervise.py` | runs a long job as workers and judges it by those marks |
| `synthetic.py` | an artificial panel with known answers |
| `demo.py` | the small example on that panel |
| `config.py` | reads every date, threshold and seed from `config/study.toml` |

Tests are in `tests/`; those in `tests/realdata/` need the public files.

## In which order a result is made

The full study runs on the compute machine, each step as a job of `scripts/box` (see
[BOX.md](BOX.md)). A step reads the listings (`signals.json`, `variants.json`) and tables of earlier
steps from `results/` of the commit it runs, so fetch and commit them before the next one.

| Step | Command | Needs | Writes |
|---|---|---|---|
| 1. Get the data | `python -m cvml.data.manifest fetch` | L | the raw files |
| 2. Check the data | `python -m cvml.evaluate.reconcile` | L | `results/reconciliation.csv` |
| | `python -m cvml.data.equity` | L, C | `results/equity_coverage.csv` |
| | `python -m cvml.data.daily` | L, C | `results/cost_summary.csv` |
| 3. Tune and make signals | `python -m cvml.run_signals` | G, C, O | `results/dev/signals.json`, `fit.csv` |
| 4. Variants | `python -m cvml.run_variants` | G, C, O | `results/dev/variants.json`, `fit_variants.csv` |
| 5. Main result | `python -m cvml.evaluate.main_result` | S, C, O | `main.csv`, `comparison.csv`, `monthly_long_short.csv` |
| | `python -m cvml.evaluate.after_the_fact` | L | `after_the_fact.csv`, from `monthly_long_short.csv` alone |
| 6. Secondary questions | `python -m cvml.evaluate.decompose_report` | S, C, O | `decomposition*.csv` |
| | `python -m cvml.evaluate.risk_control` | S, C, O | `risk_control.csv` |
| | `python -m cvml.evaluate.missing` | S, C, O | `missing.csv` |
| | `python -m cvml.evaluate.attrition` | S, C, O | `attrition.csv` |
| | `python -m cvml.portfolio.longonly` | S, C, O | `longonly.csv` |
| | `python -m cvml.evaluate.adapting` | S, C, O | `adapting.csv`, `chosen_settings.csv` |
| | `python -m cvml.evaluate.classification` | S, C, O | `classification.csv` |
| 7. Last | `python -m cvml.evaluate.secondary` | L | `secondary_tests.csv` |
| 8. Figures | `python -m cvml.figures` | L | `results/figures/*.svg` |

What "Needs" means:

- **L**: runs on a laptop. The checks of step 2 need the raw files; `after_the_fact`,
  `secondary` and `figures` need only result tables.
- **C**: `CVML_COMMIT`, the full commit id of the code. A job of `scripts/box` sets it; elsewhere,
  `CVML_COMMIT=$(git rev-parse HEAD)`.
- **O**: `CVML_OUT`, the job folder, laid out as `out/<name>/<commit12>`. A job sets it.
- **G**: an NVIDIA GPU, in a box job started with `--gpu --heavy`.
- **S**: the saved signals of steps 3 and 4, which are not in this repository.

The commands of steps 6 and 7 run in **one** job, after the
tables of step 5 are committed: they add notes to the main comparison and read each other's tables.

The steps above make the development period, 2008 to 2018. The holdout runs the same code with
`--period holdout`, which is refused until `results/HOLDOUT_OPENED.json` records the opening. The
lock stops accidents, not intent: it opens for whoever writes that file.

`scripts/fill_numbers.py` fills in the numbers of the paper from the result tables and
`results/checks.csv`.
