# The result tables

Every file in `results/`: the command that makes it, its columns with their units, what an empty
cell means, and the commit whose code made it.

**What you need to make them again.** The saved signals, tuning trials and model inputs of the long
runs take several GB and are not in this repository. Without them the tables can only be made again
after the long run ([README.md](README.md) gives the order). The commit ids written inside records
are translated in [COMMITS.md](COMMITS.md).

## Common to the tables

- `universe` is `ig` (investment grade) or `hy` (high yield).
- `month` is a month index, `year * 12 + month`, unless it is written `YYYY-MM`. The files say for
  each table whether it is the formation month (the signal) or the return month (one later).
- Returns are over duration-matched Treasuries and are decimals: 0.01 is 1%.
- **Models.** `l0` classic least squares, `l1` ridge with splines, `m1` XGBoost, `m2` a small neural
  net. The other names are variants of `m1`, `l1` or `m2`, listed in
  [run_variants.py](../src/cvml/run_variants.py). `val_ipr_dts` and `val_hz_dts` are the
  publisher's value signals.
- `difference`, `ci_low`, `ci_high`, `standard_error`, `t_stat` and `p_value` belong to a test of a
  gap. The interval is at 95% and the p-value two-sided.

Three tables split a result into the same parts (`carry`, `spread_change`, `default_missing`,
`unexplained` and `costs`, the last zero or negative in one portfolio), in **different units**:

| Table | The parts are | and add up to |
|---|---|---|
| `main.csv` | parts of the yearly net Sharpe ratio | `sharpe` |
| `comparison.csv` | parts of the gap in yearly net Sharpe ratio | `difference` |
| `decomposition.csv` | mean return per year | `total` |

## Checks of the data

### `results/reconciliation.csv`

`python -m cvml.evaluate.reconcile`. Code of `ddeb217`. The publisher's value factors rebuilt from
the bond panel, and four deliberate mistakes beside them. **It covers 2002-09 to 2025-11, holdout
months included,** as summaries only.

| Column | Meaning |
|---|---|
| `signal` | `val_hz`, `val_ipr` (the publisher's value signals) or `cs` (the spread) |
| `return_type` | `exc` over the risk-free rate, `dur` over Treasuries |
| `variant` | `as_published`, or the mistake: `same_month`, `one_month_late`, `equal_weights`, `signal_day_weight` |
| `months`, `first_month`, `last_month` | months compared, and the first and last (`YYYY-MM`, the return month) |
| `correlation` | of our monthly returns with the publisher's |
| `mean_ours`, `mean_published`, `mean_gap` | mean return per month, and ours minus theirs |
| `max_difference` | largest absolute difference of any month |
| `correlation_ok`, `gap_ok`, `difference_ok` | whether each limit is met |
| `passes` | the month count and all three limits are met; a mistake should not pass |

### `results/equity_coverage.csv`

`python -m cvml.data.equity`. Code of `ea8ec65`. How many bond-months carry each stock signal.
Every row of the panel counts, eligible or not.

| Column | Meaning |
|---|---|
| `universe`, `financial`, `year` | the group; `financial` is industry 16 |
| `rows`, `with_permno`, `with_stock_row` | bond-months; of those, with a stock identifier; with a stock row |
| `RealizedVol`, `IdioVol3F`, `Beta`, `High52`, `MaxRet`, `Mom12m`, `DolVol` | bond-months that have the equity signal |
| `BMdec`, `BookLeverage`, `RoE`, `AssetGrowth`, `GP`, `NOA`, `ShareIss1Y`, `NetDebtFinance`, `Accruals` | bond-months that have the account signal |

### `results/cost_summary.csv`

`python -m cvml.data.daily`. Code of `a63aec7`. Trading costs and the coverage of spreads by year,
over all bonds.

| Column | Meaning |
|---|---|
| `year` | calendar year |
| `bond_days`, `dealer_spread_bp` | bond-days with a dealer bid and ask, and their median full bid-ask spread in basis points |
| `bond_months` | rows of the monthly panel |
| `share_own`, `share_cell`, `share_month_universe_maturity`, `share_month_universe` | share of bond-months (0 to 1) whose cost came from the bond's own spread, or from the median of an ever wider group of bonds |
| `half_spread_ig_bp`, `half_spread_hy_bp` | median half-spread charged, basis points |
| `found_both`, `share_spread_both_ends` | bond-months with a credit spread at both ends of the return, as a count and a share |

### `results/checks.csv`

Copied from the output of tests. These are numbers that no result table holds, or that follow from
one by a short calculation;
`scripts/fill_numbers.py` reads them, and the result tables, to fill in the numbers of the paper.
The `c45_` and `long_only_` rows are of the code of `7708681`, the `replaced_share_` and `fit_r2_`
rows follow from the committed tables, the others are of `4966e22`.

| Column | Meaning |
|---|---|
| `name` | the names with `hy_bonds` in them: fewest (`min`) and most (`max`) HY bonds in a month of the made-up panel that the neural net is judged on, and (`four_times`) of one with four times the issuers. `long_only_forced_sales_ig`, `_hy`: mean share of the long-only portfolio a month that has to be sold, sorting on the published spread. `regime_`: counts of the time lines of `regime_check.csv`, per universe. In the still world: the retuned settings fit significantly better (`still_fit_helps`) or significantly worse (`still_fit_worse`) than the fixed ones, and the interval of the own-date advantage lies above 0 (`still_own_date_above`); the last also in the changing world (`changed_own_date_above`). `default_events`, `default_events_not_reached`: defaults in the whole bond file, 2002 to 2025, and those that no month-to-month return reaches. `replaced_share_`: share of the long-short portfolio that is replaced in a month, 2008 to 2018, half of `turnover` in `results/dev/main.csv`. `fit_r2_`: average over the months of `r2` in `results/dev/fit.csv`, protocol b |
| `value` | a count, or a share from 0 to 1 |
| `made_by` | the test that prints or asserts the number |

## Runs on made-up data

### `results/regime_check.csv`

`CVML_REGIME=1 pytest tests/test_regime.py` computes the time lines; the table holds the numbers
of the saved results, digit for digit. Code of `4c61b1a`. No real bond enters. One row per time
line and universe.

| Column | Meaning |
|---|---|
| `world`, `seed` | `still` (the truth is the same at every date) or `changing` (it changes at the 13th retuning date), and the number of the time line |
| `system` | where the line was computed, `macos` or `linux` |
| `universe` | `ig` or `hy` |
| `bonds_a_month_mean`, `bonds_a_month_lowest`, `bonds_a_month_highest` | eligible bonds a month: the mean, and the lowest and highest half-year |
| `fit_gap`, `p_value` | monthly squared error of the fixed settings minus that of the retuned ones, and its two-sided p-value; positive: retuning fits better |
| `fit_gap_after` | the same gap over the months from the date of the change on, in both worlds |
| `advantage`, `ci_low`, `ci_high` | own-date advantage in squared error, and its 95% interval |

## The records of the long runs

`results/dev/signals.json` (from `python -m cvml.run_signals`, code of `40bfc60`) and
`results/dev/variants.json` (from `python -m cvml.run_variants`, code of `aeb4172`) say where the
saved units are and what they were made from. Later commands read them.

| Key | Meaning |
|---|---|
| `period` | `development` or `holdout` |
| `stages` | for each stage: `root`, its folder on the computing machine, relative to the folder `out/` of the project there (`<name of the job>/<commit12>/run/<stage>`), and `key`: the `commit`, the `settings_hash`, the `input_hash` and the `folds_digest` the units were made with |
| `signals` | the stage that holds the signals of each arm and protocol, such as `m1/b` |
| `trials` | the stage that holds the tuning trials of each arm |

### `results/dev/fit.csv` and `results/dev/fit_variants.csv`

The same two commands, with the same commits. How well each arm explains the spread, month by month.
No return enters.

| Column | Meaning |
|---|---|
| `arm`, `protocol`, `universe` | the model; `a` or `b` (`month` for `l0`); `ig` or `hy` |
| `month` | formation month, as a month index |
| `rows` | bonds scored |
| `r2` | share of the variation of the target that the prediction explains; can be below 0 |
| `mse` | mean squared error of the target, the log spread minus its mean of the month and universe |

Empty `r2` and `mse`: the two arms that predict spread quintiles predict no number to compare.

## The holdout

### `results/HOLDOUT_OPENED.json`

The record of the one opening of the holdout, committed before the first holdout run. While
it is there and its `settings_hash` fits, the lock on the holdout is open.

| Key | Meaning |
|---|---|
| `commit` | the commit whose code and settings the holdout was opened for |
| `opened_at` | the time, with its offset from UTC |
| `approved_by` | name of the author, who approved the opening |
| `settings_hash` | SHA-256 of `config/study.toml` |

### `results/holdout/`

The tables of return months 2019-01 to 2025-11, 83 months, made by the same commands with
`--period holdout` and the code of `3eff66b`. Each has the columns of the file of the same name in
`results/dev/`, described below: `adapting.csv`, `attrition.csv`, `chosen_settings.csv`,
`classification.csv`, `comparison.csv`, `decomposition.csv`, `decomposition_limits.csv`,
`decomposition_third.csv`, `fit.csv`, `fit_variants.csv`, `longonly.csv`, `main.csv`,
`missing.csv`, `monthly_long_short.csv`, `risk_control.csv`, `secondary_tests.csv`, and the records
`signals.json` and `variants.json`. `after_the_fact.csv` is there too; it was added after the
holdout was read and is described with its namesake below. The signals were made at `30847ca` and the variants at
`4cdcfd9`, commits that add only the record and result files.

What differs from the development tables:

- **`comparison.csv`: the gap and its p-value are those of the holdout months, but
  `p_value_holm`, the verdict and the conditions are those of the whole rule.** So `p_value_holm`
  is the corrected p-value of **2008 to 2018.** The corrected p-value of the holdout gap is
  `adjusted_p_value` in `results/holdout/attrition.csv`, in the rows with `variant` `main`.
- `comparison.csv`: `non_callable` in HY has a portfolio in 60 of the 83 months, so it has counts
  and no numbers. `note_large_move` is always empty, as the third condition is one of the
  development period.
- No repeated tunings and no swaps of settings were run. So `chosen_settings.csv` has the runs
  `retuned` and `fixed` only, and `adapting.csv` only `fit_gap`, `sharpe_gap` and `edge_share`,
  over all months.
- `adapting.csv`: `edge_share` counts 16 tuning dates, from 2018-01 to 2025-07; the two of 2018 are
  also among the 24 of the development table.
- `variants.json` and `adapting.csv`: the settings chosen once, `m1-fixed`, are those of the
  development run.
- `decomposition.csv` has the window `2020` where the development table has `2008-09`.

## Figures

### `results/figures/`

`python -m cvml.figures`, from the tables of `results/dev/` and `results/holdout/`. The same
tables give the same bytes. The figures have no columns; the table behind each is named here.

| File | Shows | Drawn from |
|---|---|---|
| `cumulative.svg` | cumulative net return of L1 and M1 at equal risk | `monthly_long_short.csv`, `main.csv` |
| `gaps.svg` | the primary gap and its repeats, with 95% intervals | `comparison.csv` |
| `sharpe_parts.svg` | the net Sharpe ratio of each model, split into parts | `main.csv` |
| `depth.svg` | the chosen tree depth over time, above the median spread | `chosen_settings.csv` |
| `parts_by_period.svg` | the parts of the yearly return by window | `decomposition.csv` |

## The main result

`python -m cvml.evaluate.main_result` makes the next three. Their numbers were first made with the
code of `aeb4172` (`comparison.csv` with that of `91427fc`, which added the failed conditions) and
made again, the same, at `3eff66b`.

### `results/dev/main.csv`

One row for each portfolio. All returns, volatilities and Sharpe ratios are **per year**.

| Column | Meaning |
|---|---|
| `universe`, `bonds`, `model` | `bonds` is the set ranked: `all`, or `published`, the bonds that also have the publisher's signals |
| `bond_months`, `keys_sha256` | size and digest of that set |
| `unscored_bond_months` | eligible bond-months that no model scores |
| `n_months` | return months with a portfolio |
| `gross_return`, `net_return_0.5x`, `net_return_1x`, `net_return_2x` | mean return before costs, and after half, once and twice the measured costs |
| `volatility` | of the net return |
| `sharpe`, `sharpe_adjusted`, `sharpe_ci_low`, `sharpe_ci_high` | net Sharpe ratio; adjusted for autocorrelation; interval of `sharpe` |
| `newey_west_t` | t-statistic of the mean net return, for comparison with the literature |
| `turnover` | mean one-way turnover **per month**, both legs together, each of size 1: replacing everything gives 2, so half of it is the share that is replaced |
| `break_even_cost` | multiple of the measured costs at which the mean net return is 0 |
| `leverage_for_target_volatility` | size of each leg, for a capital of 1, at which the portfolio has 5% volatility a year |
| `long_minus_universe`, `short_minus_universe` | mean return of a leg less that of all eligible bonds, before costs |
| `not_bought`, `without_return` | bond-months ranked but without a market value; held but without a return |
| `carry`, `spread_change`, `default_missing`, `unexplained`, `costs` | parts of `sharpe`, see above |

Empty cells: a portfolio that lacks a month of the period has counts and no numbers.

### `results/dev/comparison.csv`

One row for each gap: the Sharpe ratio of `arm` minus that of `against`.

| Column | Meaning |
|---|---|
| `universe`, `arm`, `against` | the two portfolios |
| `setting` | `main`; `next_month` (return from a price of the next month); `equal_weights`; `non_callable`; `same_rating_flag` |
| `bonds`, `bond_months`, `keys_sha256` | the set of bond-months, as in `main.csv` |
| `ranked_bond_months`, `n_months` | bond-months ranked in this setting; return months |
| `sharpe_arm`, `sharpe_against`, `difference`, `standard_error`, `ci_low`, `ci_high` | yearly net Sharpe ratios and their gap |
| `t_stat`, `p_value` | of the gap; not corrected for testing two universes |
| `smallest_detectable_edge` | smallest true gap the sample would find with 80% power, per year |
| `raw_return_gap_not_at_equal_risk` | gap in mean return **per year**, not in Sharpe ratio |
| `carry`, `spread_change`, `default_missing`, `unexplained`, `costs` | parts of `difference`, see above |
| `intercept`, `intercept_ci_low`, `intercept_ci_high` | what is left of the gap after the credit market and a carry factor, per year |
| `market_exposure`, `carry_exposure` | exposure of the gap at equal risk to those two factors |
| `trailing_months`, `trailing_difference`, `trailing_ci_low`, `trailing_ci_high` | the gap with each month scaled by the volatility of the 36 months before, and the months it has |
| `verdict` | by the rule of [PROTOCOL.md](PROTOCOL.md); `pending holdout` until it is opened |
| `p_value_holm` | `p_value` corrected over the two universes |
| `significant_gap`, `profitable_after_costs`, `not_just_carry`, `not_just_exposure`, `positive_in_holdout`, `positive_next_month` | the six conditions, `true` or `false` |
| `failed_conditions` | the conditions that do not hold |
| `verdict_whatever_the_holdout` | the verdict, if the holdout can not change it |
| `note_large_move` | from `decompose_report`: the third condition depends on where very large spread moves are counted |
| `note_vanished_bonds` | from `attrition`: filling in the returns of bonds that vanish changes the sign or significance |

Empty cells:

- The verdict and condition columns are filled only in the row of the primary comparison (`m1`
  against `l1`, `setting` `main`, `bonds` `all`).
- The parts, intercept, exposures and trailing columns are filled only where `setting` is `main`.
- `positive_in_holdout` is empty until the holdout is opened.
- **The two `note_` columns are added by the later commands, and empty means there is nothing to
  note.**
- `smallest_detectable_edge`: the sample can not promise that power for any gap.

### `results/dev/monthly_long_short.csv`

The monthly returns behind `main.csv`, all decimals **per month**.

| Column | Meaning |
|---|---|
| `universe`, `bonds`, `model` | the portfolio |
| `month` | return month, `YYYY-MM` |
| `long`, `short`, `gross` | return of the two legs, and long minus short, before costs |
| `cost`, `turnover` | trading cost and one-way turnover of the month, both legs together, replacing everything gives 2 |
| `ret` | `gross` less `cost` |
| `ret_bgn` | the same with the return from a price of the next month |

### `results/dev/after_the_fact.csv` and `results/holdout/after_the_fact.csv`

`python -m cvml.evaluate.after_the_fact` (with `--period holdout` for the second), from
`monthly_long_short.csv` alone. The first is of the code of `91427fc`.
**These checks were chosen after the result was seen. They decide nothing and no p-value is
corrected for the number of rows.** Those of the holdout were added on 31 December 2026, after the
holdout was read.

| Column | Meaning |
|---|---|
| `universe`, `arm`, `against` | the pair |
| `check` | `after_costs`, `before_costs`, `without_two_months` (left out: 2008-12 and 2009-03; in the holdout 2020-05 and 2025-09), `from_2010` (not in the holdout) |
| `n_months` | months used |
| `sharpe_arm`, `sharpe_against`, `difference`, `p_value`, `ci_low`, `ci_high` | yearly Sharpe ratios and their gap |
| `return_gap`, `return_gap_p_value` | gap in mean return per year, not at equal risk, and its p-value |
| `summed_return_gap` | plain sum of the monthly return gaps |

Empty cells: without two months the series has holes, so there is no test.

## The secondary questions

All of these were made with the code of `5af1858`, from the signals of the two long runs.
`missing.csv` was made again, the same, at `3eff66b`.

### `results/dev/decomposition.csv`

`python -m cvml.evaluate.decompose_report`, which makes the next two as well.

| Column | Meaning |
|---|---|
| `universe`, `arm` | the portfolio |
| `period` | `all`, `2008-09`, `2020` (holdout only) or `other` |
| `n_months` | months in the window |
| `carry`, `spread_change`, `default_missing`, `unexplained`, `costs`, `total` | mean return **per year**; the first five add up to `total` |
| `carry_ci_low`, `carry_ci_high`, `spread_change_ci_low`, `spread_change_ci_high`, `default_missing_ci_low`, `default_missing_ci_high`, `unexplained_ci_low`, `unexplained_ci_high`, `costs_ci_low`, `costs_ci_high`, `total_ci_low`, `total_ci_high` | their intervals |
| `carry_share`, `spread_change_share`, `default_missing_share`, `unexplained_share`, `costs_share` | each part over `total` |

Empty cells: a window under 24 months has no interval; a share is given only where the interval of
`total` excludes zero.

### `results/dev/decomposition_third.csv`

Why returns are in `default_missing`, by year.

| Column | Meaning |
|---|---|
| `universe`, `arm`, `year` | the portfolio and the year of the return |
| `reason` | `default`, `missing_spread` or `large_move` |
| `bond_months`, `held_bond_months` | held bond-months with that reason, and all held |
| `weight_share` | that reason's share of the absolute weight held in the year |

### `results/dev/decomposition_limits.csv`

The split at three limits for a very large spread move (0.3, 0.5, 1.0).

| Column | Meaning |
|---|---|
| `universe`, `limit`, `arm`, `against` | `against` empty: one portfolio; else the gap `arm` minus `against` |
| `carry`, `spread_change`, `default_missing`, `unexplained`, `costs`, `total` | parts of the yearly net Sharpe ratio |
| `condition_3` | whether the third condition holds at this limit; empty unless the row is a gap |

### `results/dev/longonly.csv`

`python -m cvml.portfolio.longonly`. A long-only portfolio held close to a benchmark.

| Column | Meaning |
|---|---|
| `arm`, `universe`, `months` | the signal (`no-signal`: none) and its months |
| `active_return`, `tracking_error`, `information_ratio` | net return over the benchmark, its volatility and their ratio, per year |
| `turnover`, `active_share` | mean one-way turnover a month; mean distance from the benchmark weights |
| `cost` | trading cost per year |
| `relaxed_months` | months in which the turnover limit had to be raised |
| `carry`, `spread_change`, `default_missing`, `unexplained` | parts of the return over the benchmark before costs, per year |
| `ir_gap`, `standard_error`, `t_stat`, `p_value`, `ci_low`, `ci_high`, `smallest_detectable_edge` | information ratio minus that of `l1`, and its test |

Empty cells: the test columns are filled only for the arms that are compared with `l1`.

### `results/dev/risk_control.csv`

`python -m cvml.evaluate.risk_control`. Three tables in one file, told apart by `table`. A column
that the table does not use is empty.

| Column | In table | Meaning |
|---|---|---|
| `table` | all | `volatility_forecasts`, `dts_elasticity` or `exposures` |
| `universe` | all | `ig` or `hy` |
| `predictor`, `year`, `rmse` | `volatility_forecasts` | `dts` or `duration_plus_spread`; year forecast (empty: all years); error of the forecast monthly volatility |
| `cells` | `volatility_forecasts`, `dts_elasticity` | groups of bonds that enter |
| `elasticity` | `dts_elasticity` | slope of log volatility on log duration-times-spread |
| `ci_low`, `ci_high` | `dts_elasticity`, `exposures` | interval |
| `arm`, `scheme`, `measure`, `value`, `months` | `exposures` | model, way the signal is made neutral, what is measured (`dts_net`, `dts_abs`, `duration_net`, `duration_abs` in years, `market_beta`, `sharpe_net` per year), its value and the months |

### `results/dev/missing.csv`

`python -m cvml.evaluate.missing`. What dropping bonds with missing accounts does.

| Column | Meaning |
|---|---|
| `model` | trained on `all` rows, `complete` rows only, or without the account inputs (`noaccounts`) |
| `evaluated_on` | `all_rows` or `complete_rows` |
| `industry`, `universe` | `all`, `financial` or `other`; `ig` or `hy` |
| `bond_months`, `bond_months_lost` | bond-months scored, and fewer than `all` on all rows |
| `n_months` | months with a portfolio |
| `sharpe_m1`, `sharpe_l1`, `difference`, `ci_low`, `ci_high` | yearly net Sharpe ratios of XGBoost and ridge and their gap |

Empty cells: a small group can lack a portfolio in some month; it then has counts and no numbers.

### `results/dev/attrition.csv`

`python -m cvml.evaluate.attrition`. What leaving out bonds that vanish does. Two tables, told
apart by `table`; a column that the table does not use is empty.

| Column | In table | Meaning |
|---|---|---|
| `table` | all | `comparison` or `counts` |
| `universe` | all | `ig` or `hy` |
| `variant` | `comparison` | `main`, `next_price` (their returns filled from the next price) or `never_back` (and an assumed loss for bonds never priced again) |
| `returns_m1`, `returns_l1` | `comparison` | bond-month returns the two portfolios use |
| `n_months`, `sharpe_m1`, `sharpe_l1`, `difference`, `ci_low`, `ci_high`, `p_value`, `adjusted_p_value` | `comparison` | yearly Sharpe ratios, gap, and the p-value after Holm over the universes |
| `sign_changed`, `significance_changed` | `comparison` | against `main` |
| `rows`, `kind` | `counts` | `vanished` (by what became of the bond) or `after_default` (the month after a default) |
| `bond_months`, `median_spread` | `counts` | count, and the median spread as a decimal per year; empty where it is hidden by the holdout lock |

### `results/dev/adapting.csv`

`python -m cvml.evaluate.adapting`, which makes `chosen_settings.csv` too. Does retuning, or a
longer training window, help?

| Column | Meaning |
|---|---|
| `universe`, `measure`, `of` | what is measured, and of which arm, pair or setting |
| `period` | `all`, or the years `2008-09`, `2010-14`, `2015-18` |
| `value`, `ci_low`, `ci_high`, `p_value` | see the measures below |
| `n` | months or retuning dates behind the value |

| `measure` | `value` is |
|---|---|
| `fit_gap` | monthly squared error of the variant minus that of `m1`; positive: `m1` fits better |
| `sharpe_gap` | gap in yearly net Sharpe ratio of the pair |
| `own_date_advantage` | how much better a date's own settings score than those of other dates, in squared error |
| `regime_word_allowed` | 1 if the interval above lies above zero. **This is the first of two rules** for saying "market regime"; the second, a significantly better fit, is in [PROTOCOL.md](PROTOCOL.md) |
| `mean_loss` | squared error averaged over the dates: retuned, fixed, and the best single setting in hindsight |
| `noise_share` | share of a setting's movement over time that is more than noise of the search |
| `edge_share` | share of dates whose chosen setting sits on an end of its range |

Empty cells: a measure without a test has no interval or p-value.

### `results/dev/chosen_settings.csv`

| Column | Meaning |
|---|---|
| `universe`, `date`, `run` | the retuning date (`YYYY-MM`); `retuned`, `repeat-1`, `repeat-2` or `fixed` |
| `loss` | mean squared error of the chosen setting on the months it was chosen on |
| `depth`, `learning_rate`, `trees`, `row_share`, `column_share`, `min_child_weight`, `l2` | the XGBoost settings |
| `on_edge` | settings that sit on an end of their range; empty: none |
| `median_cs` | median spread of the eligible bonds at the date, decimal per year |

Empty cells: the fixed setting has no date, loss or median spread.

### `results/dev/classification.csv`

`python -m cvml.evaluate.classification`; `secondary` then puts the outcome in front of each
reading. Four tables, told apart by `table`; a column that the table does not use is empty.

| Column | In table | Meaning |
|---|---|---|
| `table` | all | `arms`, `gaps`, `pairs` or `readings` |
| `universe` | all | `ig` or `hy` |
| `arm` | `arms`, `gaps`, `pairs` | the model |
| `n_months` | `arms`, `gaps` | months |
| `sharpe`, `turnover` | `arms` | yearly net Sharpe ratio; mean monthly turnover, both legs together, replacing everything gives 2 |
| `carry`, `spread_change`, `default_missing`, `unexplained`, `costs` | `arms` | parts of `sharpe` |
| `against`, `difference`, `standard_error`, `ci_low`, `ci_high`, `smallest_detectable_edge` | `gaps` | `arm` minus `against` in yearly Sharpe ratio |
| `p_value` | `gaps` | only for the one gap that is tested, `m1-class` against `m1` |
| `other`, `rank_correlation`, `long_in_common`, `short_in_common` | `pairs` | a second arm, the rank correlation of the two signals, and the share of bonds both buy and both sell |
| `line`, `reading` | `readings` | which of the fixed readings fits, and its text |

### `results/dev/secondary_tests.csv`

`python -m cvml.evaluate.secondary`, last.

| Column | Meaning |
|---|---|
| `question` | number of the further question in [PROTOCOL.md](PROTOCOL.md) |
| `test` | `sharpe`, `fit` or `net_sign` (the neural net, of which only the sign counts) |
| `universe` | `ig` or `hy` |
| `estimate` | **its unit depends on the row:** a gap in yearly information ratio for question 1; a gap in yearly Sharpe ratio for the other `sharpe` rows and for `net_sign`; a gap in monthly squared error for `fit` |
| `p_value`, `adjusted_p_value` | before and after Holm over the tests of the same kind |
| `significant` | passes at 5% with the favourable sign |
| `sentence` | what may be said for this question and universe |

Empty cells: `net_sign` has no p-value; question 1 has no sentence.
