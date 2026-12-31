# Data

The study uses public data only. It is a replication of the author's work on valuing corporate
bonds during an internship at Northern Trust, and none of the firm's data is in it: every result
about real bonds comes from the two public sources below. No data file is committed: you download
the publishers' files yourself, and the code checks that they are the pinned ones.

## Sources, licences, citations

| Source | Used for | Repository on Hugging Face | Pinned commit | Licence |
|---|---|---|---|---|
| [Open Source Bond Asset Pricing](https://openbondassetpricing.com), release 2026 | all bond data | [`OpenBondAssetPricing/CorporateBonds`](https://huggingface.co/datasets/OpenBondAssetPricing/CorporateBonds) | `a287eef0d09d12bd37d9d176fb9e39d6389b6e8a` | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| [Open Source Asset Pricing](https://www.openassetpricing.com), release 2026.10 | stock signals | [`OpenSourceAP/CrossSection`](https://huggingface.co/datasets/OpenSourceAP/CrossSection) | `ad1dfba5a6d80c4ce53ce6b8127f5a949dda1e40` | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |

Please cite:

- Dickerson, A., Robotti, C., & Rossetti, G. (2026). The Corporate Bond Factor Replication Crisis.
  Working paper, arXiv [2604.07880](https://arxiv.org/abs/2604.07880).
- Chen, A. Y., & Zimmermann, T. (2022). Open Source Cross-Sectional Asset Pricing. *Critical
  Finance Review* 11(2), 207-264. <https://doi.org/10.1561/104.00000112>

The licences are the ones each repository states for itself, for its data. The publisher of the
bond data states MIT for its own code; that licence covers their code, not the data.
Results in this repository are derived from these files; the files themselves are not
redistributed here.

## Files

Listed with URL, size, SHA-256 and licence in [`config/raw_files.toml`](../config/raw_files.toml).
Each hash equals the publisher's record for the pinned commit. Together they are 5.6 GB.

| File | Size in bytes | Rows | What it is |
|---|---|---|---|
| `main_panel_2026.parquet` | 1,276,568,282 | 1,950,002 | monthly bond panel, 55,422 bonds, 2002-08 to 2025-11 |
| `stage1_daily_panel_2026.parquet` | 1,889,077,120 | 31,344,732 | one row per bond and trading day, 2002-07 to 2025-11 |
| `single_sort_extended_2026.parquet` | 71,601,160 | 4,875,552 | the publisher's factor returns, long form |
| `mmn_price_based_signals_2026.parquet` | 402,440,016 | 1,950,002 | price-based signals without the publisher's noise adjustment (`*_mmn`) |
| `returns_alt_2026.parquet` | 47,453,270 | 1,950,002 | other bond return measures |
| `Predictors.parquet` | 1,934,347,395 | 5,544,521 | stock-level signals, one row per stock and month |

## Download and check

From the repository root, after `uv sync`:

```sh
uv run python -m cvml.data.manifest fetch    # download what is missing, check, make read-only
uv run python -m cvml.data.manifest verify   # check again later; changes nothing
```

Files go to `data/raw/`, which git ignores. `--dir` names another folder; inside a job on the
compute machine the folder is `$CVML_ROOT/data/raw/`.

- A file that is already there is never downloaded again or overwritten.
- A download gets its final name only after its size and SHA-256 match.
- If a file does not match, the command fails and names it. Move it away and run `fetch` again.
- `verify` also fails if a file is writable.

## Columns

Only the columns the study relies on. Returns and spreads are decimals: returns per month,
spreads per year. The publisher defines every bond column in the data dictionaries of its
[pipeline repository](https://github.com/Alexander-M-Dickerson/trace-data-pipeline).

### Monthly bond panel

One row per `cusip` and `date`.

| Column | Meaning |
|---|---|
| `cusip`, `issuer_cusip` | bond (9-character CUSIP) and issuer (its first six characters) |
| `date` | calendar month end |
| `permno` | the issuer's stock identifier, which joins the stock signals; not always filled |
| `ret_vw` | total return over the row's month, ending at the price of `dt_e` |
| `ret_vw_bgn` | the month's return measured from a price taken at the start of the month |
| `tret` | return of a duration-matched Treasury |
| `rfret` | risk-free rate |
| `ret_type` | `standard`, `trad_in_def` (trading in default) or `default_evnt` |
| `sig_dt` | day the row's signals were observed |
| `dt_s`, `dt_e` | days of the start and end price of the return |
| `cs` | yield minus maturity-matched Treasury yield; not option-adjusted |
| `md_dur` | modified duration, years |
| `tmat`, `age` | years to maturity and years since issue |
| `fce_val` | amount outstanding at face value, **thousand** dollars |
| `sze` | market value at the `sig_dt` price, **million** dollars |
| `mcap_e` | market value at the `dt_e` price, **million** dollars: the portfolio weight. Held back after the development period, like returns |
| `spc_rat`, `mdc_rat` | 1 investment grade, 11 not (S&P and Moody's). Rating notches are not published |
| `call`, `144a` | 1 if callable; 1 if a Rule 144A bond |
| `ff17num` | industry, Fama-French 17 groups; 16 is financials |
| `spd_rel` | relative bid-ask spread from dealer prices |
| `dvol`, `rvol` | the bond's volatility **in the row's own month**, inputs of the models. The publisher makes both from daily bond returns within the month, without the bond's last trading day: the standard deviation, and the square root of the sum of squares |
| `val_hz`, `val_ipr` and their `_dts` forms | the publisher's value signals: benchmarks here, never inputs |
| `lib`, `libd` | look one month ahead: never an input |

`permco` and `gvkey` are empty in the public files.

### Daily bond panel

| Column | Meaning |
|---|---|
| `cusip_id`, `trd_exctn_dt` | bond and trading day |
| `credit_spread`, `ytm` | spread over Treasuries and yield |
| `mod_dur`, `convexity` | modified duration and convexity |
| `prc_bid`, `prc_ask` | dealer bid and ask prices |

### Factor returns

`factor`, `date`, `return` (decimal, earned over that month), `leg` (`l`, `s`, or `ls` for long
minus short), `weighting` (`vw`, `ew`), `rating_type` (`all`, `ig`, `nig`), `return_type` (`exc`
over the Treasury bill; `dur`, `dbns`, `dcls` duration-adjusted in three ways), `num_portfolios`.
The series are not sign-flipped: `l` is always the portfolio high in the characteristic.

### Stock signals

`permno` and `yyyymm`, then one column per signal. The names are defined in
[`SignalDoc.csv`](https://huggingface.co/datasets/OpenSourceAP/CrossSection/blob/ad1dfba5a6d80c4ce53ce6b8127f5a949dda1e40/SignalDoc.csv)
of the same commit. Per the publisher, the values in this file are not signed to point towards
higher returns.
