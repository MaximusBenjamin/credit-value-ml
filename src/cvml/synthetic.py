"""An artificial bond panel with known answers, for tests on any machine.

Every number here is invented. The tables carry the column names and types of the
public files the study reads, so code written for those runs on these.

**Spread.** For bond ``b`` in month ``t``::

    log cs = market(t) + fair(inputs) + noise(b, t) + mispricing(b, t)

* ``fair`` uses the rating flag, ``tmat`` (in logs) and ``call`` of month ``t`` and the
  issuer's ``RealizedVol``, ``BookLeverage`` and ``RoE`` of month ``t-1``. It is
  linear in them, or has extra products between the three issuer values.
* ``noise`` starts at random and then follows a random walk. It cannot be
  forecast, so it moves the spread without predicting returns.
* ``mispricing`` is AR(1). Each month a share ``correction = 1 - persistence``
  of it goes away, which is the only planted source of return predictability.

**Return.** On the row of month ``t``, from ``dt_s`` to ``dt_e``::

    ret_vw - tret = carry + spread change + unexplained
    carry         = spread at dt_s * calendar days / 365
    spread change = -mod_dur * change + 0.5 * convexity * change ** 2

with ``mod_dur`` and ``convexity`` taken at ``dt_s``. The unexplained part is
random noise, or the loss of a default. The three parts are in the truth table.
The expected next-month return from mispricing is, to first order,
``mod_dur * cs * correction * mispricing``.

Simplifications: ``cs`` equals the daily spread on ``dt_e``; prices follow from
yields and are not used to build returns; holidays are ignored; the default rate
depends only on the rating flag, never on mispricing.
"""

from dataclasses import dataclass
from typing import Literal

import numpy as np
import numpy.typing as npt
import polars as pl

from cvml.config import Month, load_config

__all__ = [
    "DAILY_SCHEMA",
    "PANEL_SCHEMA",
    "STOCK_SCHEMA",
    "SyntheticData",
    "SyntheticSettings",
    "generate",
]

Floats = npt.NDArray[np.float64]
Ints = npt.NDArray[np.int64]
Flags = npt.NDArray[np.bool_]
Dates = npt.NDArray[np.datetime64]

_F32, _F64 = pl.Float32, pl.Float64
_DATE = pl.Datetime("us")


def _columns(dtype: pl.DataType | type[pl.DataType], names: str) -> dict[str, pl.DataType]:
    kind = dtype() if isinstance(dtype, type) else dtype
    return {name: kind for name in names.split()}


# The monthly panel: all 145 columns, in order.
PANEL_SCHEMA: dict[str, pl.DataType] = {
    **_columns(pl.Categorical, "cusip"),
    **_columns(_DATE, "date"),
    **_columns(pl.Categorical, "issuer_cusip"),
    **_columns(_F64, "permno permco gvkey"),
    **_columns(pl.Int8, "144a"),
    **_columns(pl.Categorical, "country"),
    **_columns(pl.Int8, "call"),
    **_columns(_F32, "ret_vw ret_vw_bgn"),
    **_columns(pl.Int16, "hprd"),
    **_columns(_F32, "lib libd"),
    **_columns(pl.Categorical, "ret_type"),
    **_columns(_F64, "spc_rat mdc_rat"),
    **_columns(pl.Int8, "ff17num ff30num"),
    **_columns(pl.Int64, "fce_val"),
    **_columns(_F32, "mcap_s mcap_e tret tret_bns tret_cfm tret_gprs tret_cls tret_mat"),
    **_columns(_F64, "rfret"),
    **_columns(_DATE, "dt_s dt_e dt_s_bgn dt_e_bgn"),
    **_columns(pl.Int16, "hprd_bgn"),
    **_columns(pl.Int8, "igap_bgn"),
    **_columns(_DATE, "sig_dt"),
    **_columns(_F64, "sig_gap"),
    **_columns(_F32, "tmat age ytm cs md_dur convx bbtm sze val_hz val_hz_dts val_ipr"),
    **_columns(_F32, "val_ipr_dts dcs6"),
    **_columns(_F64, "cs_mu12_1 pi"),
    **_columns(_F32, "ami"),
    **_columns(_F64, "ami_v"),
    **_columns(_F32, "lix ilq roll"),
    **_columns(
        _F64,
        "spd_abs spd_rel cs_sprd ar_sprd p_zro p_fht vov dvol dskew dkurt db_mkt dvol_sys "
        "dvol_idio rvol rsj rsk rkt b_vix b_dvixd b_mktrf_mkt b_mktb_mkt ivol_mkt ivol_bbw "
        "b_mktbx_dcapm b_term_dcapm b_dvix_va b_dvix_vp ivol_vp b_psb_m b_amd_m b_dvix "
        "b_cpi_vol6 b_dunc b_unc b_dunc3 b_dunc6 b_duncr b_duncf b_dcredit b_credit b_dcpi "
        "b_cptlt b_rvol b_rsj b_psb b_amd b_illiq b_dvix_dn b_dvix_up b_coskew iskew b_defb "
        "b_termb b_drf b_crf b_lrf b_mktb b_lvl b_ysp b_mktb_dn b_mktb_up b_epu b_epum b_eput "
        "sysmom3_1 sysmom6_1 sysmom12_1 idimom3_1 idimom6_1 idimom12_1 mom3_1 mom6_1 mom9_1 "
        "mom12_1 mom12_7 ltr48_12 ltr30_6 ltr24_3 imom1 imom3_1 imom12_1 iltr48_12 iltr30_6 "
        "iltr24_3 var_90 es_90 var_95",
    ),
    **_columns(_F32, "str"),
}

# The daily panel: all 32 columns, in order.
DAILY_SCHEMA: dict[str, pl.DataType] = {
    **_columns(pl.String, "cusip_id"),
    **_columns(pl.Int32, "permno"),
    **_columns(pl.Datetime("ns"), "trd_exctn_dt"),
    **_columns(_F32, "pr prfull acclast accpmt accall"),
    **_columns(_F64, "ytm"),
    **_columns(_F32, "mod_dur mac_dur convexity bond_maturity"),
    **_columns(_F64, "credit_spread"),
    **_columns(_F32, "prc_ew prc_vw_par prc_first prc_last prc_hi prc_lo"),
    **_columns(pl.Int16, "trade_count"),
    **_columns(_F32, "qvolume dvolume prc_bid bid_last prc_ask"),
    **_columns(pl.Int8, "db_type ff12num ff17num ff30num"),
    **_columns(_F32, "bond_age"),
    **_columns(pl.Int64, "bond_amt_outstanding"),
}

_EQUITY = ["RealizedVol", "IdioVol3F", "Beta", "High52", "MaxRet", "Mom12m", "DolVol"]
_ACCOUNTS = [
    "BMdec",
    "BookLeverage",
    "RoE",
    "AssetGrowth",
    "GP",
    "NOA",
    "ShareIss1Y",
    "NetDebtFinance",
    "Accruals",
]

# The stock file: its keys and the sixteen signals the study reads.
STOCK_SCHEMA: dict[str, pl.DataType] = {
    **_columns(pl.Int32, "permno yyyymm"),
    **_columns(_F64, " ".join(_EQUITY + _ACCOUNTS)),
}


_FIRST_MONTH = Month(2010, 1)


@dataclass(frozen=True)
class SyntheticSettings:
    """What world to build. Rates are probabilities; spreads are decimals."""

    n_issuers: int = 200
    n_months: int = 60
    first_month: Month = _FIRST_MONTH
    hy_share: float = 0.25

    fair_value: Literal["linear", "interactions"] = "linear"
    # Standard deviation of the product terms in log spread, for "interactions".
    interaction_sd: float = 0.35
    # Standard deviation of mispricing in log spread. Zero plants none.
    mispricing_sd: float = 0.15
    # Months until half of a mispricing is gone. Zero: all of it next month.
    mispricing_half_life: float = 3.0
    # Initial standard deviation of the unforecastable part of log spread.
    noise_sd: float = 0.10
    return_noise_sd: float = 0.002

    # Annual probability that a high-yield or investment-grade issuer defaults.
    default_rate_hy: float = 0.03
    default_rate_ig: float = 0.001
    # Monthly probability that a bond's row is missing, and that it never returns.
    gap_rate: float = 0.04
    exit_rate: float = 0.008

    # Share of issuer-years with no accounts.
    missing_accounts_rate: float = 0.10
    # Share of issuers with no permno at all; share of rows of linked issuers
    # that lack it; share of issuers with two issuer_cusip.
    unlinked_rate: float = 0.08
    missing_permno_rate: float = 0.02
    two_cusip_rate: float = 0.10

    # Median relative bid-ask spread, and share of bond-months without one.
    bid_ask: float = 0.004
    bid_ask_missing_rate: float = 0.05

    def __post_init__(self) -> None:
        if self.n_issuers < 1 or self.n_months < 1:
            raise ValueError("n_issuers and n_months must be at least 1")
        if self.fair_value not in ("linear", "interactions"):
            raise ValueError(f"unknown fair_value: {self.fair_value!r}")
        rates = (
            "hy_share default_rate_hy default_rate_ig gap_rate exit_rate missing_accounts_rate "
            "unlinked_rate missing_permno_rate two_cusip_rate bid_ask_missing_rate"
        )
        for name in rates.split():
            if not 0.0 <= getattr(self, name) <= 1.0:
                raise ValueError(f"{name} must be between 0 and 1")
        sizes = "interaction_sd mispricing_sd mispricing_half_life noise_sd return_noise_sd bid_ask"
        for name in sizes.split():
            if not getattr(self, name) >= 0.0:
                raise ValueError(f"{name} must not be negative")

    @property
    def persistence(self) -> float:
        """Share of a mispricing still there one month later."""
        if self.mispricing_half_life == 0:
            return 0.0
        return float(0.5 ** (1.0 / self.mispricing_half_life))


@dataclass(frozen=True)
class SyntheticData:
    """The three input tables, and apart from them the answers."""

    panel: pl.DataFrame
    daily: pl.DataFrame
    stock: pl.DataFrame
    # One row per panel row, same order. ``fair_log_spread`` (market level
    # included), ``noise`` and ``mispricing`` add up to ``log cs``.
    # ``expected_mispricing_return`` is for the following month;
    # ``carry``, ``spread_change`` and ``unexplained`` are for this row's return.
    truth: pl.DataFrame


@dataclass(frozen=True)
class _Issuers:
    """Issuer arrays. Those over time have shape (issuers, n_months + 2) and
    start two months before the first row's month."""

    hy: Flags
    linked: Flags
    permno: Ints
    ff17: Ints
    ff30: Ints
    two_cusips: Flags
    vol: Floats
    leverage: Floats
    roe: Floats


@dataclass(frozen=True)
class _Bonds:
    issuer: Ints
    number: Ints  # position of the bond among its issuer's bonds
    entry: Ints  # first price month
    age0: Floats  # years since issue at entry
    term: Floats  # years from issue to maturity
    coupon: Floats
    face: Ints  # thousand dollars
    call: Ints
    rule144a: Ints
    bid_ask: Floats


def generate(
    settings: SyntheticSettings | None = None, *, seed: int | None = None
) -> SyntheticData:
    """Build the artificial panel.

    ``settings`` describes the world and ``seed`` defaults to ``base_seed`` of
    ``config/study.toml``. The same settings and seed give the same tables. Returns a
    :class:`SyntheticData`: the panel, daily and stock tables with the schemas of
    this module, and the truth behind them. Spreads and returns are decimals.
    """
    s = settings or SyntheticSettings()
    seed = load_config().base_seed if seed is None else seed
    # One stream per concern, so that one setting does not reshuffle the others.
    rng_issuer, rng_bond, rng_spread, rng_wrong, rng_market, rng_event, rng_miss = (
        np.random.default_rng(child) for child in np.random.SeedSequence(seed).spawn(7)
    )
    issuers = _issuers(s, rng_issuer)
    bonds = _bonds(s, issuers, rng_bond)
    n_bonds = len(bonds.issuer)
    # Price months: the month before the first row, then one per row month.
    months = s.n_months + 1
    of = bonds.issuer
    hy = issuers.hy[of]

    elapsed = (np.arange(months)[None, :] - bonds.entry[:, None]) / 12.0
    age = bonds.age0[:, None] + elapsed
    tmat = bonds.term[:, None] - age
    listed = (elapsed >= 0) & (tmat >= 1.0)
    tmat = np.maximum(tmat, 1.0)

    # Treasury yield and the common level of spreads: random walks.
    treasury = np.maximum(0.03 + np.cumsum(rng_market.normal(0, 0.0015, months)), 0.005)
    market = np.cumsum(rng_market.normal(0, 0.04, months))
    riskfree = np.maximum(treasury - 0.015, 0.0) / 12.0

    # Price month p uses the issuer state of month p - 1, which is column p.
    fair = (
        np.log(0.012)
        + market[None, :]
        + _fair_value(s, issuers, of, months)
        + 0.2 * np.log(tmat / 5.0)
        + 0.15 * bonds.call[:, None]
    )
    noise = _noise(s, n_bonds, months, rng_spread)
    mispricing = _mispricing(s, n_bonds, months, rng_wrong)

    # Defaults hit every bond of an issuer. From then on the spread is far wider.
    since_default = _default_clock(s, issuers, months, rng_event)[of]
    jump = rng_event.uniform(0.03, 0.08, s.n_issuers)[of]
    loss = rng_event.uniform(0.30, 0.60, (n_bonds, months))
    spread = np.exp(fair + noise + mispricing) + np.where(since_default >= 0, jump[:, None], 0.0)

    yield_ = treasury[None, :] + spread
    price, mod_dur, convexity = _price_duration_convexity(bonds.coupon[:, None], yield_, tmat)
    mod_dur32 = mod_dur.astype(np.float32).astype(np.float64)
    convexity32 = convexity.astype(np.float32).astype(np.float64)

    # Price day: the month's last business day, or up to five business days before.
    price_month = _months(s.first_month, -1, months + 1)
    month_start = price_month[:-1].astype("datetime64[D]")
    month_end = price_month[1:].astype("datetime64[D]") - np.timedelta64(1, "D")
    early = np.where(
        rng_event.random((n_bonds, months)) < 0.7, 0, rng_event.integers(1, 6, (n_bonds, months))
    )
    day = np.busday_offset(np.broadcast_to(month_end, early.shape), -early, roll="backward").astype(
        "datetime64[D]"
    )

    # A row in month p needs a price at p - 1 and p. Exits and gaps remove rows.
    alive = listed[:, 1:] & listed[:, :-1]
    # Only a bond that is trading can leave.
    leaves = (rng_event.random((n_bonds, months - 1)) < s.exit_rate) & alive
    exited = np.cumsum(leaves, axis=1) > 0
    gap = rng_event.random((n_bonds, months - 1)) < s.gap_rate
    clock = since_default[:, 1:]
    stops_after = rng_event.integers(0, 4, s.n_issuers)[of][:, None]
    before = since_default[:, :-1] >= 0
    default_row = (clock == 0) & ~before
    # A bond not yet trading when its issuer defaults never appears afterwards.
    traded = (clock < 0) | (bonds.entry[:, None] + 2 <= np.arange(1, months)[None, :] - clock)
    present = alive & ~exited & (~gap | default_row) & (clock <= stops_after) & traded
    bond, col = np.nonzero(present)
    now = col + 1
    then = col

    n = len(bond)
    days = (day[bond, now] - day[bond, then]).astype(np.int64)
    start_spread = spread[bond, then]
    change = spread[bond, now] - start_spread
    carry = start_spread * days / 365.0
    spread_change = -mod_dur32[bond, then] * change + 0.5 * convexity32[bond, then] * change**2
    shocks = rng_market.normal(0, 1, (2, n_bonds, months))[:, bond, now] * s.return_noise_sd
    tret = (
        treasury[then] * days / 365.0 - mod_dur[bond, then] * (treasury[now] - treasury[then])
    ).astype(np.float32)
    defaulted = default_row[bond, col]
    excess = np.where(defaulted, -loss[bond, now], carry + spread_change + shocks[0])
    ret = (tret.astype(np.float64) + excess).astype(np.float32)
    unexplained = ret.astype(np.float64) - tret.astype(np.float64) - carry - spread_change

    start_bgn = np.busday_offset(month_start[now], 0, roll="forward").astype("datetime64[D]")
    skipped = (start_bgn - day[bond, then]).astype(np.int64)
    ret_bgn = ret - start_spread * skipped / 365.0 + 0.5 * shocks[1]
    sig_gap = rng_event.integers(1, 4, (n_bonds, months))[bond, now]
    sig_day = np.busday_offset(day[bond, now], -sig_gap, roll="backward").astype("datetime64[D]")

    spd_rel = s.bid_ask * bonds.bid_ask[:, None] * np.exp(rng_miss.normal(0, 0.2, spread.shape))
    spd_rel = np.where(rng_miss.random(spread.shape) < s.bid_ask_missing_rate, np.nan, spd_rel)
    drop_permno = rng_miss.random((n_bonds, months)) < s.missing_permno_rate

    issuer = of[bond]
    cusip_issuer = 2 * issuer + (issuers.two_cusips[issuer] & (bonds.number[bond] % 2 == 1))
    issuer_names = np.array([f"ZZ{k:04d}" for k in range(2 * s.n_issuers)])
    cusips = np.array(
        [
            f"{issuer_names[2 * i + (issuers.two_cusips[i] and k % 2 == 1)]}{k:02d}X"
            for i, k in zip(of, bonds.number, strict=True)
        ]
    )
    permno = np.where(
        issuers.linked[issuer] & ~drop_permno[bond, now], issuers.permno[issuer], np.nan
    )
    dirty = price * 100.0
    size = dirty[bond, now] / 100.0 * bonds.face[bond] / 1000.0
    signal = noise[bond, now] + mispricing[bond, now]
    value = signal + rng_miss.normal(0, 0.1, (2, n))
    ret_type = np.where(clock[bond, col] < 0, "standard", "trad_in_def")
    ret_type = np.where(defaulted, "default_evnt", ret_type)
    volatility = issuers.vol[issuer, now]
    rvol = 0.01 + 0.025 * (volatility + 0.5) + np.abs(rng_miss.normal(0, 0.003, n))
    rating = np.where(hy[bond], 11.0, 1.0)

    panel = _frame(
        PANEL_SCHEMA,
        n,
        {
            "cusip": cusips[bond],
            "date": month_end[now],
            "issuer_cusip": issuer_names[cusip_issuer],
            "permno": permno,
            "144a": bonds.rule144a[bond],
            "country": np.full(n, "USA"),
            "call": bonds.call[bond],
            "ret_vw": ret,
            "ret_vw_bgn": ret_bgn,
            "hprd": np.busday_count(day[bond, then], day[bond, now]),
            "ret_type": ret_type,
            "spc_rat": rating,
            "mdc_rat": rating,
            "ff17num": issuers.ff17[issuer],
            "ff30num": issuers.ff30[issuer],
            "fce_val": bonds.face[bond],
            "mcap_s": dirty[bond, then] / 100.0 * bonds.face[bond] / 1000.0,
            "mcap_e": size,
            "tret": tret,
            "rfret": riskfree[now],
            "dt_s": day[bond, then],
            "dt_e": day[bond, now],
            "dt_s_bgn": start_bgn,
            "dt_e_bgn": day[bond, now],
            "hprd_bgn": np.busday_count(start_bgn, day[bond, now]),
            "igap_bgn": np.busday_count(day[bond, then], start_bgn),
            "sig_dt": sig_day,
            "sig_gap": sig_gap,
            "tmat": tmat[bond, now],
            "age": age[bond, now],
            "ytm": yield_[bond, now],
            "cs": spread[bond, now],
            "md_dur": mod_dur[bond, now],
            "convx": convexity[bond, now],
            "bbtm": 100.0 / dirty[bond, now],
            "sze": size,
            "val_hz": value[0],
            "val_hz_dts": value[0],
            "val_ipr": value[1],
            "val_ipr_dts": value[1],
            "spd_abs": spd_rel[bond, now] * dirty[bond, now],
            "spd_rel": spd_rel[bond, now],
            "rvol": rvol,
            "dvol": 0.3 * rvol,
        },
    )

    # The daily panel holds a row for every price day some return starts or ends on.
    wanted = np.zeros((n_bonds, months), dtype=np.bool_)
    wanted[bond, now] = True
    wanted[bond, then] = True
    b, p = np.nonzero(wanted)
    quoted = dirty[b, p]
    half = 0.5 * spd_rel[b, p] * quoted
    of_day = of[b]
    daily = _frame(
        DAILY_SCHEMA,
        len(b),
        {
            "cusip_id": cusips[b],
            "permno": np.where(issuers.linked[of_day], issuers.permno[of_day], np.nan),
            "trd_exctn_dt": day[b, p],
            "pr": quoted,
            "prfull": quoted,
            "acclast": np.zeros(len(b)),
            "ytm": yield_[b, p],
            "mod_dur": mod_dur[b, p],
            "mac_dur": mod_dur[b, p] * (1.0 + yield_[b, p] / 2.0),
            "convexity": convexity[b, p],
            "bond_maturity": tmat[b, p],
            "credit_spread": spread[b, p],
            "prc_vw_par": quoted,
            "prc_bid": quoted - half,
            "prc_ask": quoted + half,
            "db_type": np.where(bonds.rule144a[b] == 1, 3, 1),
            "ff17num": issuers.ff17[of_day],
            "ff30num": issuers.ff30[of_day],
            "bond_age": age[b, p],
            "bond_amt_outstanding": bonds.face[b],
        },
    )

    truth = pl.DataFrame(
        {
            "cusip": panel["cusip"],
            "date": panel["date"],
            "issuer_id": issuer,
            "fair_log_spread": fair[bond, now],
            # A default's jump in spread is counted as noise, so the parts still add up.
            "noise": np.log(spread[bond, now]) - (fair + mispricing)[bond, now],
            "mispricing": mispricing[bond, now],
            "expected_mispricing_return": mod_dur[bond, now]
            * spread[bond, now]
            * (1.0 - s.persistence)
            * mispricing[bond, now],
            "carry": carry,
            "spread_change": spread_change,
            "unexplained": unexplained,
            "coupon_rate": bonds.coupon[bond],
        }
    )

    order = panel.select(pl.arg_sort_by(pl.col("cusip").cast(pl.String), "date").alias("row"))[
        "row"
    ]
    return SyntheticData(
        panel=panel[order],
        daily=daily.sort("cusip_id", "trd_exctn_dt"),
        stock=_stock(s, issuers, rng_miss),
        truth=truth[order],
    )


def _months(first_row: Month, offset: int, count: int) -> Dates:
    """``count`` calendar months, starting ``offset`` months from ``first_row``."""
    first = np.datetime64(f"{first_row.year}-{first_row.month:02d}", "M")
    result: Dates = first + np.arange(offset, offset + count).astype("timedelta64[M]")
    return result


def _issuers(s: SyntheticSettings, rng: np.random.Generator) -> _Issuers:
    n, months = s.n_issuers, s.n_months + 2
    hy = rng.random(n) < s.hy_share
    january = _months(s.first_month, -2, months).astype(np.int64) % 12 == 0

    def walk(shift: float, step: float, when: Flags | None = None) -> Floats:
        """A random walk, uniform across issuers, kept inside a unit interval
        around 0 (investment grade) or ``shift`` (high yield)."""
        start = rng.random(n)
        steps = rng.normal(0, step, (n, months))
        if when is not None:
            steps = np.where(when, steps, 0.0)
        steps[:, 0] = 0.0
        path = start[:, None] + np.cumsum(steps, axis=1)
        folded = 1.0 - np.abs(path % 2.0 - 1.0)
        result: Floats = folded - 0.5 + np.where(hy, shift, 0.0)[:, None]
        return result

    return _Issuers(
        hy=hy,
        linked=rng.random(n) >= s.unlinked_rate,
        permno=10_000 + np.arange(n),
        ff17=rng.integers(1, 18, n),
        ff30=rng.integers(1, 31, n),
        two_cusips=rng.random(n) < s.two_cusip_rate,
        vol=walk(0.2, 0.03),
        # Accounts change once a year.
        leverage=walk(0.2, 0.08, january),
        roe=walk(-0.2, 0.08, january),
    )


def _bonds(s: SyntheticSettings, issuers: _Issuers, rng: np.random.Generator) -> _Bonds:
    per_issuer = np.minimum(1 + rng.poisson(2.0, s.n_issuers), 8)
    # A second issuer_cusip needs a second bond to carry it.
    per_issuer = np.where(issuers.two_cusips, np.maximum(per_issuer, 2), per_issuer)
    issuer = np.repeat(np.arange(s.n_issuers), per_issuer)
    n = len(issuer)
    number = np.arange(n) - np.repeat(np.cumsum(per_issuer) - per_issuer, per_issuer)
    late = rng.random(n) < 0.3
    entry = np.where(late, rng.integers(1, max(s.n_months, 2), n), 0)
    term = rng.choice(np.array([5.0, 7.0, 10.0, 20.0, 30.0]), n, p=[0.2, 0.2, 0.35, 0.1, 0.15])
    age0 = np.where(late, rng.uniform(0.0, 0.5, n), rng.uniform(0.0, 3.0, n))
    hy = issuers.hy[issuer]
    return _Bonds(
        issuer=issuer,
        number=number,
        entry=entry,
        age0=age0,
        term=term,
        coupon=np.where(hy, 0.065, 0.04) + rng.uniform(-0.01, 0.01, n),
        face=rng.choice(np.array([300, 500, 750, 1000, 2000]) * 1000, n),
        call=(rng.random(n) < np.where(hy, 0.9, 0.6)).astype(np.int64),
        rule144a=(rng.random(n) < np.where(hy, 0.3, 0.1)).astype(np.int64),
        bid_ask=np.exp(rng.normal(0, 0.5, n)),
    )


def _fair_value(s: SyntheticSettings, issuers: _Issuers, of: Ints, months: int) -> Floats:
    """The rating and issuer part of fair log spread, shape (bonds, price months)."""
    vol = issuers.vol[of, :months]
    leverage = issuers.leverage[of, :months]
    roe = issuers.roe[of, :months]
    hy = issuers.hy[of][:, None]
    value: Floats = 1.0 * hy + 0.8 * vol + 0.5 * leverage - 0.3 * roe
    if s.fair_value == "interactions":
        v = vol - np.where(hy, 0.2, 0.0)
        lev = leverage - np.where(hy, 0.2, 0.0)
        profit = roe + np.where(hy, 0.2, 0.0)
        # Each product of two independent uniforms has variance 1/144.
        value = value + s.interaction_sd * v * (lev - profit) * np.sqrt(72.0)
    return value


def _noise(s: SyntheticSettings, n_bonds: int, months: int, rng: np.random.Generator) -> Floats:
    steps = rng.normal(0, s.noise_sd / 5.0, (n_bonds, months))
    steps[:, 0] = rng.normal(0, s.noise_sd, n_bonds)
    result: Floats = np.cumsum(steps, axis=1)
    return result


def _mispricing(
    s: SyntheticSettings, n_bonds: int, months: int, rng: np.random.Generator
) -> Floats:
    """A stationary AR(1) with standard deviation ``mispricing_sd``."""
    rho = s.persistence
    shocks = rng.normal(0, s.mispricing_sd, (n_bonds, months))
    path = np.empty((n_bonds, months))
    path[:, 0] = shocks[:, 0]
    for month in range(1, months):
        path[:, month] = rho * path[:, month - 1] + np.sqrt(1.0 - rho**2) * shocks[:, month]
    return path


def _default_clock(
    s: SyntheticSettings, issuers: _Issuers, months: int, rng: np.random.Generator
) -> Ints:
    """Months since each issuer defaulted, -1 before.

    Never before the third price month, so that a standard row can precede it.
    """
    annual = np.where(issuers.hy, s.default_rate_hy, s.default_rate_ig)
    monthly = 1.0 - (1.0 - annual) ** (1.0 / 12.0)
    hit = rng.random((s.n_issuers, months)) < monthly[:, None]
    hit[:, :2] = False
    first = np.where(hit.any(axis=1), hit.argmax(axis=1), months)
    clock: Ints = np.maximum(np.arange(months)[None, :] - first[:, None], -1)
    return clock


def _price_duration_convexity(
    coupon: Floats, yield_: Floats, tmat: Floats
) -> tuple[Floats, Floats, Floats]:
    """Price per unit of face, modified duration (years) and convexity (years
    squared) of a bond paying ``coupon / 2`` twice a year."""

    def price(y: Floats) -> Floats:
        discount = (1.0 + y / 2.0) ** (-2.0 * tmat)
        result: Floats = coupon / y * (1.0 - discount) + discount
        return result

    h = 1e-4
    mid, up, down = price(yield_), price(yield_ + h), price(yield_ - h)
    return mid, (down - up) / (2.0 * h * mid), (up + down - 2.0 * mid) / (h**2 * mid)


def _stock(s: SyntheticSettings, issuers: _Issuers, rng: np.random.Generator) -> pl.DataFrame:
    months = s.n_months + 2
    stamps = _months(s.first_month, -2, months).astype(np.int64)
    yyyymm = (1970 + stamps // 12) * 100 + stamps % 12 + 1
    firm = np.flatnonzero(issuers.linked)
    shape = (len(firm), months)

    def noisy(centre: float, width: float) -> Floats:
        result: Floats = rng.normal(centre, width, shape)
        return result

    realized = 0.01 + 0.03 * (issuers.vol[firm] + 0.5)
    values: dict[str, Floats] = {
        "RealizedVol": realized,
        "IdioVol3F": 0.8 * realized + np.abs(noisy(0, 0.002)),
        "Beta": noisy(1.0, 0.3),
        "High52": rng.uniform(0.5, 1.0, shape),
        "MaxRet": 2.0 * realized + np.abs(noisy(0, 0.01)),
        "Mom12m": noisy(0.08, 0.25),
        "DolVol": noisy(10.0, 1.5),
        "BookLeverage": 1.0 + 2.0 * (issuers.leverage[firm] + 0.5),
        "RoE": 0.05 + 0.2 * issuers.roe[firm],
    }
    year = yyyymm // 100 - yyyymm[0] // 100
    absent = rng.random((len(firm), year[-1] + 1)) < s.missing_accounts_rate
    for name in _ACCOUNTS:
        value = values[name] if name in values else noisy(0.1, 0.1)
        values[name] = np.where(absent[:, year], np.nan, value)
    return _frame(
        STOCK_SCHEMA,
        len(firm) * months,
        {
            "permno": np.repeat(issuers.permno[firm], months),
            "yyyymm": np.tile(yyyymm, len(firm)),
            **{name: value.ravel() for name, value in values.items()},
        },
    )


def _frame(
    schema: dict[str, pl.DataType], rows: int, values: dict[str, npt.NDArray[np.generic]]
) -> pl.DataFrame:
    """A table with exactly ``schema``. NaN means missing; unnamed columns are null."""
    unknown = sorted(set(values) - set(schema))
    if unknown:
        raise KeyError(f"not in the schema: {unknown}")
    columns = []
    for name, dtype in schema.items():
        if name not in values:
            columns.append(pl.repeat(None, rows, dtype=dtype, eager=True).alias(name))
            continue
        series = pl.Series(name, values[name])
        if series.dtype.is_float():
            series = series.fill_nan(None)
        columns.append(series.cast(dtype))
    return pl.DataFrame(columns)
