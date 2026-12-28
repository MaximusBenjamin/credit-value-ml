"""The feature table and the two forms the models read it in.

:func:`build_features` gives one row per panel row, in the panel's order, so
that the row positions of :mod:`cvml.models.protocol` fit it: the keys and every
input of :data:`cvml.features.registry.REGISTRY`. A value that is not known, or
not finite, is missing; nothing is filled in.

:func:`tree_inputs` keeps the raw values with their gaps, for the tree model.
:func:`linear_inputs` ranks each month and universe on its own, for the linear
models and the nets. Both hold input columns only, no key and no return::

    features = build_features(load_panel(), load_stock())
    for_trees = tree_inputs(features).to_numpy()
    for_ridge = linear_inputs(features)

``vol12`` uses the returns the panel serves. While the holdout is closed those
of holdout months are null, so it is incomplete for holdout rows until then.
"""

import polars as pl

from cvml.config import Config, load_config
from cvml.data.calendar import account
from cvml.data.equity import attach_equity
from cvml.features.registry import REGISTRY, Input, check_inputs

__all__ = ["KEYS", "build_features", "linear_inputs", "tree_inputs"]

# ``hy`` is the universe; ``eligible`` marks the rows that are in it.
KEYS = ("cusip", "date", "month", "hy", "eligible")


def build_features(
    panel: pl.DataFrame, stock: pl.DataFrame, config: Config | None = None
) -> pl.DataFrame:
    """The keys and every model input, one row per row of the panel.

    ``panel`` is the whole table of :func:`cvml.data.panel.load_panel`: it needs
    :data:`KEYS`, ``permno`` and the panel source columns of the registry
    (``tmat``, ``age``, ``fce_val``, ``call``, ``144a``, ``spc_rat``, ``mdc_rat``,
    ``ff17num``, ``dvol``, ``rvol``, ``ret_vw``, ``tret``). ``stock`` is the table of
    :func:`cvml.data.equity.load_stock`. ``config`` gives the maturity cap and the
    window of ``vol12``.

    Returns :data:`KEYS` and one column per entry of
    :data:`~cvml.features.registry.REGISTRY`, in the panel's order. Columns named
    ``log_...`` are natural logarithms; ``vol12`` is a standard deviation of monthly
    decimal returns. The other inputs keep the publisher's units.

    Raises :class:`~cvml.features.registry.BannedInput` for a banned name, and
    :class:`ValueError` on a repeated bond-month or a value at or below zero where a
    logarithm is taken.
    """
    check_inputs(REGISTRY)
    config = config or load_config()
    columns = dict.fromkeys(
        name for entry in REGISTRY if entry.table == "panel" for name in entry.source
    )
    rows = panel.select(*KEYS, "permno", *columns)
    repeated = rows.height - rows.select("cusip", "month").n_unique()
    if repeated:
        raise ValueError(f"{repeated} rows repeat a bond-month")
    joined = attach_equity(rows, stock)

    logged = [e.source[0] for e in REGISTRY if e.transform in ("log", "log_capped")]
    lowest = joined.select(pl.col(logged).min()).row(0, named=True)
    bad = [name for name, value in lowest.items() if value is not None and value <= 0]
    if bad:
        raise ValueError(f"no logarithm of a value at or below zero: {', '.join(bad)}")

    made = {e.name: _past_volatility(joined, e, config) for e in REGISTRY if e.transform == "vol12"}
    table = joined.with_columns(**made).select(*KEYS, *(_value(e, config) for e in REGISTRY))
    account("feature table", panel.height, table.height)
    return table


def tree_inputs(features: pl.DataFrame) -> pl.DataFrame:
    """The input columns as the tree model reads them: raw values, gaps kept.

    ``features`` is the table of :func:`build_features`. Returns one float column
    per input of the registry, in its order, and nothing else.
    """
    return features.select(pl.col([e.name for e in REGISTRY]).cast(pl.Float64))


def linear_inputs(features: pl.DataFrame) -> pl.DataFrame:
    """The input columns as the linear models and nets read them: ranks and flags.

    ``features`` is the table of :func:`build_features`. Each input is ranked within
    its month and universe: the smallest value of the group is -0.5 and the largest
    0.5; ties share their average rank, and a group with one value gives 0. A missing
    value is 0, with 1 in ``<name>_missing``. A categorical input keeps its code, 0
    when missing.

    Returns the inputs, then one missing flag each, in the order of the registry and
    of the rows. Only eligible rows are ranked and counted; every value of another
    row is null, so that a model cannot take it by mistake. Raises
    :class:`ValueError` if an eligible row has no universe.
    """
    if features.filter(pl.col("eligible") & pl.col("hy").is_null()).height:
        raise ValueError("eligible rows without a universe")
    group = ["month", "hy", "eligible"]
    values, flags = [], []
    for entry in REGISTRY:
        column = pl.col(entry.name)
        if entry.categorical:
            value = column.cast(pl.Float64)
        else:
            rank = column.rank("average").over(group)
            count = column.count().over(group)
            value = pl.when(count > 1).then((rank - 1) / (count - 1) - 0.5).otherwise(0.0)
            value = pl.when(column.is_not_null()).then(value)
        values.append(value.fill_null(0.0).alias(entry.name))
        flags.append(column.is_null().cast(pl.Float64).alias(f"{entry.name}_missing"))
    ranked = features.with_columns(*values, *flags)
    return ranked.select(
        pl.when("eligible").then(pl.col(name)).alias(name)
        for name in (expr.meta.output_name() for expr in (*values, *flags))
    )


def _value(entry: Input, config: Config) -> pl.Expr:
    """One input of the table, from the column that holds its source or result."""
    if entry.transform == "vol12":
        return pl.col(entry.name)
    column = pl.col(entry.source[0])
    if entry.categorical:
        return column.alias(entry.name)
    value = column.cast(pl.Float64)
    if entry.transform == "log_capped":
        value = value.clip(upper_bound=config.inputs.tmat_cap_years)
    if entry.transform in ("log", "log_capped"):
        value = value.log()
    return pl.when(value.is_finite()).then(value).alias(entry.name)


def _past_volatility(rows: pl.DataFrame, entry: Input, config: Config) -> pl.Series:
    """The sample standard deviation of the bond's excess return over past calendar months.

    For a row of month ``t`` the window ends at ``t - lag``. It is missing with
    fewer than ``inputs.vol12_min_values`` values in the window.
    """
    total, subtracted = (pl.col(name).cast(pl.Float64) for name in entry.source)
    excess = rows.select("cusip", "month", excess=total - subtracted).with_columns(
        excess=pl.when(pl.col("excess").is_finite()).then("excess")
    )
    window = rows.select("cusip", "month")
    lags = range(entry.lag, entry.lag + config.inputs.vol12_window_months)
    names = [f"lag_{lag}" for lag in lags]
    for lag, name in zip(lags, names, strict=True):
        earlier = excess.select("cusip", month=pl.col("month") + lag, **{name: "excess"})
        window = window.join(
            earlier, on=["cusip", "month"], how="left", validate="1:1", maintain_order="left"
        )
    account(f"{entry.name} window", rows.height, window.height)

    count = pl.sum_horizontal(pl.col(name).is_not_null().cast(pl.Int64) for name in names)
    mean = pl.mean_horizontal(names)
    squares = pl.sum_horizontal((pl.col(name) - mean) ** 2 for name in names)
    enough = count >= max(config.inputs.vol12_min_values, 2)
    return window.select(
        pl.when(enough).then((squares / (count - 1)).sqrt()).alias(entry.name)
    ).to_series()
