"""Calendar months, next month's return and the holdout lock.

A month is a month index, ``year * 12 + month`` (``cvml.config.Month.index``).
"Next month" is the row of the same bond at exactly ``month + 1``, never its
next row.

**Holdout lock.** A return earned after the development period is not served
until ``results/HOLDOUT_OPENED.json`` holds a complete record that matches the
current settings (see :func:`holdout_opened`), and no settings object can move
the lock later (see :func:`returns_locked`). The one exception is
:func:`published_signal_returns`, which reconciles the data with the publisher's
factor returns and accepts no signal of this study. The lock stops accidents,
not intent: whoever can write that file can open it.

For example, next month's return of every bond-month of the clean panel::

    returns = forward_returns(load_panel())
"""

import hashlib
import json
import logging
from collections.abc import Mapping, Sequence
from pathlib import Path

import polars as pl

from cvml.config import DEFAULT_PATH as SETTINGS_PATH
from cvml.config import Config, Month, load_config
from cvml.data.manifest import check_pinned, default_dir, load_manifest

__all__ = [
    "END_OF_SAMPLE",
    "GAP",
    "GONE",
    "LOCKED",
    "NEXT_MONTH",
    "PUBLISHED_SIGNALS",
    "RETURN_COLUMNS",
    "HoldoutRecordError",
    "RowAccountError",
    "account",
    "default_events",
    "forward_returns",
    "holdout_opened",
    "month_index",
    "next_month_status",
    "published_signal_returns",
    "raw_panel_path",
    "returns_locked",
    "settings_hash",
]

HOLDOUT_RECORD = Path(__file__).resolve().parents[3] / "results" / "HOLDOUT_OPENED.json"
_RECORD_KEYS = ("commit", "opened_at", "approved_by", "settings_hash")
# While the holdout is closed, no return earned after this month is served.
_LAST_OPEN_MONTH = Month(2018, 12)

# What a row's next month holds.
NEXT_MONTH = "next_month"  # the bond has a row one month later
GAP = "gap"  # no row one month later, but a row after that
GONE = "gone"  # no later row at all, before the panel ends
END_OF_SAMPLE = "end_of_sample"  # the row is in the panel's last month
LOCKED = "locked"  # next month is in the closed holdout

RETURN_COLUMNS = ("ret_vw", "ret_vw_bgn", "tret", "rfret")
PUBLISHED_SIGNALS = ("cs", "val_hz", "val_hz_dts", "val_ipr", "val_ipr_dts")

_KEYS = ("cusip", "date", "month")
_log = logging.getLogger(__name__)


class RowAccountError(ValueError):
    """Rows appeared or vanished without a reason."""


class HoldoutRecordError(ValueError):
    """The holdout record is there but does not open the holdout."""


def account(
    step: str, rows_in: int, rows_out: int, dropped: Mapping[str, int] | None = None
) -> None:
    """Log the rows of one step, and raise unless ``rows_in`` = ``rows_out`` + dropped.

    ``step`` names the step in the log and in the error. ``rows_in`` and
    ``rows_out`` are row counts. ``dropped`` maps each reason for leaving out rows
    to its count; without it no row may vanish. Returns nothing. Raises
    :class:`RowAccountError` when rows are unexplained, in either direction.
    """
    dropped = dict(dropped or {})
    _log.info("%s: rows in %d, out %d, dropped %s", step, rows_in, rows_out, dropped)
    unexplained = rows_in - rows_out - sum(dropped.values())
    if unexplained:
        raise RowAccountError(
            f"{step}: {rows_in} rows in, {rows_out} out, dropped {dropped}: "
            f"{unexplained} rows unexplained"
        )


def month_index(column: str = "date") -> pl.Expr:
    """An expression with the month index of a date column.

    ``column`` names a column of dates. The result is the integer ``year * 12 +
    month``, null where the date is null.
    """
    date = pl.col(column)
    return date.dt.year().cast(pl.Int64) * 12 + date.dt.month().cast(pl.Int64)


def settings_hash() -> str:
    """SHA-256 of ``config/study.toml``, as 64 hex digits.

    The holdout record must state this value. Raises :class:`OSError` if the file
    cannot be read.
    """
    return hashlib.sha256(SETTINGS_PATH.read_bytes()).hexdigest()


def holdout_opened() -> bool:
    """Whether the holdout is open: False without a record, True with a good one.

    A good record is ``results/HOLDOUT_OPENED.json``: a JSON object with non-empty
    texts ``commit``, ``opened_at`` and ``approved_by``, and ``settings_hash``, the
    :func:`settings_hash` of the settings as they are now. Any other file at that
    place raises :class:`HoldoutRecordError`.
    """
    try:
        text = HOLDOUT_RECORD.read_bytes()
    except FileNotFoundError:
        return False
    except OSError as error:
        raise HoldoutRecordError(f"{HOLDOUT_RECORD}: cannot be read: {error}") from error
    try:
        record = json.loads(text)
    except ValueError as error:
        raise HoldoutRecordError(f"{HOLDOUT_RECORD}: not valid JSON") from error
    if not isinstance(record, dict):
        raise HoldoutRecordError(f"{HOLDOUT_RECORD}: not a JSON object")
    incomplete = [
        key for key in _RECORD_KEYS if not isinstance(record.get(key), str) or not record[key]
    ]
    if incomplete:
        raise HoldoutRecordError(f"{HOLDOUT_RECORD}: missing or empty: {', '.join(incomplete)}")
    if record["settings_hash"] != settings_hash():
        raise HoldoutRecordError(
            f"{HOLDOUT_RECORD}: made with other settings than config/study.toml has now"
        )
    return True


def returns_locked(month: pl.Expr, config: Config) -> pl.Expr:
    """A boolean expression, true where a return earned in a month must not be served.

    ``month`` is an expression of month indices: the month in which the return is
    earned. ``config`` gives the end of the development period. While the holdout is
    closed, months after that end are locked. Once it is open, none is.

    Raises :class:`HoldoutRecordError` for a bad record, and when the holdout is
    closed and ``config`` ends the development period after December 2018.
    """
    if holdout_opened():
        return pl.lit(False)
    last = config.periods.development.last
    if last > _LAST_OPEN_MONTH:
        raise HoldoutRecordError(
            f"the holdout is closed, so the development period cannot end in "
            f"{last.year}-{last.month:02d}, after "
            f"{_LAST_OPEN_MONTH.year}-{_LAST_OPEN_MONTH.month:02d}"
        )
    return month > last.index


def raw_panel_path() -> Path:
    """Where the raw monthly panel lies in the raw data folder.

    The file need not exist. Raises :class:`~cvml.data.manifest.ManifestError` for a
    malformed manifest.
    """
    return default_dir() / load_manifest()["main_panel_2026.parquet"].path


def _read_columns(path: Path, columns: Sequence[str]) -> pl.DataFrame:
    """Only ``columns`` of a parquet file; text as strings, NaN as missing."""
    table = pl.read_parquet(path, columns=list(columns))
    return table.with_columns(
        pl.col(pl.Categorical).cast(pl.String), pl.selectors.float().fill_nan(None)
    )


def forward_returns(panel: pl.DataFrame, config: Config | None = None) -> pl.DataFrame:
    """The return of the month after each row, one output row per input row.

    ``panel`` needs ``cusip``, ``date``, ``ret_vw``, ``ret_vw_bgn``, ``tret``,
    ``rfret`` and ``ret_type``, with one row per bond-month. Pass the whole panel
    and filter the result: a bond that defaults next month has an ineligible next
    row, and leaving that row out would lose its loss. ``config`` defaults to the
    settings file.

    Returns ``cusip``, ``date``, ``month`` (of the row), ``status`` and, from the
    row one month later, ``next_ret_vw``, ``next_ret_vw_bgn``, ``next_tret``,
    ``next_rfret`` (decimals per month) and ``next_ret_type``. Sorted by ``cusip``
    and ``month``.

    ``status`` is :data:`NEXT_MONTH`, :data:`GAP`, :data:`GONE`,
    :data:`END_OF_SAMPLE` or :data:`LOCKED`. The ``next_`` columns are null unless
    it is ``next_month``; they can also be null where the publisher left that row's
    value empty.

    Raises :class:`ValueError` for a missing ``cusip`` or ``date`` or a repeated
    bond-month, and :class:`HoldoutRecordError` as :func:`returns_locked` does.
    """
    config = config or load_config()
    carried = (*RETURN_COLUMNS, "ret_type")
    joined = _join_next(panel, carried)
    locked = returns_locked(pl.col("month") + 1, config)
    result = joined.select(
        *_KEYS,
        status=pl.when(locked).then(pl.lit(LOCKED)).otherwise("status"),
        **{
            f"next_{name}": pl.when(locked).then(None).otherwise(f"next_{name}") for name in carried
        },
    )
    _log_statuses("forward_returns", result)
    return result


def next_month_status(panel: pl.DataFrame) -> pl.DataFrame:
    """Whether each bond-month has a row one month later, over the whole period.

    ``panel`` needs ``cusip`` and ``date``, with one row per bond-month; other
    columns are ignored. Returns ``cusip``, ``date``, ``month`` and ``status``, one
    row per input row, sorted by ``cusip`` and ``month``. ``status`` is one of:

    - ``next_month`` (:data:`NEXT_MONTH`): the bond has a row one month later;
    - ``gap`` (:data:`GAP`): no row one month later, but a later one;
    - ``gone`` (:data:`GONE`): no later row, though the panel goes on;
    - ``end_of_sample`` (:data:`END_OF_SAMPLE`): the row is in the panel's last month.

    It says nothing about returns, so the holdout lock does not apply and
    :data:`LOCKED` never occurs. Raises :class:`ValueError` for a missing ``cusip``
    or ``date`` or a repeated bond-month.
    """
    return _join_next(panel, ()).select(*_KEYS, "status")


def published_signal_returns(
    signals: str | Sequence[str], path: Path | None = None
) -> pl.DataFrame:
    """The publisher's own signals with next month's return, over the **whole** period.

    For the reconciliation with the publisher's factor returns only; the holdout
    lock does not apply. ``signals`` is one name or several of
    :data:`PUBLISHED_SIGNALS`, each once. ``path`` is the monthly panel file, by
    default the pinned one in the raw data folder. The signals are read from that
    file, so that no signal of this study can be handed in.

    Returns ``cusip``, ``date``, ``month``, ``sze``, ``mcap_e`` (market values,
    million dollars), the signals, ``status`` (see :func:`next_month_status`),
    ``next_ret_vw``, ``next_tret`` and ``next_rfret`` (decimals per month).

    Raises :class:`ValueError` for any other or a repeated name, or a repeated
    bond-month in the file.
    """
    names = [signals] if isinstance(signals, str) else list(signals)
    refused = [name for name in names if name not in PUBLISHED_SIGNALS]
    if refused or not names or len(set(names)) != len(names):
        raise ValueError(
            f"signals must be distinct names among {', '.join(PUBLISHED_SIGNALS)}, got {names}"
        )
    returns = ("ret_vw", "tret", "rfret")
    sizes = ("sze", "mcap_e")
    if path is None:
        path = raw_panel_path()
        check_pinned(path)
    panel = _read_columns(path, ["cusip", "date", *sizes, *names, *returns])
    joined = _join_next(panel, returns, keep=(*sizes, *names))
    result = joined.select(*_KEYS, *sizes, *names, "status", *(f"next_{name}" for name in returns))
    _log_statuses("published_signal_returns", result)
    return result


def default_events(panel: pl.DataFrame, config: Config | None = None) -> pl.DataFrame:
    """Every default, and whether a month-to-month return reaches it.

    ``panel`` needs ``cusip``, ``date`` and ``ret_type``, with one row per
    bond-month. ``config`` gives the return type of a bond that is not in default.

    Returns ``cusip``, ``date``, ``month`` and ``reason``, one row per
    ``default_evnt`` bond-month, sorted by ``cusip`` and ``month``. ``reason`` is
    ``reached`` (the bond was not in default one month earlier),
    ``previous_not_standard``, ``no_row_month_before`` or ``first_row``.

    Raises :class:`ValueError` for a missing ``cusip`` or ``date`` or a repeated
    bond-month.
    """
    standard = (config or load_config()).universe.eligible_ret_type
    rows = _keyed(panel, ("ret_type",))
    before = rows.select("cusip", month=pl.col("month") + 1, previous="ret_type")
    joined = rows.join(before, on=["cusip", "month"], how="left", validate="1:1")
    account("default_events: previous month", rows.height, joined.height)
    reason = (
        pl.when(pl.col("previous") == standard)
        .then(pl.lit("reached"))
        .when(pl.col("previous").is_not_null())
        .then(pl.lit("previous_not_standard"))
        .when(pl.col("month") > pl.col("first_month"))
        .then(pl.lit("no_row_month_before"))
        .otherwise(pl.lit("first_row"))
    )
    return (
        joined.with_columns(first_month=pl.col("month").min().over("cusip"))
        .filter(pl.col("ret_type") == "default_evnt")
        .select(*_KEYS, reason=reason)
        .sort("cusip", "month")
    )


def _keyed(panel: pl.DataFrame, columns: Sequence[str]) -> pl.DataFrame:
    """``cusip``, ``date``, ``month`` and ``columns``, with one row per bond-month."""
    rows = panel.select(
        pl.col("cusip").cast(pl.String), "date", *columns, month=month_index("date")
    )
    if rows.select(pl.any_horizontal(pl.col("cusip", "date").is_null()).any()).item():
        raise ValueError("cusip or date is missing in some rows")
    repeated = rows.height - rows.select("cusip", "month").n_unique()
    if repeated:
        raise ValueError(f"{repeated} rows repeat a bond-month")
    return rows


def _join_next(
    panel: pl.DataFrame, carried: Sequence[str], keep: Sequence[str] = ()
) -> pl.DataFrame:
    """Each row with ``status`` and the ``next_`` values of the row at ``month + 1``.

    Knows nothing of the holdout lock: every caller decides what may leave.
    """
    rows = _keyed(panel, list(dict.fromkeys((*carried, *keep))))
    later = rows.select(
        "cusip",
        month=pl.col("month") - 1,
        found=pl.lit(True),
        **{f"next_{name}": pl.col(name) for name in carried},
    )
    joined = rows.join(later, on=["cusip", "month"], how="left", validate="1:1")
    account("next month join", rows.height, joined.height)
    status = (
        pl.when(pl.col("found"))
        .then(pl.lit(NEXT_MONTH))
        .when(pl.col("month") == pl.col("month").max())
        .then(pl.lit(END_OF_SAMPLE))
        .when(pl.col("month") < pl.col("month").max().over("cusip"))
        .then(pl.lit(GAP))
        .otherwise(pl.lit(GONE))
    )
    return joined.with_columns(status=status).sort("cusip", "month")


def _log_statuses(step: str, result: pl.DataFrame) -> None:
    counts = dict(result.group_by("status").len().sort("status").iter_rows())
    _log.info("%s: %d rows, by status %s", step, result.height, counts)
