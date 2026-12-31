"""The five figures of the paper, drawn from the result tables.

::

    python -m cvml.figures [--pdf FOLDER]

reads ``results/dev`` and, once it holds tables, ``results/holdout``, and writes
``cumulative.svg``, ``gaps.svg``, ``sharpe_parts.svg``, ``depth.svg`` and
``parts_by_period.svg`` into ``results/figures``. ``--pdf`` writes them as PDF
too, into a folder outside the repository.

Each figure is a function from tables to a matplotlib figure. A table is given
once per period, ``{"development": frame}`` or with ``"holdout"`` beside it, and
:func:`render` makes the file::

    tables = {"development": pl.read_csv("results/dev/comparison.csv")}
    Path("gaps.svg").write_bytes(render(gaps(tables)))

The same tables give the same bytes, the text of an SVG stays text, and lines,
markers and hatches tell the series apart without colour.
"""

import argparse
import io
import logging
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
from matplotlib import style
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

from cvml.config import load_config
from cvml.evaluate.main_result import TARGET_VOLATILITY

__all__ = [
    "cumulative",
    "depth",
    "gaps",
    "main",
    "parts_by_period",
    "render",
    "sharpe_parts",
]

# One table by period, in the order of :data:`_FOLDERS`.
Tables = Mapping[str, pl.DataFrame]

_REPOSITORY = Path(__file__).resolve().parents[2]
_FOLDERS = {"development": "dev", "holdout": "holdout"}
_UNIVERSES = {"ig": "Investment grade", "hy": "High yield"}
_MODELS = {"l0": "L0\nOLS", "l1": "L1\nridge", "m1": "M1\nXGBoost", "m2": "M2\nneural net"}

_INK, _MUTED, _BLUE, _ORANGE = "#191919", "#666666", "#257de0", "#f47230"
# The parts of a return, in the order they are stacked: column, name, colour, hatch.
_PARTS = (
    ("carry", "carry", _BLUE, ""),
    ("spread_change", "spread change", _ORANGE, "///"),
    ("default_missing", "defaults, distress, missing spread", "#00b894", "\\\\\\"),
    ("unexplained", "unexplained", "#f2a600", "..."),
    ("costs", "trading costs", "#ee7fac", "xxx"),
)
# The primary gap and its repeats: ``setting`` and ``bonds`` of the row, and its name.
_GAPS = (
    ("main", "all", "primary"),
    ("main", "published", "bonds with published signals"),
    ("next_month", "all", "return from the next month"),
    ("equal_weights", "all", "equal weights"),
    ("non_callable", "all", "non-callable bonds"),
    ("same_rating_flag", "all", "without IG/HY switches"),
)

# Everything a figure looks like, whatever the settings of the machine. ``default``
# first: no file of the user changes the output.
_STYLE: list[str | dict[str, Any]] = [
    "default",
    {
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": "#e4e4e4",
        "text.color": _INK,
        "legend.frameon": False,
        "hatch.linewidth": 0.6,
        # Text stays text, and the ids in the file do not change between runs.
        "svg.fonttype": "none",
        "svg.hashsalt": "cvml",
        "pdf.fonttype": 42,
    },
]


@style.context(_STYLE)
def render(figure: Figure, kind: str = "svg") -> bytes:
    """The bytes of ``figure`` as a file without a date; ``kind`` is ``svg`` or ``pdf``."""
    buffer = io.BytesIO()
    undated = {"svg": "Date", "pdf": "CreationDate"}[kind]
    figure.savefig(buffer, format=kind, metadata={undated: None})
    return buffer.getvalue()


@style.context(_STYLE)
def cumulative(monthly: Tables, main: Tables) -> Figure:
    """Cumulative net return of L1 and M1 at equal risk, per universe.

    ``monthly`` holds ``monthly_long_short.csv`` and ``main`` holds ``main.csv``.
    Each portfolio is scaled to the same yearly volatility, with one factor for
    each period, and the monthly returns are added up. With a holdout, its
    start is marked.

    The tables are given by period, with the keys ``development`` and ``holdout``.
    """
    _need(monthly, "monthly_long_short", "universe", "bonds", "model", "month", "ret")
    _need(main, "main", "universe", "bonds", "model", "leverage_for_target_volatility")
    figure = Figure(figsize=(9, 3.8), layout="constrained")
    axes = figure.subplots(1, 2, sharey=True)
    lines = {
        "l1": {"label": "L1, ridge", "color": _ORANGE, "linestyle": "--", "marker": "s"},
        "m1": {"label": "M1, XGBoost", "color": _BLUE, "linestyle": "-", "marker": "o"},
    }
    for ax, (universe, title) in zip(axes, _UNIVERSES.items(), strict=True):
        for model, look in lines.items():
            months, returns = [], []
            for period in _periods(monthly):
                name = f"{_FOLDERS[period]}/monthly_long_short.csv"
                held = monthly[period].filter(universe=universe, bonds="all", model=model)
                if held.is_empty():
                    raise ValueError(f"{name}: no month of {universe} {model}")
                held = held.sort("month")
                scale = _row(
                    main[period],
                    f"{_FOLDERS[period]}/main.csv",
                    universe=universe,
                    bonds="all",
                    model=model,
                )["leverage_for_target_volatility"]
                # A month's point is at its end.
                months += [_years(text) + 1 / 12 for text in held["month"]]
                returns += (held["ret"].to_numpy() * scale * 100).tolist()
            ax.plot(months, np.cumsum(returns), linewidth=1.5, markevery=12, markersize=4, **look)
        ax.axhline(0, color=_MUTED, linewidth=0.8)
        ax.set_title(title)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        _mark_holdout(ax, monthly)
    axes[0].set_ylabel(
        f"Sum of monthly net returns, %\n(scaled to {TARGET_VOLATILITY:.0%} yearly volatility)"
    )
    figure.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=2)
    return figure


@style.context(_STYLE)
def gaps(comparison: Tables) -> Figure:
    """The primary gap, M1 minus L1 in net Sharpe ratio, and its repeats.

    ``comparison`` holds ``comparison.csv``. Each row of each period is drawn
    with its 95% interval; a row without numbers says how many months it has.

    The tables are given by period, with the keys ``development`` and ``holdout``.
    """
    columns = ("universe", "arm", "against", "setting", "bonds", "n_months")
    _need(comparison, "comparison", *columns, "difference", "ci_low", "ci_high")
    periods = _periods(comparison)
    figure = Figure(figsize=(9, 0.8 + 2.2 * len(periods)), layout="constrained")
    axes = figure.subplots(len(periods), 2, sharex=True, sharey=True, squeeze=False)
    config = load_config()
    for line, period in zip(axes, periods, strict=True):
        span = getattr(config.periods, period)
        expected = span.last.index - span.first.index + 1
        for ax, (universe, title) in zip(line, _UNIVERSES.items(), strict=True):
            for position, (setting, bonds, _) in enumerate(_GAPS):
                row = _row(
                    comparison[period],
                    f"{_FOLDERS[period]}/comparison.csv",
                    universe=universe,
                    arm="m1",
                    against="l1",
                    setting=setting,
                    bonds=bonds,
                )
                if row["difference"] is None:
                    ax.text(
                        0.5,
                        position,
                        f"too few bonds ({row['n_months']} of {expected} months)",
                        transform=ax.get_yaxis_transform(),
                        horizontalalignment="center",
                        verticalalignment="center",
                        color=_MUTED,
                        backgroundcolor="white",
                    )
                    continue
                value = float(row["difference"])
                ax.errorbar(
                    value,
                    position,
                    xerr=[[value - float(row["ci_low"])], [float(row["ci_high"]) - value]],
                    color=_INK,
                    marker="D" if position == 0 else "o",
                    markerfacecolor=_INK if position == 0 else "white",
                    markersize=5,
                    linewidth=1.2,
                    capsize=3,
                )
            ax.axvline(0, color=_MUTED, linewidth=0.8, linestyle="--")
            ax.set_title(f"{title}, {period} {span.first.year}-{span.last.year}")
    axes[0, 0].set_yticks(range(len(_GAPS)), [name for *_, name in _GAPS])
    axes[0, 0].set_ylim(len(_GAPS) - 0.5, -0.5)
    figure.supxlabel(
        "Yearly net Sharpe ratio of M1 (XGBoost) minus that of L1 (ridge), with 95% interval",
        fontsize=9,
    )
    return figure


@style.context(_STYLE)
def sharpe_parts(main: Tables) -> Figure:
    """The net Sharpe ratio of each model, split into the parts of its return.

    ``main`` holds ``main.csv``. The parts above and below zero are stacked, and
    a diamond marks their sum, the Sharpe ratio.

    The tables are given by period, with the keys ``development`` and ``holdout``.
    """
    columns = [column for column, *_ in _PARTS]
    _need(main, "main", "universe", "bonds", "model", "sharpe", *columns)
    periods = _periods(main)
    figure = Figure(figsize=(9, 1 + 2.7 * len(periods)), layout="constrained")
    axes = figure.subplots(len(periods), 2, sharey=True, squeeze=False)
    positions = np.arange(len(_MODELS))
    for line, period in zip(axes, periods, strict=True):
        for ax, (universe, title) in zip(line, _UNIVERSES.items(), strict=True):
            rows = [
                _row(
                    main[period],
                    f"{_FOLDERS[period]}/main.csv",
                    universe=universe,
                    bonds="all",
                    model=model,
                )
                for model in _MODELS
            ]
            tops = _stack(ax, positions, rows, "sharpe", scale=1)
            for position, top, row in zip(positions, tops, rows, strict=True):
                ax.annotate(
                    f"net {row['sharpe']:.2f}",
                    (position, top),
                    xytext=(0, 2),
                    textcoords="offset points",
                    horizontalalignment="center",
                    fontsize=8,
                )
            ax.margins(y=0.1)
            ax.set_xticks(positions, _MODELS.values())
            ax.set_title(f"{title}, {period}")
        line[0].set_ylabel("Yearly net Sharpe ratio")
    _part_legend(figure, "net Sharpe ratio")
    return figure


@style.context(_STYLE)
def depth(chosen: Tables) -> Figure:
    """The chosen tree depth of M1 over time, above the median spread.

    ``chosen`` holds ``chosen_settings.csv``. A bar spans the depths chosen at a
    date that was tuned more than once: the noise of the choice. A date in both
    periods is drawn once, with the values of the development period.

    The tables are given by period, with the keys ``development`` and ``holdout``.
    """
    _need(chosen, "chosen_settings", "universe", "date", "run", "depth", "median_cs")
    table = pl.concat(
        [
            chosen[period].select(
                pl.col("universe", "date", "run").cast(pl.String),
                pl.col("depth", "median_cs").cast(pl.Float64),
            )
            for period in _periods(chosen)
        ]
    )
    # The rows of the settings chosen once have no date.
    table = table.filter(pl.col("date").is_not_null()).unique(
        ["universe", "date", "run"], keep="first", maintain_order=True
    )
    figure = Figure(figsize=(9, 5), layout="constrained")
    axes = figure.subplots(2, 2, sharex=True, height_ratios=[3, 2])
    # One scale for the depths. The spreads of the two universes are far apart.
    axes[0, 1].sharey(axes[0, 0])
    for (upper, lower), (universe, title) in zip(axes.T, _UNIVERSES.items(), strict=True):
        here = table.filter(universe=universe).sort("date", "run")
        retuned = here.filter(run="retuned")
        if retuned.is_empty():
            raise ValueError(f"chosen_settings.csv: no retuned setting of {universe}")
        times = [_years(text) for text in retuned["date"]]
        upper.plot(times, retuned["depth"], color=_BLUE, marker="o", markersize=4, label="chosen")
        repeats = here.filter(pl.col("run") != "retuned")
        if not repeats.is_empty():
            spans = (
                here.filter(pl.col("date").is_in(repeats["date"].implode()))
                .group_by("date", maintain_order=True)
                .agg(low=pl.col("depth").min(), high=pl.col("depth").max())
            )
            upper.vlines(
                [_years(text) for text in spans["date"]],
                spans["low"],
                spans["high"],
                color=_INK,
                alpha=0.35,
                linewidth=5,
                label="range at a date tuned three times",
            )
            upper.plot(
                [_years(text) for text in repeats["date"]],
                repeats["depth"],
                linestyle="none",
                marker="x",
                color=_INK,
                label="repeats (other folds and search seed)",
            )
        lower.plot(times, retuned["median_cs"] * 100, color=_INK, linewidth=1.5)
        lower.set_ylim(bottom=0)
        upper.set_title(title)
        upper.margins(y=0.12)  # room for the holdout's name above the depths
        lower.xaxis.set_major_locator(MaxNLocator(integer=True))
        _mark_holdout(upper, chosen)
        _mark_holdout(lower, chosen, named=False)
    axes[0, 0].set_ylabel("Chosen tree depth of M1")
    axes[1, 0].set_ylabel("Median spread, %")
    figure.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside lower center", ncols=3)
    return figure


@style.context(_STYLE)
def parts_by_period(decomposition: Tables) -> Figure:
    """The parts of each model's yearly net return, by window of each period.

    ``decomposition`` holds ``decomposition.csv``. A window is every month of a
    period, a crisis, or the months outside the crises.

    The tables are given by period, with the keys ``development`` and ``holdout``.
    """
    columns = [column for column, *_ in _PARTS]
    _need(decomposition, "decomposition", "universe", "arm", "period", "total", *columns)
    figure = Figure(figsize=(10, 6.5), layout="constrained")
    axes = figure.subplots(2, 1, sharex=True, sharey=True)
    for ax, (universe, title) in zip(axes, _UNIVERSES.items(), strict=True):
        rows, positions, ticks, groups = [], [], [], []
        start = 0.0
        for period in _periods(decomposition):
            name = f"{_FOLDERS[period]}/decomposition.csv"
            here = decomposition[period].filter(universe=universe)
            if here.is_empty():
                raise ValueError(f"{name}: no row of {universe}")
            for window in here["period"].unique(maintain_order=True):
                for number, model in enumerate(_MODELS):
                    rows.append(
                        _row(
                            decomposition[period],
                            name,
                            universe=universe,
                            arm=model,
                            period=window,
                        )
                    )
                    positions.append(start + number)
                    ticks.append(model.upper())
                label = {"all": "all months", "other": "other months"}.get(window, window)
                groups.append((start + (len(_MODELS) - 1) / 2, f"{label}\n{period}"))
                start += len(_MODELS) + 1
        _stack(ax, np.array(positions), rows, "total", scale=100)
        ax.set_xticks(positions, ticks, fontsize=7)
        ax.set_title(title)
        ax.set_ylabel("Mean net return per year, %")
        ax.grid(False, axis="x")
    for centre, label in groups:
        axes[1].annotate(
            label,
            (centre, 0),
            xycoords=("data", "axes fraction"),
            xytext=(0, -16),
            textcoords="offset points",
            horizontalalignment="center",
            verticalalignment="top",
        )
    _part_legend(figure, "net return")
    return figure


def _stack(
    ax: Axes, positions: np.ndarray, rows: Sequence[Mapping[str, Any]], total: str, *, scale: float
) -> np.ndarray:
    """A bar per row: its parts above zero upwards, those below downwards, and their sum.

    Gives back the top of each bar.
    """
    above, below = np.zeros(len(rows)), np.zeros(len(rows))
    for column, name, colour, hatch in _PARTS:
        values = np.array([row[column] for row in rows], dtype=float) * scale
        bottom = np.where(values >= 0, above, below)
        ax.bar(
            positions,
            values,
            bottom=bottom,
            width=0.7,
            color=colour,
            hatch=hatch,
            edgecolor=_INK,
            linewidth=0.5,
            label=name,
        )
        above += np.maximum(values, 0)
        below += np.minimum(values, 0)
    ax.plot(
        positions,
        [row[total] * scale for row in rows],
        linestyle="none",
        marker="D",
        markersize=5,
        markerfacecolor=_INK,
        markeredgecolor="white",
    )
    ax.axhline(0, color=_INK, linewidth=0.8)
    return above


def _part_legend(figure: Figure, total: str) -> None:
    handles, labels = figure.axes[0].get_legend_handles_labels()
    diamond = Line2D([], [], linestyle="none", marker="D", color=_INK)
    figure.legend([*handles, diamond], [*labels, total], loc="outside lower center", ncols=3)


def _mark_holdout(ax: Axes, tables: Tables, *, named: bool = True) -> None:
    """A line where the holdout's returns start, if there is a holdout."""
    if "holdout" not in tables:
        return
    first = load_config().periods.holdout.first
    start = first.year + (first.month - 1) / 12
    ax.axvline(start, color=_INK, linewidth=1, linestyle=":")
    if not named:
        return
    ax.annotate(
        "holdout",
        (start, 1),
        xycoords=("data", "axes fraction"),
        xytext=(3, -2),
        textcoords="offset points",
        verticalalignment="top",
        fontsize=8,
    )


def _years(month: str) -> float:
    """Where the start of the month ``YYYY-MM`` is on an axis of years."""
    year, _, number = month.partition("-")
    return int(year) + (int(number) - 1) / 12


def _periods(tables: Tables) -> list[str]:
    return [period for period in _FOLDERS if period in tables]


def _need(tables: Tables, name: str, *columns: str) -> None:
    unknown = [period for period in tables if period not in _FOLDERS]
    if unknown or not tables:
        given = f"unknown period {', '.join(unknown)}" if unknown else "no table"
        raise ValueError(f"{name}.csv: {given}; the periods are {' and '.join(_FOLDERS)}")
    for period, table in tables.items():
        missing = [column for column in columns if column not in table.columns]
        if missing:
            raise ValueError(f"{_FOLDERS[period]}/{name}.csv: no column {', '.join(missing)}")


def _row(table: pl.DataFrame, name: str, **keys: str) -> dict[str, Any]:
    """The one row of ``table`` with these values."""
    found = table.filter(**keys)
    if found.height != 1:
        wanted = ", ".join(f"{key}={value}" for key, value in keys.items())
        raise ValueError(f"{name}: {found.height} rows with {wanted}, expected 1")
    return found.row(0, named=True)


# The tables each figure reads, in the order of its arguments.
_FIGURES: dict[str, tuple[Callable[..., Figure], tuple[str, ...]]] = {
    "cumulative": (cumulative, ("monthly_long_short", "main")),
    "gaps": (gaps, ("comparison",)),
    "sharpe_parts": (sharpe_parts, ("main",)),
    "depth": (depth, ("chosen_settings",)),
    "parts_by_period": (parts_by_period, ("decomposition",)),
}


def _read(results: Path) -> dict[str, dict[str, pl.DataFrame]]:
    """Every table the figures read, by name and then period.

    The holdout is read once any of those tables is there, and then all of them
    must be.
    """
    names = dict.fromkeys(name for _, needed in _FIGURES.values() for name in needed)
    found: dict[str, dict[str, pl.DataFrame]] = {name: {} for name in names}
    for period, folder in _FOLDERS.items():
        files = {name: results / folder / f"{name}.csv" for name in names}
        if period == "holdout" and not any(path.exists() for path in files.values()):
            continue
        for name, path in files.items():
            if not path.exists():
                raise FileNotFoundError(f"missing table: {path}")
            found[name][period] = pl.read_csv(path, infer_schema_length=None)
    return found


def main(argv: Sequence[str] | None = None, *, root: Path = _REPOSITORY) -> int:
    """Write the five figures into ``results/figures``.

    ``argv`` are the arguments, none or ``--pdf FOLDER``. ``root`` is the folder that
    holds ``results``, for tests. Every figure is drawn before the first file is written.
    """
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    # Writing a PDF logs every table of the font.
    logging.getLogger("fontTools").setLevel(logging.WARNING)
    parser = argparse.ArgumentParser(prog="python -m cvml.figures")
    parser.add_argument(
        "--pdf",
        type=Path,
        metavar="FOLDER",
        help="also write the figures as PDF into this folder, outside the repository",
    )
    pdf = parser.parse_args(argv).pdf
    if pdf and pdf.resolve().is_relative_to(root.resolve()):
        parser.error(f"--pdf: {pdf} is inside the repository")

    tables = _read(root / "results")
    drawn = {
        name: draw(*(tables[table] for table in needed))
        for name, (draw, needed) in _FIGURES.items()
    }
    targets = [("svg", root / "results" / "figures")] + ([("pdf", pdf)] if pdf else [])
    for kind, folder in targets:
        folder.mkdir(parents=True, exist_ok=True)
        for name, figure in drawn.items():
            path = folder / f"{name}.{kind}"
            path.write_bytes(render(figure, kind))
            logging.getLogger(__name__).info("wrote %s", path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
