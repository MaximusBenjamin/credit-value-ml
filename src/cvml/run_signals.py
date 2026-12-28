"""The long run that makes the signals of the study, as stages of completion marks. ::

    python -m cvml.run_signals [--period development] [--month 2007-12 ...]

It runs in a box job started with ``--gpu --heavy``, from ``$CVML_OUT`` and
``$CVML_COMMIT``. Each stage is one :func:`cvml.supervise.supervise` call with its
own root ``$CVML_OUT/run/<stage>``, in this order:

``inputs``
    One unit, ``inputs``, with the tables ``keys`` (who and when), ``target``
    (``y`` and ``cs``), ``tree`` and ``linear``. Each has one row per panel row,
    every month and both universes, in panel order. None holds a return. Every
    worker reads it.
``signals``
    One unit ``l0/month/<universe>/<YYYY-MM>`` per universe and formation month,
    with ``scores`` (``cusip``, ``assignment``, ``fold``, ``seed``,
    ``predicted``; L0 is fitted within the month, so the first two are empty)
    and ``signal`` (``cusip``, ``month``, ``signal``: actual minus predicted).
``tune-l1``, then ``tune-m1`` beside ``tune-m2``
    One unit per trial of every study of :func:`studies`, as
    :func:`cvml.models.tune.tune` writes it. M2's Huber threshold comes from L1's
    finished study of the same universe and date.
``signals-l1`` and ``signals-m1`` beside ``signals-m2``
    One unit ``<model>/<a or b>/<universe>/<YYYY-MM>`` with the same two tables as
    L0, made with the chosen settings of the retuning date of the month. Under
    protocol B a month is fitted by itself; under protocol A one fit serves every
    formation month of a year.

The CPU stages run their studies and fits side by side on ``$CVML_THREADS``
processes, which map one copy of the model's inputs from a temporary folder of
the worker. The net runs on the GPU, one unit at a time.

It then writes to ``$CVML_OUT/results/dev`` (``holdout``) the file
``signals.json``, which names the root and key of every stage, and ``fit.csv``.
Later commands read both from ``results/`` in the repository, through
:func:`load_signals`, :func:`load_inputs` and :func:`stage`, and take the period
from :func:`add_period_argument`.

A month is a month index, ``year * 12 + month``. A month here is the formation
month: the signal is made in it and the return comes in the month after.

``--month`` computes only those formation months. ``signals.json`` then does not
say which: :func:`load_signals` asks for all months unless it is told the same.
"""

import argparse
import contextlib
import hashlib
import json
import logging
import multiprocessing
import os
import sys
import tempfile
import time
import tomllib
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import asdict, dataclass, replace
from functools import cache
from pathlib import Path, PurePosixPath
from typing import Any, NamedTuple

import numpy as np
import polars as pl
from numpy.typing import NDArray

from cvml.checkpoint import Key, load_unit, read_mark, write_unit
from cvml.config import Config, load_config
from cvml.data import calendar, equity, manifest, panel
from cvml.features import build
from cvml.models import common, linear, tune
from cvml.models.protocol import protocol_a, protocol_b
from cvml.supervise import Task, Unit, pool_map, read_task, supervise

__all__ = [
    "MODELS",
    "PERIODS",
    "Inputs",
    "add_period_argument",
    "check_period",
    "fit_table",
    "formation_months",
    "load_inputs",
    "load_signals",
    "main",
    "month_index",
    "month_text",
    "results_dir",
    "run",
    "signal_units",
    "stage",
    "studies",
    "tuning_units",
]

PERIODS = ("development", "holdout")
UNIVERSES = ("ig", "hy")
# The tuned models, L1 first: M2 takes its Huber threshold from L1's studies.
MODELS: tuple[common.ModelName, ...] = ("l1", "m1", "m2")
LISTINGS = ("signals.json", "variants.json")

_FOLDERS = {"development": "dev", "holdout": "holdout"}
# L0 is fitted within the month, so it has no protocol.
_L0_PROTOCOL = "month"
_PROTOCOLS = ("a", "b")
_INPUTS = "inputs"
_SIGNALS = "signals"
# The columns of a trust check are log spreads, their losses and signals near zero.
_SIGNAL_TOLERANCE = 1e-6
_SCORES = {
    "row": pl.Int64,
    "assignment": pl.Int64,
    "fold": pl.Int64,
    "seed": pl.Int64,
    "predicted": pl.Float64,
}
# Set to 1 before a pool starts: otherwise each of its processes starts a thread
# for every core.
_THREADS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "POLARS_MAX_THREADS")
_REPOSITORY = Path(__file__).resolve().parents[2]
_WORKER = (sys.executable, "-m", "cvml.run_signals")

_log = logging.getLogger(__name__)

Floats = NDArray[np.float64]


@dataclass(frozen=True)
class Inputs:
    """The tables of stage ``inputs``, each with one row per panel row, in panel order.

    ``keys`` says who and when (the columns :data:`cvml.models.tune.KEY_COLUMNS`),
    ``target`` has ``y``, what the models are fitted to, and ``cs``, the spread, and
    ``tree`` and ``linear`` are the inputs of the two kinds of model, as
    :func:`cvml.features.build.tree_inputs` and
    :func:`~cvml.features.build.linear_inputs` make them.
    """

    keys: pl.DataFrame  # the columns of tune.KEY_COLUMNS
    target: pl.DataFrame  # y and cs
    tree: pl.DataFrame  # build.tree_inputs
    linear: pl.DataFrame  # build.linear_inputs


# --- the period and where results go -----------------------------------------


def check_period(period: str) -> str:
    """``period`` as given, ``development`` or ``holdout``.

    Raises :class:`ValueError` for another word, and
    :class:`~cvml.data.calendar.HoldoutRecordError` for the holdout while it is
    locked.
    """
    if period not in PERIODS:
        raise ValueError(f"unknown period: {period!r}")
    if period == "holdout" and not calendar.holdout_opened():
        raise calendar.HoldoutRecordError(
            "the holdout is locked: there is no record that opens it, so --period holdout "
            "is refused"
        )
    return period


def add_period_argument(parser: argparse.ArgumentParser) -> None:
    """Give ``parser`` the option ``--period``.

    It takes ``development`` (the default) or ``holdout``, refused while the holdout
    is locked.
    """

    def period(text: str) -> str:
        try:
            return check_period(text)
        except ValueError as error:
            raise argparse.ArgumentTypeError(str(error)) from error

    parser.add_argument(
        "--period",
        type=period,
        default="development",
        metavar="{development,holdout}",
        help="the return months to work on (default: development)",
    )


def results_dir(period: str, job_dir: Path | None = None) -> Path:
    """Where results of a period are written: ``<job>/results/dev`` or ``.../holdout``.

    ``period`` is ``development`` or ``holdout``. ``job_dir`` is ``$CVML_OUT`` when
    not given. Outside a job it is the repository. Raises what :func:`check_period`
    raises.
    """
    folder = _FOLDERS[check_period(period)]
    if job_dir is None:
        job_dir = Path(os.environ.get("CVML_OUT") or _REPOSITORY)
    return job_dir / "results" / folder


def month_text(month: int) -> str:
    """``YYYY-MM`` of a month index ``month``."""
    year, number = divmod(month - 1, 12)
    return f"{year}-{number + 1:02d}"


def month_index(text: str) -> int:
    """The month index, ``year * 12 + month``, of ``text`` written ``YYYY-MM``.

    Raises :class:`ValueError` for anything else.
    """
    year, _, number = text.partition("-")
    if len(year) != 4 or len(number) != 2 or not (year + number).isdigit():
        raise ValueError(f"not a month YYYY-MM: {text!r}")
    if not 1 <= int(number) <= 12:
        raise ValueError(f"not a month YYYY-MM: {text!r}")
    return int(year) * 12 + int(number)


def formation_months(period: str, config: Config | None = None) -> list[int]:
    """The months in which signals are made: each one before a return month.

    ``period`` is ``development`` or ``holdout`` and ``config`` defaults to the
    settings file. Returns month indices in order. Raises :class:`ValueError` for
    another period.
    """
    config = config or load_config()
    if period not in PERIODS:
        raise ValueError(f"unknown period: {period!r}")
    returns = getattr(config.periods, period)
    return list(range(returns.first.index - 1, returns.last.index))


# --- the units ----------------------------------------------------------------


def studies(
    model: common.ModelName,
    period: str,
    config: Config | None = None,
    months: Iterable[int] | None = None,
) -> list[tune.Study]:
    """The tuning studies of a model: every retuning date its signals use, IG first.

    ``model`` is ``l1``, ``m1`` or ``m2`` and ``period`` is ``development`` or
    ``holdout``. ``config`` defaults to the settings file. ``months`` are some of the
    formation months of ``period``; all of them when not given. A date is used by
    protocol B (the latest retuning month) or protocol A (the January of the year).
    M2 has the pseudo-Huber loss; its threshold comes from L1's study of the same
    date and is not set here. Returns :class:`~cvml.models.tune.Study` objects.
    Raises :class:`ValueError` for months outside the period.
    """
    config = config or load_config()
    dates = sorted(
        {
            common.retuning_date(month, protocol, config)
            for month in _months(period, config, months)
            for protocol in ("a", "b")
        }
    )
    loss: common.Loss = "huber" if model == "m2" else "squared"
    return [
        tune.Study(model, model, universe, date, loss=loss)
        for universe in UNIVERSES
        for date in dates
    ]


def tuning_units(
    model: common.ModelName,
    period: str,
    config: Config | None = None,
    months: Iterable[int] | None = None,
) -> list[str]:
    """The unit names of the tuning of a model, study by study.

    A name is ``<model>/<universe>/<retuning month>/trial-<nnn>``. ``model`` is a
    tuned model, ``period`` is ``development`` or ``holdout``, ``config`` defaults to
    the settings file and ``months`` are some formation months of the period; all of
    them when not given. Raises as :func:`studies` does.
    """
    config = config or load_config()
    return [
        study.unit_name(trial)
        for study in studies(model, period, config, months)
        for trial in range(config.models.tuning_trials)
    ]


def signal_units(
    arm: str,
    protocol: str,
    period: str,
    config: Config | None = None,
    months: Iterable[int] | None = None,
) -> list[str]:
    """The unit names of an arm's signals, IG first, then by month.

    A name is ``<arm>/<protocol>/<universe>/<month>``. ``arm`` is a model or a
    variant and ``protocol`` is ``a`` or ``b``. L0 has none: its units are
    ``l0/month/...`` whichever of ``a``, ``b`` or ``month`` is asked for. ``period``
    is ``development`` or ``holdout``, ``config`` defaults to the settings file and
    ``months`` are some of the formation months of the period; all of them when not
    given. Raises :class:`ValueError` for another protocol or month.
    """
    protocol = _protocol(arm, protocol)
    wanted = _months(period, config or load_config(), months)
    return [
        f"{arm}/{protocol}/{universe}/{month_text(month)}"
        for universe in UNIVERSES
        for month in wanted
    ]


def _protocol(arm: str, protocol: str) -> str:
    if arm == "l0" and protocol in ("a", "b", _L0_PROTOCOL):
        return _L0_PROTOCOL
    if arm != "l0" and protocol in ("a", "b"):
        return protocol
    raise ValueError(f"no signals of arm {arm!r} under protocol {protocol!r}")


def _months(period: str, config: Config, months: Iterable[int] | None) -> list[int]:
    every = formation_months(period, config)
    if months is None:
        return every
    wanted = sorted(set(months))
    outside = [month_text(month) for month in wanted if month not in every]
    if outside or not wanted:
        raise ValueError(
            f"formation months of the {period} period run from {month_text(every[0])} to "
            f"{month_text(every[-1])}, got {', '.join(outside) or 'none'}"
        )
    return wanted


# --- reading the results ------------------------------------------------------


def stage(
    name: str,
    period: str,
    *,
    listing_dir: Path | None = None,
    job_dir: Path | None = None,
) -> tuple[Path, Key]:
    """The root folder and key of a stage named in ``signals.json`` or ``variants.json``.

    ``name`` is the stage and ``period`` is ``development`` or ``holdout``.
    ``signals.json`` comes first. The files are read from ``listing_dir``, by default
    ``results/dev`` (or ``holdout``) of the repository. A root is relative to the
    ``out`` folder of the computing machine, two levels above ``job_dir``, which is
    ``$CVML_OUT`` when not given. Raises :class:`ValueError` when no file names the
    stage or there is no job folder, and :class:`OSError` without ``signals.json``.
    """
    for listing in _listings(period, listing_dir):
        if name in listing["stages"]:
            return _entry(listing, name, job_dir)
    raise ValueError(f"stage {name!r} is in no listing of the {period} period")


def load_inputs(
    period: str, *, listing_dir: Path | None = None, job_dir: Path | None = None
) -> Inputs:
    """The tables of stage ``inputs``, the ones every model was fitted from.

    ``period`` is ``development`` or ``holdout``. ``listing_dir`` and ``job_dir``
    are as for :func:`stage`. Needs the saved units of the long run; only their key
    is in the repository. Returns :class:`Inputs`, without any return. Raises what
    :func:`stage` raises, and :class:`~cvml.checkpoint.CheckpointError` when the unit
    is missing or altered.
    """
    return _read_inputs(*stage(_INPUTS, period, listing_dir=listing_dir, job_dir=job_dir))


def load_signals(
    arm: str,
    protocol: str,
    period: str,
    *,
    months: Iterable[int] | None = None,
    listing_dir: Path | None = None,
    job_dir: Path | None = None,
) -> pl.DataFrame:
    """``cusip``, ``month`` and ``signal`` of an arm, both universes together.

    ``arm`` is a model or a variant, ``protocol`` is ``a`` or ``b`` (L0 takes either,
    or ``month``) and ``period`` is ``development`` or ``holdout``. ``month`` in the
    result is the formation month and ``signal`` the actual target minus the
    predicted one, in log spread: high means cheap.

    The arm is looked for in ``signals.json``, then in ``variants.json``. Every
    formation month of the period must be finished under the key named there, or
    :class:`cvml.checkpoint.CheckpointError` is raised; ``months`` asks for some of
    them only. For ``listing_dir`` and ``job_dir`` see :func:`stage`. Raises
    :class:`ValueError` for an arm that no file lists.
    """
    units = signal_units(arm, protocol, period, months=months)
    wanted = f"{arm}/{_protocol(arm, protocol)}"
    for listing in _listings(period, listing_dir):
        if wanted in listing["signals"]:
            root, key = _entry(listing, listing["signals"][wanted], job_dir)
            break
    else:
        raise ValueError(f"no signals of {wanted!r} are listed for the {period} period")
    tables = pl.concat(load_unit(root / unit, key)["signal"] for unit in units)
    return tables.select("cusip", "month", "signal").sort("cusip", "month")


def _listings(period: str, listing_dir: Path | None) -> list[dict[str, Any]]:
    """``signals.json`` and, if it is there, ``variants.json`` of a period."""
    check_period(period)
    folder = listing_dir or _REPOSITORY / "results" / _FOLDERS[period]
    listings = []
    for name in LISTINGS:
        path = folder / name
        if name != LISTINGS[0] and not path.exists():
            continue
        listing = json.loads(path.read_text())
        if listing["period"] != period:
            raise ValueError(f"{path}: made for the {listing['period']} period, not {period}")
        listings.append(listing)
    return listings


def _entry(listing: dict[str, Any], name: str, job_dir: Path | None) -> tuple[Path, Key]:
    entry = listing["stages"][name]
    relative = PurePosixPath(entry["root"])
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError(f"stage {name!r}: its root must be relative to the out folder")
    if job_dir is None:
        if not os.environ.get("CVML_OUT"):
            raise ValueError("pass job_dir or set CVML_OUT: stage roots are relative to it")
        job_dir = Path(os.environ["CVML_OUT"])
    return _out_folder(job_dir) / relative, Key(**entry["key"])


def _out_folder(job_dir: Path) -> Path:
    """The box's ``out`` folder: a job folder is ``out/<name>/<commit12>``."""
    return job_dir.resolve().parents[1]


def _read_inputs(root: Path, key: Key) -> Inputs:
    return Inputs(**load_unit(root / _INPUTS, key))


# --- fit.csv ------------------------------------------------------------------


def fit_table(signal: pl.DataFrame, inputs: Inputs, arm: str, protocol: str) -> pl.DataFrame:
    """How well an arm explains the spread, month by month and universe.

    ``signal`` has ``cusip``, ``month`` and ``signal``, the target minus the average
    prediction, and ``inputs`` is that of :func:`load_inputs`. ``arm`` and
    ``protocol`` are written into the table. Returns ``arm``, ``protocol``,
    ``universe``, ``month`` (formation month), ``rows``, ``r2`` and ``mse``, the mean
    squared signal (in squared log spread). Raises
    :class:`~cvml.data.calendar.RowAccountError` for a signal without a target.
    """
    known = inputs.keys.select("cusip", "month", "hy").with_columns(inputs.target["y"])
    joined = signal.join(known, on=["cusip", "month"], how="left", validate="1:1")
    calendar.account("fit table", signal.height, joined.height)
    unmatched = joined["y"].null_count()
    if unmatched:
        raise calendar.RowAccountError(f"{unmatched} signals have no target")
    spread = ((pl.col("y") - pl.col("y").mean()) ** 2).sum()
    return (
        joined.with_columns(universe=pl.when("hy").then(pl.lit("hy")).otherwise(pl.lit("ig")))
        .group_by("universe", "month")
        .agg(
            rows=pl.len().cast(pl.Int64),
            r2=pl.when(spread > 0).then(1.0 - (pl.col("signal") ** 2).sum() / spread),
            mse=(pl.col("signal") ** 2).mean(),
        )
        .select(
            pl.lit(arm).alias("arm"),
            pl.lit(protocol).alias("protocol"),
            "universe",
            "month",
            "rows",
            "r2",
            "mse",
        )
        .sort(pl.col("universe") != "ig", "month")
    )


# --- the run ------------------------------------------------------------------


def run(
    period: str,
    *,
    job_dir: Path,
    commit: str,
    months: Iterable[int] | None = None,
    panel_file: Path | None = None,
    stock_file: Path | None = None,
    derived: Path | None = None,
    worker: Sequence[str] = _WORKER,
    models: Sequence[common.ModelName] = MODELS,
    net_device: str = "cuda",
) -> int:
    """Run the stages under ``job_dir/run`` and write the results; 0 when all is complete.

    ``period`` is ``development`` or ``holdout``, ``job_dir`` the job folder,
    ``commit`` the commit id of the code and ``months`` some formation months (all
    when not given). ``panel_file`` and ``stock_file`` name other raw tables than the
    pinned ones, for the artificial panel; then ``derived`` says where the panel
    built from them is kept. ``worker`` starts a worker process. ``models`` are the
    tuned models beside L0 (M2 needs L1), and ``net_device`` is where M2 is trained.

    Returns 1 when the raw files do not verify or a stage fails. Raises
    :class:`ValueError` for only one of the two files or months outside the period,
    and what :func:`check_period` raises.
    """
    check_period(period)
    config = load_config()
    months = _months(period, config, months)
    job_dir = job_dir.resolve()
    if (panel_file is None) != (stock_file is None):
        raise ValueError("pass both panel_file and stock_file, or neither")
    if panel_file is None:
        # Before the first worker: a missing or writable raw file stops the run here.
        if manifest.main(["verify"]):
            return 1
        input_hash = _hash_of(file.sha256 for file in _pinned_files())
    else:
        assert stock_file is not None
        input_hash = _hash_of(_file_digest(path) for path in (panel_file, stock_file))

    bonds = panel.load_panel(panel_file, derived, commit, config)
    digest = common.folds_digest(bonds.select(tune.KEY_COLUMNS), config)
    del bonds
    inputs_key = Key(commit, calendar.settings_hash(), input_hash, digest)

    paths = {"panel": panel_file, "stock": stock_file, "derived": derived}
    stages: dict[str, tuple[Path, Key]] = {}
    root = job_dir / "run" / _INPUTS
    spec: dict[str, Any] = {
        "stage": _INPUTS,
        "commit": commit,
        **{name: None if path is None else str(path) for name, path in paths.items()},
    }
    code = supervise([Unit(_INPUTS, inputs_key)], [*worker, "--worker", json.dumps(spec)], root)
    if code:
        return code
    stages[_INPUTS] = (root, inputs_key)

    mark = read_mark(root / _INPUTS, inputs_key)
    assert mark is not None
    # The key of every later stage: they all read the tables of this one.
    key = Key(
        commit,
        inputs_key.settings_hash,
        _hash_of(sha256 for _, sha256 in mark.files.values()),
        digest,
    )

    def spec_of(name: str) -> list[Any]:
        """The root and key of a stage, as a worker's spec holds them."""
        return [str(job_dir / "run" / name), asdict(key)]

    def call(name: str, units: Sequence[str], spec: dict[str, Any]) -> _Call:
        spec = {**spec, "inputs": [str(root), asdict(inputs_key)], "period": period}
        stages[name] = (job_dir / "run" / name, key)
        command = [*worker, "--worker", json.dumps(spec)]
        return _Call(name, [Unit(unit, key) for unit in units], command, stages[name][0])

    def tuning(model: common.ModelName) -> _Call:
        spec = {"stage": "tune", "model": model, "l1": spec_of("tune-l1"), "device": net_device}
        return call(f"tune-{model}", tuning_units(model, period, config, months), spec)

    def fits(model: common.ModelName) -> _Call:
        spec = {
            "stage": "fits",
            "model": model,
            "l1": spec_of("tune-l1"),
            "tuned": spec_of(f"tune-{model}"),
            "device": net_device if model == "m2" else "cpu",
        }
        # Protocol A first: its fits are the long ones.
        units = [
            unit
            for protocol in _PROTOCOLS
            for unit in signal_units(model, protocol, period, config, months)
        ]
        return call(f"signals-{model}", units, spec)

    on_cpu = [model for model in models if model != "m2"]
    on_gpu = [model for model in models if model == "m2"]
    l0 = signal_units("l0", "month", period, config, months)
    code = (
        _in_turn([call(_SIGNALS, l0, {"stage": _SIGNALS})])
        or _in_turn([tuning(model) for model in on_cpu if model == "l1"])
        or _together(
            [tuning(model) for model in on_cpu if model != "l1"],
            [tuning(model) for model in on_gpu],
        )
        or _together([fits(model) for model in on_cpu], [fits(model) for model in on_gpu])
    )
    if code:
        return code

    folder = results_dir(period, job_dir)
    folder.mkdir(parents=True, exist_ok=True)
    listing = {
        "period": period,
        "stages": {
            name: {
                "root": where.relative_to(_out_folder(job_dir)).as_posix(),
                "key": asdict(key),
            }
            for name, (where, key) in stages.items()
        },
        "signals": {
            f"l0/{_L0_PROTOCOL}": _SIGNALS,
            **{f"{model}/{p}": f"signals-{model}" for model in models for p in _PROTOCOLS},
        },
        "trials": {model: f"tune-{model}" for model in models},
    }
    _replace(folder / LISTINGS[0], json.dumps(listing, indent=1) + "\n")

    inputs = _read_inputs(*stages[_INPUTS])
    fit = pl.concat(
        fit_table(
            load_signals(arm, protocol, period, months=months, listing_dir=folder, job_dir=job_dir),
            inputs,
            arm,
            protocol,
        )
        for arm, protocol in [("l0", _L0_PROTOCOL), *((m, p) for m in models for p in _PROTOCOLS)]
    )
    _replace(folder / "fit.csv", fit.write_csv())
    _log.info("wrote %s and fit.csv (%d rows) for %d months", LISTINGS[0], fit.height, len(months))
    return 0


class _Call(NamedTuple):
    """One stage for the supervisor."""

    name: str
    units: list[Unit]
    command: list[str]
    root: Path


def _in_turn(calls: Sequence[_Call]) -> int:
    """Supervise one stage after another; stops at the first that fails."""
    for stage_call in calls:
        name, started = stage_call.name, time.monotonic()
        print(f"stage {name}: {len(stage_call.units)} units", flush=True)
        code = supervise(
            stage_call.units,
            stage_call.command,
            stage_call.root,
            absolute_tolerance=_SIGNAL_TOLERANCE,
        )
        ended = "failed" if code else "complete"
        print(f"stage {name}: {ended} after {time.monotonic() - started:.0f} s", flush=True)
        if code:
            return code
    return 0


def _together(here: Sequence[_Call], beside: Sequence[_Call]) -> int:
    """The stages ``here`` in turn, and at the same time those ``beside`` them.

    The second lot is supervised by a process of its own, so that an interrupt
    still ends every worker.
    """
    other = multiprocessing.get_context("spawn").Process(target=_exit_with, args=(beside,))
    other.start()
    try:
        code = _in_turn(here)
        other.join()
    except BaseException:
        other.terminate()  # its supervisor then ends its worker
        other.join()
        raise
    return code or int(other.exitcode != 0)


def _exit_with(calls: Sequence[_Call]) -> None:
    sys.exit(_in_turn(calls))


def _pinned_files() -> list[manifest.RawFile]:
    """The entries of the manifest, whose hashes stand for the raw input of the run."""
    with manifest.DEFAULT_PATH.open("rb") as handle:
        return [manifest.RawFile(**entry) for entry in tomllib.load(handle)["files"]]


def _hash_of(hashes: Iterable[str]) -> str:
    """SHA-256 of the sorted file hashes."""
    return hashlib.sha256("\n".join(sorted(hashes)).encode()).hexdigest()


def _file_digest(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _replace(path: Path, text: str) -> None:
    """Write a file so that it is never seen half written."""
    partial = path.with_name(f".{path.name}.{os.getpid()}")
    partial.write_text(text)
    partial.replace(path)


# --- the workers --------------------------------------------------------------


def _inputs_worker(spec: dict[str, Any], task: Task) -> None:
    config = load_config()
    paths = {
        name: None if spec[name] is None else Path(spec[name])
        for name in ("panel", "stock", "derived")
    }
    for unit in task.units:
        bonds = panel.load_panel(paths["panel"], paths["derived"], spec["commit"], config)
        features = build.build_features(bonds, equity.load_stock(paths["stock"], config), config)
        keys = bonds.select(tune.KEY_COLUMNS)
        digest = common.folds_digest(keys, config)
        if digest != unit.key.folds_digest:
            raise ValueError("the folds of this panel are not those of the key")
        tables = {
            "keys": keys,
            "target": bonds.select(common.target(bonds), "cs"),
            "tree": build.tree_inputs(features),
            "linear": build.linear_inputs(features),
        }
        write_unit(task.out / unit.name, unit.key, tables)


def _signals_worker(spec: dict[str, Any], task: Task) -> None:
    # For every process a pool of this stage starts; this one has its threads already.
    os.environ.update(dict.fromkeys(_THREADS, "1"))
    root, key = spec["inputs"]
    inputs = _read_inputs(Path(root), Key(**key))
    # The same columns and values that l0_design reads from the feature table.
    design = linear.l0_design(inputs.keys.hstack(inputs.tree))
    month = inputs.keys["month"].to_numpy()
    y = inputs.target["y"].to_numpy()
    cusip = inputs.keys["cusip"]
    rows = {universe: common.in_play(inputs.keys, universe) for universe in UNIVERSES}
    for unit in task.units:
        arm, _, universe, text = unit.name.split("/")
        if arm != "l0":
            raise ValueError(f"no model for the unit {unit.name}")
        formation = month_index(text)
        now = np.flatnonzero(rows[universe] & (month == formation))
        if now.size:
            fitted = linear.L0().fit(design[now], y[now], np.ones(now.size))
            predicted = fitted.predict(design[now])
        else:  # nothing to signal: the unit is finished, with empty tables
            _log.warning("%s: no eligible bond", unit.name)
            predicted = np.empty(0)
        ids = cusip.gather(now)
        none: list[int | None] = [None] * now.size
        scores = pl.DataFrame(
            {
                "cusip": ids,
                "assignment": pl.Series(none, dtype=pl.Int64),
                "fold": pl.Series(none, dtype=pl.Int64),
                "seed": pl.Series(np.zeros(now.size, dtype=np.int64)),
                "predicted": predicted,
            }
        )
        signal = _signal_table(ids, formation, y[now] - predicted)
        write_unit(task.out / unit.name, unit.key, {"scores": scores, "signal": signal})


def _signal_table(cusip: pl.Series, month: int, signal: Floats) -> pl.DataFrame:
    months = pl.Series(np.full(len(cusip), month, dtype=np.int64))
    return pl.DataFrame({"cusip": cusip, "month": months, "signal": signal})


@dataclass(frozen=True)
class _Shared:
    """One copy on disk of what a model reads, for every process of a pool to map."""

    folder: Path
    key: Key

    def __call__(self, study: tune.Study | None = None) -> tuple[pl.DataFrame, Floats, Floats]:
        """The key table, the inputs and the target, as :data:`cvml.models.tune.Load`."""
        return _mapped(self.folder, self.key)


@cache
def _mapped(folder: Path, key: Key) -> tuple[pl.DataFrame, Floats, Floats]:
    keys = load_unit(folder / "keys", key)["keys"]
    return keys, np.load(folder / "X.npy", mmap_mode="r"), np.load(folder / "y.npy", mmap_mode="r")


@contextlib.contextmanager
def _shared(spec: dict[str, Any]) -> Iterator[_Shared]:
    """The inputs of ``spec["model"]``, built once, in a new folder that goes at the end.

    Each process that built them itself would hold its own copy, several GB for L1.
    """
    root, raw_key = spec["inputs"]
    key = Key(**raw_key)
    with tempfile.TemporaryDirectory(prefix="shared-") as folder:
        inputs = _read_inputs(Path(root), key)
        np.save(Path(folder) / "X.npy", _design(spec["model"], inputs))
        np.save(Path(folder) / "y.npy", inputs.target["y"].to_numpy())
        write_unit(Path(folder) / "keys", key, {"keys": inputs.keys})
        del inputs
        yield _Shared(Path(folder), key)


def _design(model: common.ModelName, inputs: Inputs) -> Floats:
    if model == "l1":
        return linear.l1_design(inputs.linear)
    if model == "m1":
        return inputs.tree.to_numpy()
    # Imported here: only the net needs its module.
    from cvml.models import mlp

    return mlp.design(inputs.linear)


def _processes() -> int:
    """How many processes a CPU stage runs side by side."""
    return int(os.environ.get("CVML_THREADS") or 1)


def _stored(where: list[Any]) -> tuple[Path, Key]:
    root, key = where
    return Path(root), Key(**key)


def _tune_worker(spec: dict[str, Any], task: Task) -> None:
    config = load_config()
    model = spec["model"]
    wanted = {unit.name.rsplit("/", 1)[0] for unit in task.units}
    found = [study for study in studies(model, spec["period"], config) if study.name in wanted]
    if model == "m2":
        l1_root, l1_key = _stored(spec["l1"])
        found = [
            replace(
                study,
                huber_slope=tune.huber_threshold(
                    study.universe, study.month, l1_key, l1_root, config
                ),
                device=spec["device"],
            )
            for study in found
        ]
    with _shared(spec) as load:
        processes = 1 if model == "m2" else _processes()
        tune.tune(found, load, task.units, task.root, task.out, config, processes)


@dataclass(frozen=True)
class _Fit:
    """One item of the pool: a month under protocol B, a year under protocol A."""

    model: common.ModelName
    protocol: str
    universe: str
    months: tuple[int, ...]  # all that the one fit, or the 25 of a month, scores
    units: tuple[tuple[int, Unit], ...]  # the months to write, each with its unit
    settings: dict[str, float]
    huber_slope: float | None
    shared: _Shared
    out: Path
    config: Config
    device: str


def _fits_worker(spec: dict[str, Any], task: Task) -> None:
    # For every process a pool of this stage starts.
    os.environ.update(dict.fromkeys(_THREADS, "1"))
    config = load_config()
    model = spec["model"]
    every = formation_months(spec["period"], config)
    items: dict[tuple[str, str, tuple[int, ...]], list[tuple[int, Unit]]] = {}
    for unit in task.units:
        _, protocol, universe, text = unit.name.split("/")
        month = month_index(text)
        # Under A the fit is that of the whole year, also when one month is asked for.
        year = tuple(m for m in every if (m - 1) // 12 == (month - 1) // 12)
        months = year if protocol == "a" else (month,)
        items.setdefault((protocol, universe, months), []).append((month, unit))

    @cache
    def chosen(universe: str, date: int) -> tuple[dict[str, float], float | None]:
        root, key = _stored(spec["tuned"])
        study = tune.Study(model, model, universe, date)
        settings = tune.chosen(tune.load_trials(study, key, root, config), model)[0]
        if model != "m2":
            return settings, None
        l1_root, l1_key = _stored(spec["l1"])
        return settings, tune.huber_threshold(universe, date, l1_key, l1_root, config)

    with _shared(spec) as shared:
        jobs = []
        for (protocol, universe, months), units in items.items():
            date = common.retuning_date(months[0], "a" if protocol == "a" else "b", config)
            settings, slope = chosen(universe, date)
            job = _Fit(
                model,
                protocol,
                universe,
                months,
                tuple(units),
                settings,
                slope,
                shared,
                task.out,
                config,
                spec["device"],
            )
            jobs.append(job)
        if model != "m2" and _processes() > 1:
            pool_map(_fit, jobs, _processes())
        else:
            for job in jobs:
                _fit(job)


def _fit(job: _Fit) -> None:
    """Fit and write the units of one item."""
    started = time.monotonic()
    keys, X, y = job.shared()
    rows = common.in_play(keys, job.universe)
    split = protocol_a if job.protocol == "a" else protocol_b
    splits = list(split(keys, rows, job.months, job.config))
    # The unit's name without the model, so that models share their random draws.
    first = month_text(job.months[0])
    name = f"{job.protocol}/{job.universe}/{first[:4] if job.protocol == 'a' else first}"
    scores = pl.DataFrame(schema=_SCORES)
    if splits:  # else no eligible bond: the units are finished, with empty tables
        net = job.model == "m2"
        scores = common.fit_splits(
            job.model,
            X,
            y,
            splits,
            job.settings,
            unit=name,
            base_seed=job.config.base_seed,
            loss="huber" if net else "squared",
            huber_slope=job.huber_slope,
            seeds=job.config.models.net_seeds_per_assignment if net else 1,
            device=job.device,
        ).sort("row", "assignment", "seed")
    month = keys["month"].to_numpy()
    for formation, unit in job.units:
        now = np.flatnonzero(rows & (month == formation))
        own = scores.filter(pl.Series(month[scores["row"].to_numpy()] == formation))
        place = np.searchsorted(now, own["row"].to_numpy())
        # The average over assignments and seeds.
        total = np.bincount(place, weights=own["predicted"].to_numpy(), minlength=now.size)
        predicted = total / np.bincount(place, minlength=now.size)
        tables = {
            "scores": own.select(
                keys["cusip"].gather(own["row"]).alias("cusip"),
                "assignment",
                "fold",
                "seed",
                "predicted",
            ),
            "signal": _signal_table(keys["cusip"].gather(now), formation, y[now] - predicted),
        }
        write_unit(job.out / unit.name, unit.key, tables)
    label = f"{job.model}/{name}"
    print(f"{label}: fitted and written in {time.monotonic() - started:.1f} s", flush=True)


_WORKERS = {
    _INPUTS: _inputs_worker,
    _SIGNALS: _signals_worker,
    "tune": _tune_worker,
    "fits": _fits_worker,
}


def main(argv: Sequence[str] | None = None) -> int:
    """The run, or with ``--worker <spec> <task file>`` one worker of it.

    ``argv`` are the arguments, by default those of the command line: ``--period``
    and ``--month YYYY-MM``. A run needs ``CVML_OUT`` and ``CVML_COMMIT``. Returns
    the exit code of :func:`run`, or 0 for a worker.
    """
    argv = list(sys.argv[1:] if argv is None else argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if argv[:1] == ["--worker"]:
        spec = json.loads(argv[1])
        _WORKERS[spec["stage"]](spec, read_task(argv[-1]))
        return 0

    parser = argparse.ArgumentParser(prog="python -m cvml.run_signals")
    add_period_argument(parser)
    parser.add_argument(
        "--month",
        type=month_index,
        action="append",
        help="a formation month YYYY-MM; may be repeated (default: all of the period)",
    )
    args = parser.parse_args(argv)
    job_dir, commit = os.environ.get("CVML_OUT"), os.environ.get("CVML_COMMIT")
    if not (job_dir and commit):
        parser.error("CVML_OUT and CVML_COMMIT must be set: run it as a box job")
    return run(args.period, job_dir=Path(job_dir), commit=commit, months=args.month)


if __name__ == "__main__":
    sys.exit(main())
