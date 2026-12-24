"""The long run that makes the signals of the study, as stages of completion marks. ::

    python -m cvml.run_signals [--period development] [--month 2007-12 ...]

It runs in a box job, from ``$CVML_OUT`` and ``$CVML_COMMIT``. Each stage is one
:func:`cvml.supervise.supervise` call with its own root ``$CVML_OUT/run/<stage>``:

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

The units of L1, M1 and M2 are listed here (:func:`tuning_units`,
:func:`signal_units`) and not computed yet.

It then writes to ``$CVML_OUT/results/dev`` (``holdout``) the file
``signals.json``, which names the root and key of every stage, and ``fit.csv``.
Later tasks read both from ``results/`` in the repository, through
:func:`load_signals`, :func:`load_inputs` and :func:`stage`, and take the period
from :func:`add_period_argument`.

A month is a month index, ``year * 12 + month``. A month here is the formation
month: the signal is made in it and the return comes in the month after.

``--month`` computes only those formation months. ``signals.json`` then does not
say which: :func:`load_signals` asks for all months unless it is told the same.
"""

import argparse
import hashlib
import json
import logging
import os
import sys
import tomllib
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path, PurePosixPath
from typing import Any

import numpy as np
import polars as pl

from cvml.checkpoint import Key, load_unit, read_mark, write_unit
from cvml.config import Config, load_config
from cvml.data import calendar, equity, manifest, panel
from cvml.features import build
from cvml.models import common, linear, tune
from cvml.supervise import Task, Unit, read_task, supervise

__all__ = [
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
LISTINGS = ("signals.json", "variants.json")

_FOLDERS = {"development": "dev", "holdout": "holdout"}
# L0 is fitted within the month, so it has no protocol.
_L0_PROTOCOL = "month"
_INPUTS = "inputs"
_SIGNALS = "signals"
# The columns of a trust check are log spreads and signals near zero.
_SIGNAL_TOLERANCE = 1e-6
# Set to 1 before a pool starts: otherwise each of its processes starts a thread
# for every core.
_THREADS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "POLARS_MAX_THREADS")
_REPOSITORY = Path(__file__).resolve().parents[2]
_WORKER = (sys.executable, "-m", "cvml.run_signals")

_log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Inputs:
    """The tables of stage ``inputs``, each with one row per panel row, in panel order."""

    keys: pl.DataFrame  # the columns of tune.KEY_COLUMNS
    target: pl.DataFrame  # y and cs
    tree: pl.DataFrame  # build.tree_inputs
    linear: pl.DataFrame  # build.linear_inputs


# --- the period and where results go -----------------------------------------


def check_period(period: str) -> str:
    """``period`` as given; raises for the holdout while it is locked."""
    if period not in PERIODS:
        raise ValueError(f"unknown period: {period!r}")
    if period == "holdout" and not calendar.holdout_opened():
        raise calendar.HoldoutRecordError(
            "the holdout is locked: there is no record that opens it, so --period holdout "
            "is refused"
        )
    return period


def add_period_argument(parser: argparse.ArgumentParser) -> None:
    """``--period development`` (default) or ``holdout``, refused while it is locked."""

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

    ``job_dir`` is ``$CVML_OUT`` when not given. Outside a job it is the
    repository.
    """
    folder = _FOLDERS[check_period(period)]
    if job_dir is None:
        job_dir = Path(os.environ.get("CVML_OUT") or _REPOSITORY)
    return job_dir / "results" / folder


def month_text(month: int) -> str:
    """``YYYY-MM`` of a month index."""
    year, number = divmod(month - 1, 12)
    return f"{year}-{number + 1:02d}"


def month_index(text: str) -> int:
    """The month index of ``YYYY-MM``."""
    year, _, number = text.partition("-")
    if len(year) != 4 or len(number) != 2 or not (year + number).isdigit():
        raise ValueError(f"not a month YYYY-MM: {text!r}")
    if not 1 <= int(number) <= 12:
        raise ValueError(f"not a month YYYY-MM: {text!r}")
    return int(year) * 12 + int(number)


def formation_months(period: str, config: Config | None = None) -> list[int]:
    """The months in which signals are made: each one before a return month of ``period``."""
    config = config or load_config()
    if period not in PERIODS:
        raise ValueError(f"unknown period: {period!r}")
    returns = getattr(config.periods, period)
    return list(range(returns.first.index - 1, returns.last.index))


# --- the units ----------------------------------------------------------------


def studies(model: common.ModelName, period: str, config: Config | None = None) -> list[tune.Study]:
    """The tuning studies of a model: every retuning date its signals use, IG first.

    A date is used by protocol B (the latest retuning month) or protocol A (the
    January of the year). M2 has the pseudo-Huber loss; its threshold comes from
    L1's study of the same date and is not set here.
    """
    config = config or load_config()
    dates = sorted(
        {
            common.retuning_date(month, protocol, config)
            for month in formation_months(period, config)
            for protocol in ("a", "b")
        }
    )
    loss: common.Loss = "huber" if model == "m2" else "squared"
    return [
        tune.Study(model, model, universe, date, loss=loss)
        for universe in UNIVERSES
        for date in dates
    ]


def tuning_units(model: common.ModelName, period: str, config: Config | None = None) -> list[str]:
    """``<model>/<universe>/<retuning month>/trial-<nnn>``, study by study."""
    config = config or load_config()
    return [
        study.unit_name(trial)
        for study in studies(model, period, config)
        for trial in range(config.models.tuning_trials)
    ]


def signal_units(
    arm: str,
    protocol: str,
    period: str,
    config: Config | None = None,
    months: Iterable[int] | None = None,
) -> list[str]:
    """``<arm>/<protocol>/<universe>/<month>``, IG first, then by month.

    ``protocol`` is ``a`` or ``b``. L0 has none: its units are ``l0/month/...``
    whichever of ``a``, ``b`` or ``month`` is asked for. ``months`` are some of
    the formation months of ``period``; all of them when not given.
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

    ``signals.json`` comes first. The files are read from ``listing_dir``, by
    default ``results/dev`` (or ``holdout``) of the repository. A root is relative
    to the box's ``out``
    folder, two levels above ``job_dir``, which is ``$CVML_OUT`` when not given.
    """
    for listing in _listings(period, listing_dir):
        if name in listing["stages"]:
            return _entry(listing, name, job_dir)
    raise ValueError(f"stage {name!r} is in no listing of the {period} period")


def load_inputs(
    period: str, *, listing_dir: Path | None = None, job_dir: Path | None = None
) -> Inputs:
    """The tables of stage ``inputs``, by the key in ``signals.json``."""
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

    The arm is looked for in ``signals.json``, then in ``variants.json``. Every
    formation month of the period must be finished under the key named there, or
    :class:`cvml.checkpoint.CheckpointError` is raised; ``months`` asks for some
    of them only. For ``listing_dir`` and ``job_dir`` see :func:`stage`.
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
    """The box's ``out`` folder: a job folder is ``out/<task>/<commit12>``."""
    return job_dir.resolve().parents[1]


def _read_inputs(root: Path, key: Key) -> Inputs:
    return Inputs(**load_unit(root / _INPUTS, key))


# --- fit.csv ------------------------------------------------------------------


def fit_table(signal: pl.DataFrame, inputs: Inputs, arm: str, protocol: str) -> pl.DataFrame:
    """How well an arm explains the spread, month by month and universe.

    ``signal`` has ``cusip``, ``month`` and ``signal``, the target minus the
    average prediction. Returns ``arm``, ``protocol``, ``universe``, ``month``,
    ``rows``, ``r2`` and ``mse``, the mean squared signal.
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
) -> int:
    """Run the stages under ``job_dir/run`` and write the results; 0 when all is complete.

    ``panel_file`` and ``stock_file`` name other raw tables than the pinned ones,
    for the artificial panel; then ``derived`` says where the panel built from
    them is kept. ``worker`` starts a worker process.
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
    signals_key = Key(
        commit,
        inputs_key.settings_hash,
        _hash_of(sha256 for _, sha256 in mark.files.values()),
        digest,
    )
    units = [
        Unit(name, signals_key) for name in signal_units("l0", "month", period, config, months)
    ]
    signals_root = job_dir / "run" / _SIGNALS
    spec = {"stage": _SIGNALS, "inputs": [str(root), asdict(inputs_key)]}
    code = supervise(
        units,
        [*worker, "--worker", json.dumps(spec)],
        signals_root,
        absolute_tolerance=_SIGNAL_TOLERANCE,
    )
    if code:
        return code
    stages[_SIGNALS] = (signals_root, signals_key)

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
        "signals": {f"l0/{_L0_PROTOCOL}": _SIGNALS},
        "trials": {},
    }
    _replace(folder / LISTINGS[0], json.dumps(listing, indent=1) + "\n")

    signal = load_signals(
        "l0",
        _L0_PROTOCOL,
        period,
        months=months,
        listing_dir=folder,
        job_dir=job_dir,
    )
    fit = fit_table(signal, _read_inputs(*stages[_INPUTS]), "l0", _L0_PROTOCOL)
    _replace(folder / "fit.csv", fit.write_csv())
    _log.info("wrote %s and fit.csv (%d rows) for %d months", LISTINGS[0], fit.height, len(months))
    return 0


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
        signal = pl.DataFrame(
            {
                "cusip": ids,
                "month": pl.Series(np.full(now.size, formation, dtype=np.int64)),
                "signal": y[now] - predicted,
            }
        )
        write_unit(task.out / unit.name, unit.key, {"scores": scores, "signal": signal})


_WORKERS = {_INPUTS: _inputs_worker, _SIGNALS: _signals_worker}


def main(argv: Sequence[str] | None = None) -> int:
    """The run, or with ``--worker <spec> <task file>`` one worker of it."""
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
