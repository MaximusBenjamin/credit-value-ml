"""The variant arms of the study, on the inputs and settings of the development run. ::

    python -m cvml.run_variants [--period development] [--month 2008-01 ...]

It runs in a box job started with ``--gpu --heavy``, after the run of
:mod:`cvml.run_signals`, whose ``signals.json`` it reads from ``results/dev``
(``holdout``). The inputs, L1's and M1's trials and L1's Huber thresholds come
from there; nothing of that run is made again. Every arm uses protocol B.

===============  ================================================================
Arm              Differs from M1 (M2) in
===============  ================================================================
``m1-fixed``     settings chosen once, on the fixed months, used for every month
``m1-long``      trains on every month up to ``t``, with equal weights
``m1-huber``     the pseudo-Huber loss
``m1-class``     the four questions of the spread quintile; signal ``F(u)``
``m2-squared``   the squared loss
``m2-class``     the four questions; signal ``F(u)``
``m1-repeat-1``  tuned again with other folds and another search seed
``m1-repeat-2``  (at the repeat dates only; no signals)
``m1-complete``  only rows with every input; no tuning of its own
``l1-complete``  the same for L1
``m1-noaccounts``  no account inputs; no tuning of its own
``l1-noaccounts``  the same for L1
===============  ================================================================

Beside the arms, the *swap* scores the settings chosen at each retuning date, and
the fixed ones, at every other date: unit ``swap/<universe>/<date>/<source>``,
with ``source`` a month or ``fixed``, and the table ``issuer_loss`` of a tuning
trial. It also fits a date's own settings again, with new random draws: source
``own-<trial>``, for every trial that wins on half of the issuers in the own-date
advantage (:func:`cvml.evaluate.adapting.own_fits`).

The stages on the CPU run in turn beside those on the GPU, and each process of a
pool maps one copy of the inputs, as in the development run. At the end the run
writes ``variants.json`` and ``fit_variants.csv`` to ``$CVML_OUT/results/dev``.

In the holdout there are no repeats and no swap, and M1-fixed is not tuned again:
``variants.json`` names the study of the development run.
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
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import asdict, dataclass, replace
from functools import cache
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
import polars as pl
from numpy.typing import NDArray

from cvml import run_signals
from cvml.checkpoint import Key, load_unit, read_mark, write_unit
from cvml.config import Config, Month, load_config
from cvml.data import calendar, manifest
from cvml.features.registry import REGISTRY
from cvml.models import common, linear, ordinal, tune
from cvml.models.protocol import Split, issuer_groups, protocol_b
from cvml.run_signals import Inputs, add_period_argument, month_index, month_text
from cvml.supervise import Task, Unit, pool_map, read_task, supervise

__all__ = [
    "ACCOUNTS",
    "ARMS",
    "FIXED_DATE",
    "Arm",
    "listed_arms",
    "main",
    "run",
    "studies",
    "swap_units",
]


@dataclass(frozen=True)
class Arm:
    """What one variant is, apart from what it shares with its model.

    ``model`` is ``l1``, ``m1`` or ``m2`` and ``loss`` what it is fitted by.
    ``tuned``: it has tuning studies of its own. ``signals``: it makes signals.
    ``repeat`` numbers a repeated tuning. ``fixed``: one setting for every month.
    ``long``: it trains on every past month. ``complete_rows``: only rows with every
    input. ``accounts``: it sees the account inputs. ``gpu``: it is trained on the
    GPU.
    """

    model: common.ModelName
    loss: common.Loss = "squared"
    tuned: bool = True  # has studies of its own; else it uses the development run's
    signals: bool = True
    repeat: int = 0  # the fold assignment and search seed of a repeat
    fixed: bool = False
    long: bool = False
    complete_rows: bool = False
    accounts: bool = True
    gpu: bool = False


ARMS = {
    "m1-fixed": Arm("m1", fixed=True),
    "m1-long": Arm("m1", long=True, gpu=True),
    "m1-huber": Arm("m1", loss="huber"),
    "m1-class": Arm("m1", loss="ordinal"),
    "m2-squared": Arm("m2", gpu=True),
    "m2-class": Arm("m2", loss="ordinal", gpu=True),
    "m1-repeat-1": Arm("m1", repeat=1, signals=False),
    "m1-repeat-2": Arm("m1", repeat=2, signals=False),
    "m1-complete": Arm("m1", tuned=False, complete_rows=True),
    "l1-complete": Arm("l1", tuned=False, complete_rows=True),
    "m1-noaccounts": Arm("m1", tuned=False, accounts=False),
    "l1-noaccounts": Arm("l1", tuned=False, accounts=False),
}

# The nine inputs from the accounts, which the ``noaccounts`` arms do without.
ACCOUNTS = (
    "BMdec",
    "BookLeverage",
    "RoE",
    "AssetGrowth",
    "GP",
    "NOA",
    "ShareIss1Y",
    "NetDebtFinance",
    "Accruals",
)
# The retuning date under which the one study of M1-fixed is filed.
FIXED_DATE = Month(2008, 1).index
# The window of M1-long, in months: more than the panel has.
_LONG_MONTHS = 10_000

_SWAP = "swap"
_FIXED_STAGE = "tune-m1-fixed"
_DEVELOPMENT = "development"
_UNIVERSES = ("ig", "hy")
# Set to 1 before a pool starts: otherwise each of its processes starts a thread
# for every core.
_THREADS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "POLARS_MAX_THREADS")
# The columns of a trust check are losses, log spreads and signals near zero.
_TOLERANCE = 1e-6
_WORKER = (sys.executable, "-m", "cvml.run_variants")

_log = logging.getLogger(__name__)

Floats = NDArray[np.float64]


# --- the studies and units -----------------------------------------------------


def listed_arms(period: str, arms: Iterable[str] | None = None) -> list[str]:
    """The arms of a period, in the order of :data:`ARMS`: the holdout has no repeats.

    ``period`` is ``development`` or ``holdout`` and ``arms`` some of :data:`ARMS`,
    all of them when not given. Raises :class:`ValueError` for a name that is not an
    arm.
    """
    wanted = set(ARMS if arms is None else arms)
    unknown = wanted - set(ARMS)
    if unknown:
        raise ValueError(f"no such arm: {', '.join(sorted(unknown))}")
    return [
        name
        for name, arm in ARMS.items()
        if name in wanted and not (arm.repeat and period != _DEVELOPMENT)
    ]


def _dates(period: str, config: Config, months: Iterable[int] | None) -> list[int]:
    """The retuning dates of the development run: those of protocols A and B."""
    found = run_signals.studies("m1", period, config, months)
    return sorted({study.month for study in found})


def studies(
    name: str,
    period: str,
    config: Config | None = None,
    months: Iterable[int] | None = None,
) -> list[tune.Study]:
    """The tuning studies of an arm, IG first; none for an arm without tuning.

    ``name`` is a key of :data:`ARMS`, ``period`` is ``development`` or ``holdout``,
    ``config`` defaults to the settings file and ``months`` are some of the formation
    months of the period. M1-fixed has one study a universe, filed under
    :data:`FIXED_DATE` and scored on ``models.fixed_score_months``; the holdout has
    none. A repeat is tuned at ``models.repeat_dates``. The other arms are tuned at
    every retuning date that protocol B uses. M1-huber's threshold and the device are
    not set here. Raises :class:`KeyError` for another name.
    """
    config = config or load_config()
    arm = ARMS[name]
    if not arm.tuned or (period != _DEVELOPMENT and (arm.fixed or arm.repeat)):
        return []
    if arm.fixed:
        dates = [FIXED_DATE]
    elif arm.repeat:
        repeated = {month.index for month in config.models.repeat_dates}
        dates = [date for date in _dates(period, config, months) if date in repeated]
    else:
        wanted = run_signals.formation_months(period, config) if months is None else months
        dates = sorted({common.retuning_date(month, "b", config) for month in wanted})
    scored = tuple(m.index for m in config.models.fixed_score_months) if arm.fixed else None
    return [
        tune.Study(
            name,
            arm.model,
            universe,
            date,
            loss=arm.loss,
            score_months=scored,
            assignment=arm.repeat,
            search_seed=arm.repeat,
            train_months=_LONG_MONTHS if arm.long else None,
            half_life_months=float("inf") if arm.long else None,
        )
        for universe in _UNIVERSES
        for date in dates
    ]


def swap_units(
    period: str, config: Config | None = None, months: Iterable[int] | None = None
) -> list[str]:
    """``swap/<universe>/<date>/<source>``: every date's settings at every other date.

    ``period`` is ``development`` or ``holdout``, ``config`` defaults to the settings
    file and ``months`` are some of the formation months. The dates are those of M1's
    studies in the development run, and ``fixed`` is a source at each of them. The
    holdout has no swap.
    """
    config = config or load_config()
    if period != _DEVELOPMENT:
        return []
    dates = _dates(period, config, months)
    return [
        f"{_SWAP}/{universe}/{month_text(date)}/{source}"
        for universe in _UNIVERSES
        for date in dates
        for source in [*(month_text(other) for other in dates if other != date), "fixed"]
    ]


def _tune_stage(name: str) -> str:
    """The stage that holds the studies of an arm.

    M1-fixed has a stage of its own, so that the holdout can name it. XGBoost and
    PyTorch get GPU stages of their own, so that no process uses both.
    """
    arm = ARMS[name]
    if arm.fixed:
        return _FIXED_STAGE
    if arm.gpu:
        return "tune-m2-variants" if arm.model == "m2" else "tune-m1-long"
    return "tune-variants"


def _signal_stage(name: str) -> str:
    arm = ARMS[name]
    if arm.gpu:
        return "signals-m2-variants" if arm.model == "m2" else "signals-m1-long"
    return "signals-variants"


# --- the run -------------------------------------------------------------------


def run(
    period: str,
    *,
    job_dir: Path,
    commit: str,
    months: Iterable[int] | None = None,
    arms: Iterable[str] | None = None,
    listing_dir: Path | None = None,
    development_dir: Path | None = None,
    panel_file: Path | None = None,
    stock_file: Path | None = None,
    worker: Sequence[str] = _WORKER,
    gpu_device: str = "cuda",
) -> int:
    """Run the stages under ``job_dir/run`` and write the results; 0 when all is complete.

    ``period`` is ``development`` or ``holdout``, ``job_dir`` the job folder,
    ``commit`` the commit id of the code and ``months`` some formation months (all
    when not given). ``arms`` are some of :data:`ARMS`; the swap is run when
    ``m1-fixed`` is among them. ``listing_dir`` holds the ``signals.json`` of
    ``period`` and ``development_dir`` the ``variants.json`` of the development run,
    which only the holdout reads; both default to the repository's ``results``.
    ``panel_file`` and ``stock_file`` name the raw tables that the development run
    read, when they are not the pinned ones. ``worker`` starts a worker process and
    ``gpu_device`` is where M1-long and the nets are trained.

    Returns 1 when the raw files do not verify or a stage fails. Raises
    :class:`ValueError` if the development run was made with other settings, raw
    files or folds, or for a wrong month or arm.
    """
    run_signals.check_period(period)
    config = load_config()
    if months is not None:
        months = sorted(set(months))
        run_signals.signal_units("m1", "b", period, config, months)  # raises on a wrong month
    job_dir = job_dir.resolve()
    names = listed_arms(period, arms)
    if (panel_file is None) != (stock_file is None):
        raise ValueError("pass both panel_file and stock_file, or neither")
    if panel_file is None:
        # Before the first worker: a missing or writable raw file stops the run here.
        if manifest.main(["verify"]):
            return 1
        raw_hash = _hash_of(file.sha256 for file in _pinned_files())
    else:
        assert stock_file is not None
        raw_hash = _hash_of(_file_digest(path) for path in (panel_file, stock_file))

    key, sources = _development_run(period, commit, raw_hash, listing_dir, job_dir, config)
    stages: dict[str, tuple[Path, Key]] = {}
    if "m1-fixed" in names:
        if period == _DEVELOPMENT:
            stages[_FIXED_STAGE] = (job_dir / "run" / _FIXED_STAGE, key)
        else:
            root, fixed_key = run_signals.stage(
                _FIXED_STAGE, _DEVELOPMENT, listing_dir=development_dir, job_dir=job_dir
            )
            _require("settings_hash", fixed_key.settings_hash, key.settings_hash, _FIXED_STAGE)
            stages[_FIXED_STAGE] = (root, fixed_key)

    def stored(name: str) -> list[Any]:
        root, stage_key = stages[name]
        return [str(root), asdict(stage_key)]

    def call(name: str, units: Sequence[str], spec: dict[str, Any]) -> _Call:
        root = job_dir / "run" / name
        stages[name] = (root, key)
        spec = {**spec, **sources, "period": period, "device": gpu_device}
        command = [*worker, "--worker", json.dumps(spec)]
        return _Call(name, [Unit(unit, key) for unit in units], command, root)

    def tuning(stage_name: str) -> list[_Call]:
        units = [
            study.unit_name(trial)
            for name in names
            if _tune_stage(name) == stage_name
            for study in studies(name, period, config, months)
            for trial in range(config.models.tuning_trials)
        ]
        return [call(stage_name, units, {"stage": "tune"})] if units else []

    def signalling(stage_name: str) -> list[_Call]:
        here = [n for n in names if ARMS[n].signals and _signal_stage(n) == stage_name]
        if not here:
            return []
        units = [
            unit
            for name in here
            for unit in run_signals.signal_units(name, "b", period, config, months)
        ]
        tuned = {name: stored(_tune_stage(name)) for name in here if ARMS[name].tuned}
        return [call(stage_name, units, {"stage": "fits", "tuned": tuned})]

    def swapping() -> list[_Call]:
        units = swap_units(period, config, months) if "m1-fixed" in names else []
        if not units:
            return []
        # Imported here: the workers need neither it nor what it imports.
        from cvml.evaluate import adapting

        # Which of a date's own trials are fitted again depends on their losses.
        dates = _dates(period, config, months)
        _, issuers = adapting.study_tables(_stored(sources["m1"]), "m1", dates, 0, config)
        units += adapting.own_fits(issuers, config)
        return [call(_SWAP, units, {"stage": _SWAP, "fixed": stored(_FIXED_STAGE)})]

    # The fixed study comes first on the CPU: the swap and M1-fixed's signals read it.
    fixed = tuning(_FIXED_STAGE) if period == _DEVELOPMENT else []
    on_cpu = [*fixed, *tuning("tune-variants"), *swapping(), *signalling("signals-variants")]
    on_gpu = [
        *tuning("tune-m1-long"),
        *signalling("signals-m1-long"),
        *tuning("tune-m2-variants"),
        *signalling("signals-m2-variants"),
    ]
    code = _together(on_cpu, on_gpu) if on_gpu else _in_turn(on_cpu)
    if code:
        return code

    folder = run_signals.results_dir(period, job_dir)
    folder.mkdir(parents=True, exist_ok=True)
    out = job_dir.parents[1]  # a job folder is out/<name>/<commit12>
    signalled = [name for name in names if ARMS[name].signals]
    trials = {name: _tune_stage(name) for name in names if ARMS[name].tuned}
    if _SWAP in stages:
        trials[_SWAP] = _SWAP
    listing = {
        "period": period,
        "stages": {
            name: {"root": root.relative_to(out).as_posix(), "key": asdict(stage_key)}
            for name, (root, stage_key) in stages.items()
        },
        "signals": {f"{name}/b": _signal_stage(name) for name in signalled},
        "trials": trials,
    }
    _replace(folder / run_signals.LISTINGS[1], json.dumps(listing, indent=1) + "\n")

    inputs = _read_inputs(sources["inputs"])
    tables = [
        _fit_table(name, stages[_signal_stage(name)], inputs, period, config, months)
        for name in signalled
    ]
    if tables:
        fit = pl.concat(tables)
        _replace(folder / "fit_variants.csv", fit.write_csv())
        _log.info("wrote variants.json and fit_variants.csv (%d rows)", fit.height)
    return 0


def _development_run(
    period: str,
    commit: str,
    raw_hash: str,
    listing_dir: Path | None,
    job_dir: Path,
    config: Config,
) -> tuple[Key, dict[str, list[Any]]]:
    """The key of the variant stages, and where the development run's stages are.

    Raises if that run was made with other settings, raw files or folds.
    """
    found = {
        short: run_signals.stage(name, period, listing_dir=listing_dir, job_dir=job_dir)
        for short, name in (("inputs", "inputs"), ("l1", "tune-l1"), ("m1", "tune-m1"))
    }
    root, inputs_key = found["inputs"]
    _require("settings_hash", inputs_key.settings_hash, calendar.settings_hash(), "inputs")
    _require("input_hash", inputs_key.input_hash, raw_hash, "inputs")
    inputs = _read_inputs([str(root), asdict(inputs_key)])
    digest = common.folds_digest(inputs.keys, config)
    _require("folds_digest", inputs_key.folds_digest, digest, "inputs")
    mark = read_mark(root / "inputs", inputs_key)
    assert mark is not None  # it was just read
    tables_hash = _hash_of(sha256 for _, sha256 in mark.files.values())
    for short in ("l1", "m1"):
        other = found[short][1]
        stage_name = f"tune-{short}"
        _require("settings_hash", other.settings_hash, inputs_key.settings_hash, stage_name)
        _require("input_hash", other.input_hash, tables_hash, stage_name)
        _require("folds_digest", other.folds_digest, digest, stage_name)
    key = Key(commit, inputs_key.settings_hash, tables_hash, digest)
    return key, {short: [str(root), asdict(k)] for short, (root, k) in found.items()}


def _require(field: str, found: str | None, wanted: str | None, stage_name: str) -> None:
    if found != wanted:
        raise ValueError(
            f"stage {stage_name!r} of the development run was made with another {field}; "
            "the variants must not be made on it"
        )


def _fit_table(
    name: str,
    where: tuple[Path, Key],
    inputs: Inputs,
    period: str,
    config: Config,
    months: Iterable[int] | None,
) -> pl.DataFrame:
    """The rows of ``fit_variants.csv`` for one arm; a class arm has no r2 and mse."""
    root, key = where
    units = run_signals.signal_units(name, "b", period, config, months)
    signal = pl.concat(load_unit(root / unit, key)["signal"] for unit in units)
    table = run_signals.fit_table(signal, inputs, name, "b")
    if ARMS[name].loss != "ordinal":
        return table
    missing = pl.lit(None, pl.Float64)
    return table.with_columns(r2=missing, mse=missing)


# --- the runner ----------------------------------------------------------------


class _Call(NamedTuple):
    """One stage for the supervisor."""

    name: str
    units: list[Unit]
    command: list[str]
    root: Path


def _in_turn(calls: Sequence[_Call]) -> int:
    """Supervise one stage after another; stops at the first that fails."""
    for call in calls:
        started = time.monotonic()
        print(f"stage {call.name}: {len(call.units)} units", flush=True)
        code = supervise(call.units, call.command, call.root, absolute_tolerance=_TOLERANCE)
        ended = "failed" if code else "complete"
        print(f"stage {call.name}: {ended} after {time.monotonic() - started:.0f} s", flush=True)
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
    """SHA-256 of the sorted file hashes, as the development run's keys hold it."""
    return hashlib.sha256("\n".join(sorted(hashes)).encode()).hexdigest()


def _file_digest(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _replace(path: Path, text: str) -> None:
    """Write a file so that it is never seen half written."""
    partial = path.with_name(f".{path.name}.{os.getpid()}")
    partial.write_text(text)
    partial.replace(path)


# --- the inputs of a worker ----------------------------------------------------


@dataclass(frozen=True)
class _Shared:
    """One copy on disk of what the fits read, for every process of a pool to map."""

    folder: Path
    key: Key

    def keys(self) -> pl.DataFrame:
        return _keys(self.folder, self.key)

    def array(self, name: str) -> NDArray[Any]:
        return _array(self.folder, name)

    def __call__(self, study: tune.Study) -> tuple[pl.DataFrame, Floats, Floats]:
        """The key table, inputs and target of a study, as :data:`cvml.models.tune.Load`."""
        arm = ARMS[study.arm]
        target = "classes" if arm.loss == "ordinal" else "y"
        return self.keys(), self.array(_matrix(arm)), self.array(target)


@cache
def _keys(folder: Path, key: Key) -> pl.DataFrame:
    return load_unit(folder / "keys", key)["keys"]


@cache
def _issuers(folder: Path, key: Key) -> tuple[pl.Series, NDArray[np.int64]]:
    """The issuer groups of the panel, and the number of each row's group among them."""
    groups = issuer_groups(_keys(folder, key))
    names = groups.unique().sort()
    codes = groups.replace_strict(names, np.arange(len(names)), return_dtype=pl.Int64).to_numpy()
    return names, codes


@cache
def _array(folder: Path, name: str) -> NDArray[Any]:
    found: NDArray[Any] = np.load(folder / f"{name}.npy", mmap_mode="r")
    return found


def _matrix(arm: Arm) -> str:
    """The name of the input matrix that an arm reads."""
    kind = {"l1": "linear", "m1": "tree", "m2": "net"}[arm.model]
    return kind if arm.accounts else f"{kind}-noaccounts"


def _stored(where: list[Any]) -> tuple[Path, Key]:
    """The root and key of a stage, from how a worker's spec holds them."""
    root, key = where
    return Path(root), Key(**key)


def _read_inputs(where: list[Any]) -> Inputs:
    """The tables of the development run's stage ``inputs``."""
    root, key = _stored(where)
    return Inputs(**load_unit(root / "inputs", key))


def _kept_columns() -> list[str]:
    """The inputs of a ``noaccounts`` tree model, in the order of the tree inputs."""
    return [entry.name for entry in REGISTRY if entry.name not in ACCOUNTS]


def _built(name: str, inputs: Inputs, config: Config) -> NDArray[Any]:
    """One of the arrays of :class:`_Shared`, from the tables of stage ``inputs``."""
    if name == "tree":
        return inputs.tree.to_numpy()
    if name == "tree-noaccounts":
        return inputs.tree.select(_kept_columns()).to_numpy()
    if name == "linear":
        return linear.l1_design(inputs.linear)
    if name == "linear-noaccounts":
        # A rank and its missing flag go together; no spline or interaction holds one.
        keep = [column.removesuffix("_missing") not in ACCOUNTS for column in linear.L1_COLUMNS]
        return linear.l1_design(inputs.linear)[:, np.array(keep)]
    if name == "net":
        # Imported here: only the net needs its module.
        from cvml.models import mlp

        return mlp.design(inputs.linear)
    if name == "y":
        return inputs.target["y"].to_numpy()
    if name == "complete":
        return np.isfinite(inputs.tree.to_numpy()).all(axis=1)
    bonds = inputs.keys.with_columns(inputs.target["cs"])
    if name == "classes":
        return ordinal.labels(bonds, config.base_seed)
    if name == "places":
        return ordinal.spread_ranks(bonds, config.base_seed)
    raise ValueError(f"no such array: {name}")


@contextlib.contextmanager
def _shared(spec: dict[str, Any], arrays: Iterable[str]) -> Iterator[_Shared]:
    """``arrays``, each built once, in a new folder that goes at the end."""
    config = load_config()
    _, key = _stored(spec["inputs"])
    with tempfile.TemporaryDirectory(prefix="shared-") as folder:
        inputs = _read_inputs(spec["inputs"])
        for name in sorted(set(arrays)):
            np.save(Path(folder) / f"{name}.npy", _built(name, inputs, config))
        write_unit(Path(folder) / "keys", key, {"keys": inputs.keys})
        del inputs
        yield _Shared(Path(folder), key)


# --- the workers ---------------------------------------------------------------


def _chosen(where: list[Any], study: tune.Study, config: Config) -> dict[str, float]:
    """The settings of the best trial of a finished study in the stage ``where``."""
    root, key = _stored(where)
    return tune.chosen(tune.load_trials(study, key, root, config), study.model)[0]


def _threshold(spec: dict[str, Any], universe: str, date: int, config: Config) -> float:
    """The Huber threshold, from L1's study in the development run."""
    root, key = _stored(spec["l1"])
    return tune.huber_threshold(universe, date, key, root, config)


def _tune_worker(spec: dict[str, Any], task: Task) -> None:
    config = load_config()
    wanted = {unit.name.rsplit("/", 1)[0] for unit in task.units}
    found = [
        study
        for name in listed_arms(spec["period"])
        for study in studies(name, spec["period"], config)
        if study.name in wanted
    ]
    on_gpu = [ARMS[study.arm].gpu for study in found]
    found = [
        replace(
            study,
            device=spec["device"] if ARMS[study.arm].gpu else "cpu",
            huber_slope=_threshold(spec, study.universe, study.month, config)
            if study.loss == "huber"
            else None,
        )
        for study in found
    ]
    arrays = [_matrix(ARMS[study.arm]) for study in found]
    arrays += ["classes" if study.loss == "ordinal" else "y" for study in found]
    with _shared(spec, arrays) as load:
        processes = 1 if any(on_gpu) else _processes()
        tune.tune(found, load, task.units, task.root, task.out, config, processes)


@dataclass(frozen=True)
class _Swap:
    """One unit of the swap: the settings of ``source`` scored at the date of ``study``."""

    study: tune.Study
    source: str
    unit: Unit
    settings: dict[str, float]
    shared: _Shared
    out: Path
    config: Config


def _swap_worker(spec: dict[str, Any], task: Task) -> None:
    # For every process a pool of this stage starts.
    os.environ.update(dict.fromkeys(_THREADS, "1"))
    config = load_config()

    @cache
    def settings(universe: str, source: str) -> dict[str, float]:
        if source == "fixed":
            study = tune.Study("m1-fixed", "m1", universe, FIXED_DATE)
            return _chosen(spec["fixed"], study, config)
        study = tune.Study("m1", "m1", universe, month_index(source))
        return _chosen(spec["m1"], study, config)

    with _shared(spec, ["tree", "y"]) as shared:
        jobs = []
        for unit in task.units:
            _, universe, text, source = unit.name.split("/")
            study = tune.Study("m1", "m1", universe, month_index(text), device="cpu")
            if source.startswith("own-"):
                root, key = _stored(spec["m1"])
                trial = study.unit_name(int(source.removeprefix("own-")))
                chosen = tune.chosen(load_unit(root / trial, key)["trial"], "m1")[0]
            else:
                chosen = settings(universe, source)
            jobs.append(_Swap(study, source, unit, chosen, shared, task.out, config))
        _side_by_side(_swap, jobs)


def _trial_splits(study: tune.Study, keys: pl.DataFrame, config: Config) -> list[Split]:
    """The fits of a trial of an M1 study: each fold of each scored month."""
    months = [study.month - lag for lag in config.models.score_lags]
    rows = common.in_play(keys, study.universe)
    return [
        split
        for split in protocol_b(keys, rows, months, config)
        if split.assignment == study.assignment
    ]


def _swap(job: _Swap) -> None:
    """Score one setting on the fits of a date's trials, by issuer group."""
    started = time.monotonic()
    study, config = job.study, job.config
    keys, y = job.shared.keys(), job.shared.array("y")
    scores = common.fit_splits(
        "m1",
        job.shared.array("tree"),
        y,
        _trial_splits(study, keys, config),
        job.settings,
        unit=f"{study.seed_text}/{job.source}",
        base_seed=config.base_seed,
    )
    # The sums of a tuning trial, so that the losses compare.
    rows = scores["row"].to_numpy()
    errors = tune.row_loss("squared", y[rows], scores["predicted"].to_numpy())
    names, codes = _issuers(job.shared.folder, job.shared.key)
    losses = pl.DataFrame(
        {
            "issuer_group": names,
            "loss_sum": np.bincount(codes[rows], weights=errors, minlength=len(names)),
            "rows": np.bincount(codes[rows], minlength=len(names)),
        }
    ).filter(pl.col("rows") > 0)
    write_unit(job.out / job.unit.name, job.unit.key, {"issuer_loss": losses})
    print(f"{job.unit.name}: written in {time.monotonic() - started:.1f} s", flush=True)


@dataclass(frozen=True)
class _Fit:
    """One unit of signals: an arm in one universe and formation month."""

    arm: str
    universe: str
    month: int
    unit: Unit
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

    @cache
    def settings(name: str, universe: str, date: int) -> tuple[dict[str, float], float | None]:
        arm = ARMS[name]
        if arm.tuned:
            study = tune.Study(name, arm.model, universe, FIXED_DATE if arm.fixed else date)
            chosen = _chosen(spec["tuned"][name], study, config)
        else:
            study = tune.Study(arm.model, arm.model, universe, date)
            chosen = _chosen(spec[arm.model], study, config)
        slope = _threshold(spec, universe, date, config) if arm.loss == "huber" else None
        return chosen, slope

    wanted = []
    arrays = []
    for unit in task.units:
        name, _, universe, text = unit.name.split("/")
        arm = ARMS[name]
        wanted.append((name, universe, month_index(text), unit))
        arrays += [_matrix(arm), "y"]
        arrays += ["classes", "places"] if arm.loss == "ordinal" else []
        arrays += ["complete"] if arm.complete_rows else []
    with _shared(spec, arrays) as shared:
        jobs = []
        for name, universe, month, unit in wanted:
            chosen, slope = settings(name, universe, common.retuning_date(month, "b", config))
            device = spec["device"] if ARMS[name].gpu else "cpu"
            jobs.append(
                _Fit(
                    name,
                    universe,
                    month,
                    unit,
                    chosen,
                    slope,
                    shared,
                    task.out,
                    config,
                    device,
                )
            )
        if any(ARMS[job.arm].gpu for job in jobs):
            for job in jobs:
                _fit(job)
        else:
            _side_by_side(_fit, jobs)


def _processes() -> int:
    """How many processes a CPU stage runs side by side."""
    return int(os.environ.get("CVML_THREADS") or 1)


def _side_by_side[T](function: Callable[[T], None], jobs: Sequence[T]) -> None:
    """``function`` of every job, on ``$CVML_THREADS`` processes."""
    processes = _processes()
    if processes > 1:
        pool_map(function, jobs, processes)
    else:
        for job in jobs:
            function(job)


def _fit(job: _Fit) -> None:
    """Fit one month with every fold assignment (and net seed) and write its unit."""
    started = time.monotonic()
    arm, config = ARMS[job.arm], job.config
    keys = job.shared.keys()
    rows = common.in_play(keys, job.universe)
    if arm.complete_rows:
        rows = rows & job.shared.array("complete")
    if arm.long:
        window = replace(config.protocol, train_months=_LONG_MONTHS, half_life_months=float("inf"))
        splits = list(protocol_b(keys, rows, [job.month], replace(config, protocol=window)))
    else:
        splits = list(protocol_b(keys, rows, [job.month], config))
    y = job.shared.array("y")
    classes = arm.loss == "ordinal"
    predictions = ["p1", "p2", "p3", "p4"] if classes else ["predicted"]
    whole = dict.fromkeys(("row", "assignment", "fold", "seed"), pl.Int64)
    scores = pl.DataFrame(schema={**whole, **dict.fromkeys(predictions, pl.Float64)})
    if splits:  # else no bond to signal: the unit is finished, with empty tables
        columns = None
        if arm.model == "m1" and not arm.accounts:
            columns = _kept_columns()
        scores = common.fit_splits(
            arm.model,
            job.shared.array(_matrix(arm)),
            job.shared.array("classes") if classes else y,
            splits,
            job.settings,
            # The unit's name without the arm: every arm draws what M1 and M2 draw.
            unit=f"b/{job.universe}/{month_text(job.month)}",
            base_seed=config.base_seed,
            loss=arm.loss,
            huber_slope=job.huber_slope,
            seeds=config.models.net_seeds_per_assignment if arm.model == "m2" else 1,
            device=job.device,
            columns=columns,
        ).sort("assignment", "seed", "row")
    now = np.flatnonzero(rows & (keys["month"].to_numpy() == job.month))
    scored = scores["row"].to_numpy()
    if not classes:
        # The average over assignments and seeds.
        place = np.searchsorted(now, scored)
        total = np.bincount(place, weights=scores["predicted"].to_numpy(), minlength=now.size)
        signal = y[now] - total / np.bincount(place, minlength=now.size)
    elif now.size:
        # One run is one assignment and seed, its folds put together.
        runs = scored.size // now.size
        if not np.array_equal(scored, np.tile(now, runs)):
            raise ValueError(f"{job.unit.name}: a run does not score every bond once")
        above = scores.select(predictions).to_numpy().reshape(runs, now.size, len(predictions))
        signal = ordinal.signal(above, job.shared.array("places")[now])
    else:
        signal = np.empty(0)
    ids = keys["cusip"]
    tables = {
        "scores": scores.select(
            ids.gather(scores["row"]).alias("cusip"), "assignment", "fold", "seed", *predictions
        ),
        "signal": pl.DataFrame(
            {
                "cusip": ids.gather(now),
                "month": pl.Series(np.full(now.size, job.month, dtype=np.int64)),
                "signal": signal,
            }
        ),
    }
    write_unit(job.out / job.unit.name, job.unit.key, tables)
    print(f"{job.unit.name}: written in {time.monotonic() - started:.1f} s", flush=True)


_WORKERS = {"tune": _tune_worker, _SWAP: _swap_worker, "fits": _fits_worker}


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

    parser = argparse.ArgumentParser(prog="python -m cvml.run_variants")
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
