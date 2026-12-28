"""Choose a model's settings at one retuning date, the same way for every model.

The objective is the model's own loss on held-out issuers (protocol B) in months
before the retuning date, never a return. Every study tries the same number of
settings: first ``models.shared_trials`` that depend on the search space alone,
then those of Optuna's tree-structured search.

Each trial is a unit of work of :mod:`cvml.checkpoint`, named
``<arm>/<universe>/<retuning month>/trial-<nnn>`` and holding two tables:

* ``trial``, one row: its number, the settings, the ``loss`` (the mean over all
  scored rows of all fits, unweighted), the number of ``rows``, the
  ``median_abs_residual``, missing for the class arms, and ``diverged``.
* ``issuer_loss``: ``loss_sum`` and ``rows`` of every ``issuer_group`` scored.

A net whose training diverges does not stop a study. The whole trial then counts
as if it had predicted the same for every bond: 0, or for the class arms 0.8,
0.6, 0.4 and 0.2 of being above the four cuts. So its loss is finite and poor.

The search's random state is not saved: :func:`tune` starts the search again with
its seed and answers the finished trials with their saved losses.
"""

import os
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import optuna
import polars as pl
from numpy.typing import NDArray
from optuna.distributions import BaseDistribution, FloatDistribution, IntDistribution

from cvml.checkpoint import Key, Missing, load_unit, write_unit
from cvml.config import Config
from cvml.models.common import Loss, ModelName, fit_splits, in_play, unit_seed
from cvml.models.protocol import Split, issuer_groups, protocol_b
from cvml.supervise import Unit, pool_map

__all__ = [
    "KEY_COLUMNS",
    "Load",
    "Space",
    "Study",
    "chosen",
    "huber_threshold",
    "load_trials",
    "row_loss",
    "shared_settings",
    "tune",
]

# Optuna would otherwise report every study it creates.
optuna.logging.set_verbosity(optuna.logging.WARNING)

# The table a study is given: who and when. Never the panel, which holds returns.
KEY_COLUMNS = ("cusip", "month", "date", "permno", "issuer_cusip", "hy", "eligible")
# Set to 1 before a pool starts, so that every process of it keeps to one core.
_THREADS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "POLARS_MAX_THREADS")
# A float setting this close to an end, as a share of the range, is on the edge.
_EDGE = 0.01

# Setting name to (low, high, kind), with kind int, log_int, float or log.
Space = Mapping[str, tuple[float, float, str]]


@dataclass(frozen=True)
class Study:
    """One search: an arm in one universe at one retuning date.

    ``arm`` names the units (``l1``, ``m1-huber``, ...) and ``model`` says what is
    fitted. ``month`` is the retuning date; only earlier months are trained on or
    scored. The other fields default to the main rule: scored
    ``models.score_lags`` months before ``month``, the first fold assignment, the
    window of the protocol. ``device`` defaults to the GPU for the net and the CPU
    otherwise.
    """

    arm: str
    model: ModelName
    universe: str
    month: int
    loss: Loss = "squared"
    huber_slope: float | None = None
    score_months: tuple[int, ...] | None = None
    assignment: int = 0
    search_seed: int = 0
    train_months: int | None = None
    half_life_months: float | None = None
    device: str | None = None

    @property
    def seed_text(self) -> str:
        """The name without the arm, so that arms share their random draws."""
        year, month = divmod(self.month - 1, 12)
        return f"{self.universe}/{year}-{month + 1:02d}"

    @property
    def name(self) -> str:
        """``<arm>/<universe>/<retuning month>``."""
        return f"{self.arm}/{self.seed_text}"

    def unit_name(self, trial: int) -> str:
        """The name of the unit of work of trial number ``trial``."""
        return f"{self.name}/trial-{trial:03d}"

    def units(self, key: Key, config: Config) -> list[Unit]:
        """The units of all its trials, in order, each with ``key``.

        ``config`` gives the number of trials.
        """
        return [Unit(self.unit_name(i), key) for i in range(config.models.tuning_trials)]


# The key table (KEY_COLUMNS), the inputs the study's model reads and its target,
# each with one row per panel row. A class arm's target has four columns.
Load = Callable[[Study], tuple[pl.DataFrame, NDArray[np.float64], NDArray[np.float64]]]


def tune(
    studies: Sequence[Study],
    load: Load,
    units: Sequence[Unit],
    root: Path,
    out: Path,
    config: Config,
    processes: int = 1,
) -> None:
    """Compute the trials named in ``units`` and write each under ``out``.

    This is the work of a worker of :func:`cvml.supervise.supervise`: pass the task's
    ``units``, ``root`` and ``out``. Earlier trials of a study are read from
    ``root``. ``studies`` are the :class:`Study` objects the units belong to and
    ``load`` gives each its data, as :data:`Load` says. ``config`` gives the number
    of trials, the seed and the protocol.

    A study's trials run one after another. Studies on the CPU run side by side, one
    to a process, on up to ``processes`` of them, the investment-grade ones first;
    then ``load`` must be importable by name. Studies on the GPU run one after
    another in this process. Returns nothing.

    Raises :class:`ValueError` for a unit of no study, data of the wrong shape or
    finished trials that do not fit the search, and
    :class:`~cvml.checkpoint.CheckpointError` for a missing or damaged earlier trial.
    """
    wanted = {unit.name: unit.key for unit in units}
    jobs = []
    for study in studies:
        asked = [i for i in range(config.models.tuning_trials) if study.unit_name(i) in wanted]
        if asked:
            names = frozenset(study.unit_name(i) for i in asked)
            key = wanted[study.unit_name(asked[0])]
            jobs.append(_Job(study, load, names, key, asked[-1], root, out, config))
    unknown = set(wanted) - {name for job in jobs for name in job.wanted}
    if unknown:
        raise ValueError(f"no study for the units: {', '.join(sorted(unknown)[:5])}")

    jobs.sort(key=lambda job: job.study.universe != "ig")  # the larger universe first
    cpu = [job for job in jobs if _device(job.study) == "cpu"]
    if processes > 1 and cpu:
        os.environ.update(dict.fromkeys(_THREADS, "1"))
        pool_map(_run, cpu, processes)
    else:
        for job in cpu:
            _run(job)
    for job in jobs:
        if _device(job.study) != "cpu":
            _run(job)


@dataclass(frozen=True)
class _Job:
    """The part of a study that one call of :func:`tune` has to do."""

    study: Study
    load: Load
    wanted: frozenset[str]
    key: Key
    last: int
    root: Path
    out: Path
    config: Config


def _run(job: _Job) -> None:
    study, config = job.study, job.config
    keys, X, y = job.load(study)
    if sorted(keys.columns) != sorted(KEY_COLUMNS):
        raise ValueError(f"the key table must hold exactly {', '.join(KEY_COLUMNS)}")
    if len(y) != keys.height:
        raise ValueError(f"y must have the {keys.height} rows of the panel")
    splits = _splits(study, keys, config)
    groups = issuer_groups(keys)
    names = groups.unique().sort()
    codes = groups.replace_strict(names, np.arange(len(names)), return_dtype=pl.Int64).to_numpy()

    distributions = _distributions(_space(study.model))
    sampler = optuna.samplers.TPESampler(
        seed=unit_seed(f"{study.seed_text}/search-{study.search_seed}", config.base_seed),
        constant_liar=False,
    )
    search = optuna.create_study(sampler=sampler)
    for settings in shared_settings(_space(study.model), config):
        search.enqueue_trial(settings)

    for number in range(job.last + 1):
        trial = search.ask(distributions)
        name = study.unit_name(number)
        folder = (job.out if name in job.wanted else job.root) / name
        try:
            saved = load_unit(folder, job.key)["trial"].row(0, named=True)
        except Missing:
            if name not in job.wanted:
                raise
        else:
            if {setting: saved.get(setting) for setting in trial.params} != trial.params:
                raise ValueError(
                    f"{folder}: the finished trial holds other settings than the search "
                    "suggests; the study has changed"
                )
            search.tell(trial, saved["loss"])
            continue
        diverged = False
        try:
            scores = fit_splits(
                study.model,
                X,
                y,
                splits,
                trial.params,
                unit=f"{study.seed_text}/trial-{number:03d}",
                base_seed=config.base_seed,
                loss=study.loss,
                huber_slope=study.huber_slope,
                device=_device(study),
            )
        except ValueError as error:
            if not _is_divergence(study.model, error):
                raise
            scores, diverged = _no_difference(splits, study.loss), True
        tables = _tables(study, number, trial.params, y, scores, codes, names)
        tables["trial"] = tables["trial"].with_columns(diverged=pl.lit(diverged))
        write_unit(folder, job.key, tables)
        search.tell(trial, tables["trial"]["loss"].item())


def row_loss(
    loss: Loss,
    y: NDArray[np.float64],
    predicted: NDArray[np.float64],
    huber_slope: float | None = None,
) -> NDArray[np.float64]:
    """The loss of every row, by the formula the models are trained with.

    ``loss`` is ``squared`` (the squared residual), ``huber`` (the pseudo-Huber loss
    with ``huber_slope``) or ``ordinal`` (the log losses of the yes/no questions,
    added up). ``y`` and ``predicted`` have the same shape: one value per row, or one
    column per question for ``ordinal``, where ``predicted`` holds probabilities.
    Returns one value per row. Raises :class:`ValueError` for any other ``loss``, or
    ``huber`` without a positive ``huber_slope``.
    """
    if loss == "ordinal":
        p = np.clip(predicted, 1e-7, 1.0 - 1e-7)
        logs: NDArray[np.float64] = -(y * np.log(p) + (1.0 - y) * np.log1p(-p)).sum(axis=1)
        return logs
    residual = y - predicted
    if loss == "squared":
        return residual**2
    if loss != "huber" or not (huber_slope and huber_slope > 0):
        raise ValueError(f"not a loss with its threshold: {loss!r}, {huber_slope!r}")
    pseudo: NDArray[np.float64] = huber_slope**2 * (
        np.sqrt(1.0 + (residual / huber_slope) ** 2) - 1.0
    )
    return pseudo


def shared_settings(space: Space, config: Config) -> list[dict[str, float]]:
    """The settings every search tries first: random points, the same at every date.

    ``space`` is a model's ``SPACE`` and ``config`` gives the seed and their number.
    Returns one dictionary of settings per point. Raises :class:`ValueError` for an
    unknown kind of setting.
    """
    sampler = optuna.samplers.RandomSampler(seed=unit_seed("shared", config.base_seed))
    search = optuna.create_study(sampler=sampler)
    distributions = _distributions(space)
    return [search.ask(distributions).params for _ in range(config.models.shared_trials)]


def load_trials(study: Study, key: Key, root: Path, config: Config) -> pl.DataFrame:
    """The ``trial`` rows of a finished study, in order of the trials.

    ``study`` is the :class:`Study`, ``key`` the key its units were written with,
    ``root`` the folder that holds them and ``config`` gives their number. Returns
    the columns ``trial``, one per setting, ``loss``, ``rows``,
    ``median_abs_residual`` and ``diverged``. Raises
    :class:`~cvml.checkpoint.Missing` if a trial is not finished.
    """
    return pl.concat(
        load_unit(root / unit.name, unit.key)["trial"] for unit in study.units(key, config)
    )


def chosen(trials: pl.DataFrame, model: ModelName) -> tuple[dict[str, float], list[str]]:
    """The settings of the best trial, and which of them sit on the edge of their range.

    ``trials`` is a table of :func:`load_trials` and ``model`` is ``l1``, ``m1`` or
    ``m2``. Best is the smallest loss, then the smallest trial number. Returns the
    settings by name and the names on an edge. A whole number is on the edge when it
    is an end of its range, another one when it is within a hundredth of the range of
    an end, on the scale it is searched in. Raises :class:`ValueError` for an unknown
    model.
    """
    space = _space(model)
    best = trials.sort("loss", "trial").row(0, named=True)
    settings = {name: best[name] for name in space}
    edges = []
    for name, (low, high, kind) in space.items():
        value = settings[name]
        if kind in ("int", "log_int"):
            on_edge = value in (low, high)
        else:
            scale = np.log if kind == "log" else np.asarray
            share = (scale(value) - scale(low)) / (scale(high) - scale(low))
            on_edge = bool(min(share, 1.0 - share) <= _EDGE)
        if on_edge:
            edges.append(name)
    return settings, edges


def huber_threshold(universe: str, month: int, key: Key, root: Path, config: Config) -> float:
    """The Huber threshold of a universe at a retuning date.

    ``universe`` is ``ig`` or ``hy`` and ``month`` the retuning date. ``key`` and
    ``root`` point at the finished study of L1 there, and ``config`` gives the factor
    ``models.huber_k``. The result is ``huber_k * 1.4826 *`` the median absolute
    residual of L1's best trial, in units of the target. Raises
    :class:`~cvml.checkpoint.Missing` if that study is not finished.
    """
    study = Study("l1", "l1", universe, month)
    best = load_trials(study, key, root, config).sort("loss", "trial").row(0, named=True)
    return config.models.huber_k * 1.4826 * float(best["median_abs_residual"])


def _space(model: ModelName) -> Space:
    """The ``SPACE`` of the model's module, imported only when it is needed."""
    if model == "l1":
        from cvml.models.linear import SPACE
    elif model == "m1":
        from cvml.models.xgb import SPACE
    elif model == "m2":
        from cvml.models.mlp import SPACE
    else:
        raise ValueError(f"unknown model: {model!r}")
    return SPACE


def _distributions(space: Space) -> dict[str, BaseDistribution]:
    """The space as Optuna reads it, in the order of the names."""
    distributions: dict[str, BaseDistribution] = {}
    for name, (low, high, kind) in sorted(space.items()):
        if kind in ("int", "log_int"):
            distributions[name] = IntDistribution(int(low), int(high), log=kind == "log_int")
        elif kind in ("float", "log"):
            distributions[name] = FloatDistribution(low, high, log=kind == "log")
        else:
            raise ValueError(f"{name}: unknown kind of setting: {kind!r}")
    return distributions


def _device(study: Study) -> str:
    return study.device or ("cuda" if study.model == "m2" else "cpu")


def _splits(study: Study, keys: pl.DataFrame, config: Config) -> list[Split]:
    """The fits of every trial: each fold of each scored month, under one assignment."""
    if (study.month - 1) % 12 + 1 not in config.models.retune_months:
        raise ValueError(f"{study.name}: not a retuning month")
    months = study.score_months or tuple(study.month - lag for lag in config.models.score_lags)
    if max(months) >= study.month:
        raise ValueError(f"{study.name}: only months before the retuning month may be scored")
    window = config.protocol
    if study.train_months is not None:
        window = replace(window, train_months=study.train_months)
    if study.half_life_months is not None:
        window = replace(window, half_life_months=study.half_life_months)
    rows = in_play(keys, study.universe)
    splits = [
        split
        for split in protocol_b(keys, rows, months, replace(config, protocol=window))
        if split.assignment == study.assignment
    ]
    empty = set(months) - {split.score_months[0] for split in splits}
    if empty:
        raise ValueError(f"{study.name}: nothing to score in months {sorted(empty)}")
    return splits


def _is_divergence(model: ModelName, error: ValueError) -> bool:
    """Whether ``error`` says that the training of a net diverged."""
    if model != "m2":
        return False
    # Imported here: only the net can diverge, and only it needs its module.
    from cvml.models import mlp

    return isinstance(error, mlp.DivergedError)


def _no_difference(splits: Sequence[Split], loss: Loss) -> pl.DataFrame:
    """The predictions a diverged trial counts as: the same for every bond."""
    rows = pl.DataFrame({"row": np.concatenate([split.score for split in splits])})
    if loss == "ordinal":
        return rows.with_columns(p1=pl.lit(0.8), p2=pl.lit(0.6), p3=pl.lit(0.4), p4=pl.lit(0.2))
    return rows.with_columns(predicted=pl.lit(0.0))


def _tables(
    study: Study,
    number: int,
    settings: Mapping[str, float],
    y: NDArray[np.float64],
    scores: pl.DataFrame,
    codes: NDArray[np.int64],
    names: pl.Series,
) -> dict[str, pl.DataFrame]:
    """The two tables of a trial, from the table of its predictions."""
    rows = scores["row"].to_numpy()
    truth = np.asarray(y)[rows]
    classes = study.loss == "ordinal"
    columns = ["p1", "p2", "p3", "p4"] if classes else ["predicted"]
    predicted = scores.select(columns).to_numpy().reshape(truth.shape)
    errors = row_loss(study.loss, truth, predicted, study.huber_slope)
    total = np.bincount(codes[rows], weights=errors, minlength=len(names))
    count = np.bincount(codes[rows], minlength=len(names))
    issuers = pl.DataFrame({"issuer_group": names, "loss_sum": total, "rows": count})
    residual = None if classes else float(np.median(np.abs(truth - predicted)))
    trial = pl.DataFrame(
        {
            "trial": number,
            **{name: [value] for name, value in settings.items()},
            "loss": float(total.sum()) / len(rows),
            "rows": len(rows),
            "median_abs_residual": pl.Series([residual], dtype=pl.Float64),
        }
    )
    return {"trial": trial, "issuer_loss": issuers.filter(pl.col("rows") > 0)}
