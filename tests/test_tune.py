"""The tuning budget, its blindness to later months, and resuming a study, on invented tables.

Run as a script, this file is a tuning worker for the supervisor.
"""

import dataclasses
import json
import os
import resource
import shutil
import sys
import tempfile
from collections.abc import Sequence
from functools import cache
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import polars as pl
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from polars.testing import assert_frame_equal

from cvml.checkpoint import Key, OtherKey, load_unit
from cvml.config import Config, Month, load_config
from cvml.data import equity, panel
from cvml.features import build
from cvml.models import common, linear, mlp, tune, xgb
from cvml.models.protocol import issuer_groups, protocol_b
from cvml.supervise import Unit, supervise
from cvml.synthetic import SyntheticSettings, generate

CONFIG = load_config()
# The same rules with fewer trials, where the count itself is not the point.
SHORT = dataclasses.replace(
    CONFIG, models=dataclasses.replace(CONFIG.models, tuning_trials=16, shared_trials=6)
)
KEY = Key("c0ffee", "settings-1", "inputs-1", "folds-1")

# 2004-07 to 2008-12: room for the fixed months, their windows and two retunings.
WORLD = SyntheticSettings(n_issuers=40, n_months=54, first_month=Month(2004, 7))
JANUARY, JULY = Month(2008, 1).index, Month(2008, 7).index
UNIVERSES = ("ig", "hy")
# Forests of a few trees, so that a hundred trials of 15 fits take seconds.
SMALL_TREES = {**xgb.SPACE, "trees": (1, 4, "int"), "depth": (2, 3, "int")}

Result = dict[str, list[dict[str, pl.DataFrame]]]


@pytest.fixture
def small_trees(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(xgb, "SPACE", SMALL_TREES)


@dataclasses.dataclass(frozen=True)
class Data:
    """What a study loads: the key table, each model's inputs and the targets."""

    keys: pl.DataFrame
    X: dict[str, npt.NDArray[np.float64]]
    y: npt.NDArray[np.float64]
    labels: npt.NDArray[np.float64]

    def load(self, study: tune.Study) -> tuple[pl.DataFrame, npt.NDArray[Any], npt.NDArray[Any]]:
        y = self.labels if study.loss == "ordinal" else self.y
        return self.keys, self.X[study.model], y


def _prepare(raw_panel: pl.DataFrame, raw_stock: pl.DataFrame) -> Data:
    """The tables as the study makes them from the raw ones."""
    with tempfile.TemporaryDirectory() as folder:
        raw_panel.write_parquet(Path(folder) / "panel.parquet")
        raw_stock.write_parquet(Path(folder) / "stock.parquet")
        bonds = panel.build_panel(Path(folder) / "panel.parquet")
        stock = equity.load_stock(Path(folder) / "stock.parquet")
    features = build.build_features(bonds, stock)
    ranks = build.linear_inputs(features)
    y = common.target(bonds)
    # Above the 20th to 80th percentile of its month and universe?
    place = bonds.with_columns(y=y).select(
        (pl.col("y").rank() / pl.col("y").count()).over("month", "hy")
    )
    labels = place.to_series().to_numpy()[:, None] > np.array([0.2, 0.4, 0.6, 0.8])
    return Data(
        bonds.select(tune.KEY_COLUMNS),
        {
            "l1": linear.l1_design(ranks),
            "m1": build.tree_inputs(features).to_numpy(),
            "m2": mlp.design(ranks),
        },
        y.to_numpy(),
        labels.astype(np.float64),
    )


@cache
def _raw() -> tuple[pl.DataFrame, pl.DataFrame]:
    world = generate(WORLD, seed=11)
    return world.panel, world.stock


@cache
def _data() -> Data:
    return _prepare(*_raw())


def _changed_from(month: int) -> Data:
    """Every value but the identifiers and dates replaced, from ``month`` onwards."""
    raw_panel, raw_stock = _raw()
    rng = np.random.default_rng(3)
    year, number = divmod(month - 1, 12)
    later = (pl.col("date").dt.year() * 12 + pl.col("date").dt.month()) >= month
    stock_later = pl.col("yyyymm") >= year * 100 + number + 1

    def noise(table: pl.DataFrame, when: pl.Expr, names: Sequence[str]) -> pl.DataFrame:
        factors = {name: pl.Series(np.exp(rng.standard_normal(table.height))) for name in names}
        return table.with_columns(
            pl.when(when)
            .then((pl.col(name) * pl.lit(factor)).cast(table.schema[name]))
            .otherwise(name)
            .alias(name)
            for name, factor in factors.items()
        )

    bonds = noise(
        raw_panel,
        later,
        ["cs", "md_dur", "tmat", "age", "fce_val", "dvol", "rvol", "ret_vw", "tret"],
    )
    signals = [name for name in raw_stock.columns if name not in ("permno", "yyyymm")]
    return _prepare(bonds, noise(raw_stock, stock_later, signals))


def _study(arm: str = "l1", universe: str = "ig", month: int = JANUARY, **more: Any) -> tune.Study:
    model = arm.split("-")[0]
    return tune.Study(arm, model, universe, month, **more)


def _units(studies: Sequence[tune.Study], config: Config) -> list[Unit]:
    return [unit for study in studies for unit in study.units(KEY, config)]


def _read(studies: Sequence[tune.Study], root: Path, config: Config) -> Result:
    return {
        study.name: [load_unit(root / u.name, u.key) for u in study.units(KEY, config)]
        for study in studies
    }


def _tuned(
    studies: Sequence[tune.Study],
    config: Config = SHORT,
    data: Data | None = None,
    processes: int = 1,
) -> Result:
    """Tune in a fresh folder, and read back every trial of every study."""
    data = data or _data()
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        units = _units(studies, config)
        tune.tune(studies, data.load, units, root, root, config, processes)
        return _read(studies, root, config)


def _assert_same(one: Result, two: Result) -> None:
    assert one.keys() == two.keys()
    for name, trials in one.items():
        assert len(trials) == len(two[name])
        for first, second in zip(trials, two[name], strict=True):
            for table in ("trial", "issuer_loss"):
                assert_frame_equal(first[table], second[table], check_exact=True)


def _trials(result: list[dict[str, pl.DataFrame]]) -> pl.DataFrame:
    return pl.concat(tables["trial"] for tables in result)


def _settings(result: list[dict[str, pl.DataFrame]], space: Any) -> list[dict[str, float]]:
    return _trials(result).select(sorted(space)).to_dicts()


# --- the interface and the budget ---------------------------------------


def test_C48_a_table_that_holds_a_return_is_refused(tmp_path: Path) -> None:
    data = _data()
    keys = data.keys.with_columns(ret_vw=pl.lit(0.01))
    study = _study()
    with pytest.raises(ValueError, match="must hold exactly"):
        tune.tune(
            [study],
            dataclasses.replace(data, keys=keys).load,
            study.units(KEY, SHORT),
            tmp_path,
            tmp_path,
            SHORT,
        )
    assert "ret_vw" not in tune.KEY_COLUMNS


def test_C48_every_tuned_model_and_variant_saves_exactly_100_trials(
    tmp_path: Path, small_trees: None
) -> None:
    assert CONFIG.models.tuning_trials == 100
    fixed = tuple(m.index for m in CONFIG.models.fixed_score_months)
    studies = [
        _study("l1", "ig"),
        _study("l1", "hy"),
        _study("m1"),
        _study("m1-huber", loss="huber", huber_slope=0.1),
        _study("m1-class", loss="ordinal"),
        _study("m1-long", train_months=10_000, half_life_months=np.inf),
        _study("m1-fixed", score_months=fixed),
    ]
    data = _data()
    tune.tune(studies, data.load, _units(studies, CONFIG), tmp_path, tmp_path, CONFIG)
    result = _read(studies, tmp_path, CONFIG)

    for study in studies:
        folder = tmp_path / study.name
        assert sorted(p.name for p in folder.iterdir()) == [f"trial-{i:03d}" for i in range(100)]
        space = linear.SPACE if study.model == "l1" else SMALL_TREES
        trials = tune.load_trials(study, KEY, tmp_path, CONFIG)
        assert trials["trial"].to_list() == list(range(100))
        assert trials.columns == [
            "trial",
            *sorted(space),
            "loss",
            "rows",
            "median_abs_residual",
            "diverged",
        ]
        assert not trials["diverged"].any()
        assert trials["median_abs_residual"].null_count() == (100 if study.loss == "ordinal" else 0)
        for tables in result[study.name]:
            issuers, trial = tables["issuer_loss"], tables["trial"]
            assert issuers.columns == ["issuer_group", "loss_sum", "rows"]
            assert issuers["issuer_group"].n_unique() == issuers.height > 1
            assert issuers["rows"].sum() == trial["rows"].item()
            assert trial["loss"].item() == pytest.approx(
                issuers["loss_sum"].sum() / issuers["rows"].sum(), rel=1e-12
            )
    # Three months, or the six of the fixed variant: 15 and 30 fits.
    assert result["m1-fixed/ig/2008-01"][0]["trial"]["rows"].item() > (
        1.8 * result["m1/ig/2008-01"][0]["trial"]["rows"].item()
    )


def test_C48_a_trials_loss_is_that_of_the_held_out_issuers() -> None:
    """One trial again, by hand: its 15 fits, scored on issuers they did not see."""
    data = _data()
    result = _tuned([_study("l1", "ig")])["l1/ig/2008-01"][0]
    trial = result["trial"].row(0, named=True)
    X, groups = data.X["l1"], issuer_groups(data.keys).to_numpy()
    total: dict[str, float] = {}
    residuals: list[float] = []
    fits = 0
    months = [JANUARY - lag for lag in (1, 3, 5)]
    for split in protocol_b(data.keys, common.in_play(data.keys, "ig"), months, CONFIG):
        if split.assignment != 0:
            continue
        fits += 1
        model = linear.L1(trial["penalty"])
        model.fit(X[split.train], data.y[split.train], split.weight)
        assert not set(groups[split.train]) & set(groups[split.score])
        residual = data.y[split.score] - model.predict(X[split.score])
        residuals.extend(np.abs(residual))
        for group, error in zip(groups[split.score], residual**2, strict=True):
            total[group] = total.get(group, 0.0) + float(error)
    assert fits == 15
    issuers = result["issuer_loss"]
    assert issuers["issuer_group"].to_list() == sorted(total)
    np.testing.assert_allclose(issuers["loss_sum"], [total[g] for g in sorted(total)], rtol=1e-9)
    assert trial["rows"] == len(residuals)
    assert trial["loss"] == pytest.approx(sum(total.values()) / len(residuals), rel=1e-9)
    assert trial["median_abs_residual"] == pytest.approx(float(np.median(residuals)), rel=1e-9)


def test_C48_first_settings_are_the_same_at_every_date() -> None:
    studies = [
        _study("l1", "ig", JANUARY),
        _study("l1", "hy", JANUARY),
        _study("l1", "ig", JULY),
        _study("l1-fixed", score_months=(JANUARY - 1, JANUARY - 7)),
        _study("l1-repeat", assignment=2, search_seed=1),
    ]
    results = _tuned(studies, CONFIG)
    shared = tune.shared_settings(linear.SPACE, CONFIG)
    assert len(shared) == CONFIG.models.shared_trials == 25
    for study in studies:
        tried = _settings(results[study.name], linear.SPACE)
        assert tried[:25] == shared
        assert not [one for one in tried[25:] if one in shared]
    # After those the search goes its own way, by universe, date and search seed.
    others = [s for s in studies if s.arm != "l1-fixed"]
    after = {json.dumps(_settings(results[s.name], linear.SPACE)[25:]) for s in others}
    assert len(after) == len(others) == 4


@pytest.mark.parametrize("arm", ["l1", "m1"])
def test_C48_a_second_run_gives_the_same_trials(arm: str, small_trees: None) -> None:
    studies = [_study(arm, universe) for universe in UNIVERSES]
    _assert_same(_tuned(studies), _tuned(studies))


def test_C48_a_study_in_a_pool_gives_what_it_gives_alone() -> None:
    studies = [_study("l1", universe) for universe in UNIVERSES]
    together = _tuned(studies, processes=2)
    for study in studies:
        _assert_same(_tuned([study]), {study.name: together[study.name]})


def test_C48_the_net_is_tuned_alike(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("torch")
    monkeypatch.setattr(mlp, "SPACE", {**mlp.SPACE, "epochs": (1, 2, "int")})
    studies = [_study("m2", loss="huber", huber_slope=0.1, device="cpu")]
    first = _tuned(studies)
    _assert_same(first, _tuned(studies))
    trials = _trials(first[studies[0].name])
    assert trials.height == 16 and trials["loss"].n_unique() > 1


# --- a net that diverges -----------------------------------------------------


def _fake_net(monkeypatch: pytest.MonkeyPatch, fails: dict[int, Exception]) -> None:
    """Nothing is fitted: a prediction that depends on the settings, or the error
    named for the trial."""

    def fit(model: str, X: Any, y: Any, splits: Any, settings: Any, **more: Any) -> pl.DataFrame:
        number = int(more["unit"].rsplit("-", 1)[1])
        if number in fails:
            raise fails[number]
        rows = np.concatenate([s.score for s in splits])
        shift = settings.get("dropout", 0.1)
        if more["loss"] != "ordinal":
            return pl.DataFrame({"row": rows, "predicted": y[rows] + shift})
        p = 0.5 + shift
        return pl.DataFrame({"row": rows, **{f"p{k}": np.full(rows.size, p) for k in range(1, 5)}})

    monkeypatch.setattr(tune, "fit_splits", fit)


@pytest.mark.parametrize("loss", ["squared", "ordinal"])
def test_a_diverged_net_counts_as_predicting_no_difference(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, loss: str
) -> None:
    _fake_net(monkeypatch, {2: mlp.DivergedError("diverged"), 9: mlp.DivergedError("diverged")})
    study, data = _study("m2", loss=loss), _data()
    units = _units([study], SHORT)
    tune.tune([study], data.load, units, tmp_path, tmp_path, SHORT)
    trials = tune.load_trials(study, KEY, tmp_path, SHORT)
    assert trials.height == 16
    assert trials.filter("diverged")["trial"].to_list() == [2, 9]

    months = [JANUARY - lag for lag in (1, 3, 5)]
    splits = protocol_b(data.keys, common.in_play(data.keys, "ig"), months, SHORT)
    rows = np.concatenate([s.score for s in splits if s.assignment == 0])
    if loss == "ordinal":
        truth, p = data.labels[rows], np.array([0.8, 0.6, 0.4, 0.2])
        expected = -(truth * np.log(p) + (1 - truth) * np.log(1 - p)).sum(axis=1).mean()
        assert trials["median_abs_residual"].null_count() == 16
    else:
        expected = np.mean(data.y[rows] ** 2)
        assert trials["median_abs_residual"][2] == pytest.approx(np.median(np.abs(data.y[rows])))
    for number in (2, 9):
        assert trials["loss"][number] == pytest.approx(expected, rel=1e-12)
        assert trials["rows"][number] == rows.size

    # After a resume: the diverged trials are answered from disk, the later
    # ones computed again, and nothing differs.
    before = _read([study], tmp_path, SHORT)
    for unit in units[10:]:
        shutil.rmtree(tmp_path / unit.name)
    tune.tune([study], data.load, units[10:], tmp_path, tmp_path, SHORT)
    after = _read([study], tmp_path, SHORT)
    _assert_same(before, after)
    assert tune.load_trials(study, KEY, tmp_path, SHORT).equals(trials)


@pytest.mark.parametrize(
    ("arm", "error"),
    [("m2", ValueError("another fault")), ("m1", mlp.DivergedError("another fault"))],
)
def test_no_other_error_is_counted_as_diverged(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, arm: str, error: Exception
) -> None:
    _fake_net(monkeypatch, {2: error})
    study = _study(arm)
    with pytest.raises(ValueError, match="another fault"):
        tune.tune([study], _data().load, _units([study], SHORT), tmp_path, tmp_path, SHORT)
    assert sorted(p.name for p in (tmp_path / study.name).iterdir()) == ["trial-000", "trial-001"]


def test_a_real_net_that_diverges_is_counted(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("torch")
    # Steps so large that the weights overflow.
    wild = {**mlp.SPACE, "epochs": (1, 2, "int"), "learning_rate": (1e30, 1e31, "log")}
    monkeypatch.setattr(mlp, "SPACE", wild)
    study = _study("m2", device="cpu")
    trials = _trials(_tuned([study])[study.name])
    assert trials["diverged"].all() and trials["loss"].n_unique() == 1


# --- the arms differ only in the loss -----------------------------------


def test_C85_arms_fit_the_same_rows_inputs_folds_and_draws(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, list[tuple[Any, ...]]] = {}
    losses: dict[str, str] = {}
    arm = ""

    def spy(model: str, X: Any, y: Any, splits: Any, settings: Any, **more: Any) -> pl.DataFrame:
        losses[arm] = more["loss"]
        seen.setdefault(arm, []).append(
            (
                model,
                X.tobytes(),
                tuple((s.train.tobytes(), s.weight.tobytes(), s.score.tobytes()) for s in splits),
                tuple((s.score_months, s.assignment, s.fold) for s in splits),
                tuple(sorted(settings.items())),
                more["unit"],
                more["base_seed"],
            )
        )
        # Not fitted: only what a fit is given matters here.
        rows = np.concatenate([s.score for s in splits])
        names = ["p1", "p2", "p3", "p4"] if more["loss"] == "ordinal" else ["predicted"]
        return pl.DataFrame({"row": rows, **{name: np.full(rows.size, 0.5) for name in names}})

    monkeypatch.setattr(tune, "fit_splits", spy)
    for net in ("m1", "m2"):
        arms = [(net, "squared"), (f"{net}-huber", "huber"), (f"{net}-class", "ordinal")]
        for arm, loss in arms:
            _tuned([_study(arm, loss=loss, huber_slope=0.1, device="cpu")], CONFIG)
            assert losses[arm] == loss
        first, *others = (seen[name] for name, _ in arms)
        assert len(first) == CONFIG.models.tuning_trials
        for other in others:
            assert len(other) == len(first)
            # Rows, weights, inputs, folds, seed text and base seed in every
            # trial; the settings too while they are the shared ones.
            for trial, (one, two) in enumerate(zip(first, other, strict=True)):
                assert one[:4] == two[:4] and one[5:] == two[5:]
                if trial < CONFIG.models.shared_trials:
                    assert one[4] == two[4]


def test_C85_the_class_loss_counts_how_far_the_miss_is() -> None:
    truth = np.array([[1.0, 1.0, 1.0, 0.0]] * 3)  # class 4 of 5
    predicted = np.array([[0.9] * 4, [0.9, 0.9, 0.1, 0.1], [0.1] * 4])  # classes 5, 3 and 1
    five, three, one = tune.row_loss("ordinal", truth, predicted)
    assert five < one and three < one
    np.testing.assert_allclose(five, -(3 * np.log(0.9) + np.log(0.1)))
    worst = tune.row_loss("ordinal", truth[:1], np.array([[0.0, 0.0, 0.0, 1.0]]))
    np.testing.assert_allclose(worst, -4 * np.log(1e-7), rtol=1e-6)


# --- no look-ahead ----------------------------------------------


@pytest.mark.parametrize("month", [Month(2007, 7).index, JANUARY], ids=["july", "january"])
@pytest.mark.parametrize("arm", ["l1", "m1"])
def test_C47_data_from_the_retuning_month_on_changes_nothing(
    arm: str, month: int, small_trees: None
) -> None:
    studies = [_study(arm, universe, month) for universe in UNIVERSES]
    before = _tuned(studies, CONFIG)
    later = _changed_from(month)
    assert not np.array_equal(later.y, _data().y, equal_nan=True)
    after = _tuned(studies, CONFIG, later)
    _assert_same(before, after)
    for name in before:
        model = studies[0].model
        assert tune.chosen(_trials(before[name]), model) == tune.chosen(_trials(after[name]), model)
    # The case can tell: one month earlier is data the tuning does read.
    other = _tuned(studies, CONFIG, _changed_from(month - 1))
    for name in before:
        assert not _trials(before[name])["loss"].equals(_trials(other[name])["loss"])


def test_C90_settings_of_the_fixed_variant_ignore_2008_and_later(small_trees: None) -> None:
    start = CONFIG.periods.development.first.index
    months = tuple(m.index for m in CONFIG.models.fixed_score_months)
    assert len(months) == 6 and max(months) < start == Month(2008, 1).index
    studies = [_study("m1-fixed", u, start, score_months=months) for u in UNIVERSES]
    before = _tuned(studies, CONFIG)
    _assert_same(before, _tuned(studies, CONFIG, _changed_from(start)))
    other = _tuned(studies, CONFIG, _changed_from(start - 1))
    for name in before:
        assert not _trials(before[name])["loss"].equals(_trials(other[name])["loss"])


@pytest.mark.parametrize(
    ("more", "message"),
    [
        ({"score_months": (JANUARY - 1, JANUARY)}, "only months before"),
        ({"month": JANUARY + 1}, "not a retuning month"),
        ({"score_months": (Month(2003, 1).index,)}, "nothing to score"),
        ({"assignment": 5}, "nothing to score"),
        ({"loss": "huber"}, "huber_slope is needed"),
    ],
)
def test_studies_that_break_the_rules_are_refused(more: dict[str, Any], message: str) -> None:
    study = dataclasses.replace(_study("m1", device="cpu"), **more)
    with pytest.raises(ValueError, match=message):
        _tuned([study])


# --- resuming ----------------------------------------------------------------


def _two_studies() -> list[tune.Study]:
    return [_study("l1", universe) for universe in UNIVERSES]


@cache
def _unbroken() -> tuple[Path, Result]:
    folder = Path(tempfile.mkdtemp(prefix="tune-"))
    studies, data = _two_studies(), _data()
    tune.tune(studies, data.load, _units(studies, SHORT), folder, folder, SHORT)
    return folder, _read(studies, folder, SHORT)


@settings(max_examples=25, deadline=None)
@given(lost=st.sets(st.integers(0, 31), min_size=1))
def test_C49_any_lost_trials_are_computed_again_alike(lost: set[int]) -> None:
    """Whatever is missing, and in whatever pattern: the study comes out as unbroken."""
    finished, expected = _unbroken()
    studies, data = _two_studies(), _data()
    units = _units(studies, SHORT)
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder, "out")
        shutil.copytree(finished, root)
        for i in lost:
            shutil.rmtree(root / units[i].name)
        missing = [units[i] for i in sorted(lost)]
        tune.tune(studies, data.load, missing, root, root, SHORT)
        _assert_same(_read(studies, root, SHORT), expected)


def test_C49_one_trial_recomputed_elsewhere_reads_the_earlier_ones(tmp_path: Path) -> None:
    """What the supervisor's trust check asks for: one finished trial, written elsewhere."""
    finished, _ = _unbroken()
    studies, data = _two_studies(), _data()
    unit = studies[1].units(KEY, SHORT)[11]
    tune.tune(studies, data.load, [unit], finished, tmp_path, SHORT)
    assert [p.relative_to(tmp_path).as_posix() for p in tmp_path.rglob("DONE.json")] == [
        f"{unit.name}/DONE.json"
    ]
    for name, table in load_unit(tmp_path / unit.name, KEY).items():
        assert_frame_equal(table, load_unit(finished / unit.name, KEY)[name], check_exact=True)


def test_C49_a_trial_neither_finished_nor_asked_for_is_an_error(tmp_path: Path) -> None:
    study = _study()
    with pytest.raises(Exception, match="not finished"):
        tune.tune([study], _data().load, study.units(KEY, SHORT)[3:4], tmp_path, tmp_path, SHORT)


def test_C49_changed_settings_are_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    finished, _ = _unbroken()
    study, data = _study(), _data()
    units = study.units(KEY, SHORT)
    other = dataclasses.replace(KEY, settings_hash="settings-2")
    with pytest.raises(OtherKey, match="settings_hash"):
        tune.tune(
            [study],
            data.load,
            [dataclasses.replace(u, key=other) for u in units],
            finished,
            finished,
            SHORT,
        )
    monkeypatch.setattr(linear, "SPACE", {"penalty": (1e-5, 10.0, "log")})
    with pytest.raises(ValueError, match="the study has changed"):
        tune.tune([study], data.load, units, finished, finished, SHORT)


def test_units_of_no_study_are_refused(tmp_path: Path) -> None:
    units = _study("l1", "hy").units(KEY, SHORT)[:1]
    with pytest.raises(ValueError, match="no study for the units"):
        tune.tune([_study()], _data().load, units, tmp_path, tmp_path, SHORT)


# --- under the supervisor ----------------------------------------------------


@dataclasses.dataclass(frozen=True)
class Crashing:
    """Loads the data, and once, in the HY study, aborts instead of writing trial 9."""

    data: Data
    marker: Path

    def load(self, study: tune.Study) -> Any:
        if study.universe == "hy":
            written = tune.write_unit

            def write_unit(folder: Path, key: Key, tables: Any) -> None:
                if folder.name == "trial-009" and not self.marker.exists():
                    self.marker.touch()
                    os.abort()
                written(folder, key, tables)

            tune.write_unit = write_unit
        return self.data.load(study)


def _worker(home: Path, task_file: str) -> None:
    hard = resource.getrlimit(resource.RLIMIT_CORE)[1]
    resource.setrlimit(resource.RLIMIT_CORE, (0 if hard == 0 else 1, hard))
    from cvml.supervise import read_task

    task = read_task(task_file)
    load = Crashing(_data(), home / "crashed").load
    tune.tune(_two_studies(), load, task.units, task.root, task.out, SHORT, processes=2)


def test_C49_a_study_killed_halfway_and_resumed_is_as_unbroken(tmp_path: Path) -> None:
    studies = _two_studies()
    command = [sys.executable, __file__, str(tmp_path)]
    messages: list[str] = []
    root = tmp_path / "out"
    units = _units(studies, SHORT)
    assert supervise(units, command, root, messages.append, absolute_tolerance=1e-6) == 0
    log = "\n".join(messages)
    assert (tmp_path / "crashed").exists()
    assert "crashed before complete (SIGABRT)" in log
    # The trust check replays a study and recomputes the last trial finished.
    assert "agrees" in log
    _assert_same(_read(studies, root, SHORT), _unbroken()[1])
    workers = json.loads((root / "run.json").read_text())["workers"]
    computed = [name for w in workers if w["kind"] == "compute" for name in w["units_finished"]]
    assert sorted(computed) == sorted(unit.name for unit in units), "no trial is computed twice"


# --- the choice and the threshold --------------------------------------------


def test_the_best_trial_has_the_smallest_loss_then_the_smallest_number() -> None:
    trials = pl.DataFrame(
        {
            "trial": [2, 0, 1],
            "penalty": [2.0, 3.0, 4.0],
            "loss": [1.0, 3.0, 1.0],
            "median_abs_residual": [0.5, 0.9, 0.2],
        }
    )
    assert tune.chosen(trials, "l1") == ({"penalty": 4.0}, [])


def test_the_huber_threshold_is_that_of_l1_in_the_same_universe_and_date() -> None:
    finished, result = _unbroken()
    thresholds = []
    for universe in UNIVERSES:
        best = _trials(result[f"l1/{universe}/2008-01"]).sort("loss", "trial").row(0, named=True)
        threshold = tune.huber_threshold(universe, JANUARY, KEY, finished, SHORT)
        assert threshold == pytest.approx(1.345 * 1.4826 * best["median_abs_residual"])
        thresholds.append(threshold)
    assert thresholds[0] != thresholds[1]
    with pytest.raises(Exception, match="not finished"):
        tune.huber_threshold("ig", JULY, KEY, finished, SHORT)


def test_settings_at_an_end_of_their_range_are_marked(monkeypatch: pytest.MonkeyPatch) -> None:
    space = {
        "depth": (2, 8, "int"),
        "width": (64, 256, "log_int"),
        "share": (0.5, 1.0, "float"),
        "rate": (0.001, 0.1, "log"),
    }
    monkeypatch.setattr(linear, "SPACE", space)

    def edges(**best: float) -> list[str]:
        values = {"depth": 5, "width": 128, "share": 0.7, "rate": 0.01, **best}
        return tune.chosen(pl.DataFrame({"trial": 0, "loss": 1.0, **values}), "l1")[1]

    assert edges() == []
    assert edges(depth=2, width=256) == ["depth", "width"]
    assert edges(depth=3, width=255, share=0.99, rate=0.0012) == []
    assert edges(share=0.996, rate=0.00104) == ["share", "rate"]


if __name__ == "__main__":
    _worker(Path(sys.argv[1]), sys.argv[2])
