import dataclasses
import shutil
import subprocess
import tomllib
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from hypothesis import assume, given
from hypothesis import strategies as st

from cvml.config import DEFAULT_PATH, ConfigError, Month, load_config, parse_config

ROOT = Path(__file__).resolve().parents[1]


def _raw() -> dict[str, Any]:
    with DEFAULT_PATH.open("rb") as handle:
        return tomllib.load(handle)


def _tables(node: dict[str, Any], path: tuple[str, ...] = ()) -> Iterator[tuple[str, ...]]:
    yield path
    for name, value in node.items():
        if isinstance(value, dict):
            yield from _tables(value, (*path, name))


def _leaves(node: dict[str, Any]) -> Iterator[tuple[tuple[str, ...], str]]:
    for path in _tables(node):
        for name, value in _at(node, path).items():
            if not isinstance(value, dict):
                yield path, name


def _at(node: dict[str, Any], path: tuple[str, ...]) -> dict[str, Any]:
    for name in path:
        node = node[name]
    return node


TABLES = list(_tables(_raw()))
LEAVES = list(_leaves(_raw()))


def test_study_file_holds_the_fixed_settings() -> None:
    config = load_config()
    assert config.periods.warmup.first == Month(2002, 8)
    assert config.periods.warmup.last == Month(2007, 12)
    assert config.periods.development.first == Month(2008, 1)
    assert config.periods.development.last == Month(2018, 12)
    assert config.periods.holdout.first == Month(2019, 1)
    assert config.periods.holdout.last == Month(2025, 11)
    assert config.universe.hy_spc_rat == 11
    assert config.universe.eligible_ret_type == "standard"
    assert config.protocol.folds == 5
    assert config.protocol.fold_assignments == 5
    assert config.protocol.train_months == 12
    assert config.protocol.half_life_months == 3.0
    assert config.models.net_seeds_per_assignment == 2
    assert config.models.tuning_trials == 100
    assert config.models.retune_months == (1, 7)
    assert config.models.score_lags == (1, 3, 5)
    assert config.models.shared_trials == 25
    assert config.models.repeat_dates == tuple(
        Month(year, month)
        for year, month in ((2008, 1), (2009, 1), (2010, 7), (2013, 1), (2015, 1), (2018, 7))
    )
    assert config.models.fixed_score_months == tuple(
        Month(year, month) for year in (2005, 2006, 2007) for month in (6, 12)
    )
    assert config.models.huber_k == 1.345
    assert config.statistics.hac_lags == 12
    assert config.statistics.bootstrap_draws == 10_000
    assert config.statistics.bootstrap_mean_block_months == 12
    assert config.statistics.ewc_scale == 0.4
    assert config.decision.significance == 0.05
    assert config.decision.power == 0.80
    assert config.decision.universes == 2


def test_the_replaced_t_statistic_threshold_is_refused() -> None:
    raw = _raw()
    raw["decision"]["min_t_stat"] = 2.0
    with pytest.raises(ConfigError, match=r"unknown key: decision\.min_t_stat"):
        parse_config(raw)


def test_period_lengths_match_the_protocol() -> None:
    periods = load_config().periods
    assert periods.development.last.index - periods.development.first.index + 1 == 132
    assert periods.holdout.last.index - periods.holdout.first.index + 1 == 83


@pytest.mark.parametrize("path", TABLES, ids=lambda path: ".".join(path) or "top")
def test_unknown_key_fails_in_every_table(path: tuple[str, ...]) -> None:
    raw = _raw()
    _at(raw, path)["surprise"] = 1
    with pytest.raises(ConfigError, match=r"unknown key: .*surprise"):
        parse_config(raw)


@given(path=st.sampled_from(TABLES), name=st.text(min_size=1), value=st.integers())
def test_any_unknown_key_fails(path: tuple[str, ...], name: str, value: int) -> None:
    raw = _raw()
    assume(name not in _at(raw, path))
    _at(raw, path)[name] = value
    with pytest.raises(ConfigError, match="unknown key"):
        parse_config(raw)


def test_unknown_key_in_a_file_fails(tmp_path: Path) -> None:
    path = tmp_path / "study.toml"
    path.write_text(DEFAULT_PATH.read_text() + "\nsurprise = 1\n")
    with pytest.raises(ConfigError, match=r"unknown key: decision\.surprise"):
        load_config(path)


@pytest.mark.parametrize(("path", "name"), LEAVES, ids=lambda part: str(part))
def test_missing_key_fails(path: tuple[str, ...], name: str) -> None:
    raw = _raw()
    del _at(raw, path)[name]
    with pytest.raises(ConfigError, match="missing key"):
        parse_config(raw)


@pytest.mark.parametrize(
    ("path", "name", "value"),
    [
        ((), "base_seed", True),
        ((), "base_seed", 1.5),
        (("protocol",), "folds", "5"),
        (("portfolio",), "cost_multipliers", 1.0),
        (("portfolio",), "cost_multipliers", [1.0, "2"]),
        (("periods", "holdout"), "first", "2019-13"),
        (("periods", "holdout"), "first", "2019-1"),
        (("periods",), "holdout", "2019-01"),
    ],
)
def test_wrong_type_fails(path: tuple[str, ...], name: str, value: object) -> None:
    raw = _raw()
    _at(raw, path)[name] = value
    with pytest.raises(ConfigError, match=name):
        parse_config(raw)


@pytest.mark.parametrize("first", ["2018-12", "2019-02"])
def test_overlapping_or_gapped_periods_fail(first: str) -> None:
    raw = _raw()
    raw["periods"]["holdout"]["first"] = first
    with pytest.raises(ConfigError, match="contiguous"):
        parse_config(raw)


def test_config_is_frozen() -> None:
    config = load_config()
    with pytest.raises(dataclasses.FrozenInstanceError):
        config.base_seed = 1  # type: ignore[misc]
    with pytest.raises(dataclasses.FrozenInstanceError):
        config.protocol.folds = 1  # type: ignore[misc]


def test_gitignore_blocks_data_but_not_the_data_package() -> None:
    git = shutil.which("git")
    if git is None or not (ROOT / ".git").exists():
        pytest.skip("needs a git checkout")

    def ignored(path: str) -> bool:
        command = [git, "-C", str(ROOT), "check-ignore", "--quiet", "--no-index", path]
        return subprocess.run(command, check=False).returncode == 0

    for path in ("data/raw/a.csv", "out/a.log", "results/a.parquet", "results/model.pt"):
        assert ignored(path), path
    for path in ("src/cvml/data/panel.py", "results/a.csv"):
        assert not ignored(path), path
