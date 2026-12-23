from dataclasses import replace
from datetime import date, datetime
from functools import cache
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from polars.testing import assert_frame_equal

from cvml.config import Month, load_config
from cvml.data import calendar
from cvml.data.panel import build_panel
from cvml.evaluate import compare, decompose
from cvml.evaluate.compare import PARTS
from cvml.portfolio import sorts
from cvml.synthetic import SyntheticData, SyntheticSettings, generate

CONFIG = load_config()


@pytest.fixture(autouse=True)
def closed_holdout(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(calendar, "HOLDOUT_RECORD", tmp_path / "HOLDOUT_OPENED.json")


# --- Hand-made bond-months ----------------------------------------------------------

_DAYS = (date(2016, 12, 30), date(2017, 1, 30))  # 31 calendar and 21 business days
_MONTH = 2017 * 12 + 1


def _bond(**values: object) -> dict[str, object]:
    """One return month of one bond: spreads at both ends, duration 5, convexity 40."""
    bond: dict[str, object] = {
        "cs_s": 0.02,
        "cs_e": 0.03,
        "mod_dur": 5.0,
        "convexity": 40.0,
        "ret_vw": 0.001,
        "tret": 0.004,
        "ret_type": "standard",
    }
    assert not set(values) - set(bond)
    return bond | values


def _parts(
    folder: Path, bonds: list[dict[str, object]], **options: float
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """The panel of ``bonds``, named ``b000`` on, and their parts."""
    names = [f"b{i:03d}" for i in range(len(bonds))]
    start, end = _DAYS
    panel = pl.DataFrame(
        {
            "cusip": names,
            "date": [datetime(2017, 1, 31)] * len(bonds),
            "month": [_MONTH] * len(bonds),
            "dt_s": [start] * len(bonds),
            "dt_e": [end] * len(bonds),
            "ret_type": [bond["ret_type"] for bond in bonds],
            "ret_vw": [bond["ret_vw"] for bond in bonds],
            "tret": [bond["tret"] for bond in bonds],
        },
        schema_overrides={"ret_vw": pl.Float64, "tret": pl.Float64},
    )
    days = [
        {
            "cusip_id": name,
            "trd_exctn_dt": day,
            "credit_spread": bond[f"cs_{side}"],
            "mod_dur": bond["mod_dur"],
            "convexity": bond["convexity"],
        }
        for name, bond in zip(names, bonds, strict=True)
        for side, day in (("s", start), ("e", end))
    ]
    pl.DataFrame(
        days,
        schema={
            "cusip_id": pl.String,
            "trd_exctn_dt": pl.Date,
            "credit_spread": pl.Float64,
            "mod_dur": pl.Float64,
            "convexity": pl.Float64,
        },
    ).write_parquet(folder / "daily.parquet")
    return panel, decompose.bond_parts(panel, daily_path=folder / "daily.parquet", **options)


def test_C53_carry_counts_calendar_days_and_the_parts_are_the_formula(tmp_path: Path) -> None:
    assert (_DAYS[1] - _DAYS[0]).days == 31 and np.busday_count(*_DAYS) == 21
    _, parts = _parts(tmp_path, [_bond()])
    row = parts.row(0, named=True)
    carry = 0.02 * 31 / 365
    spread_change = -5.0 * 0.01 + 0.5 * 40.0 * 0.01**2
    assert row["carry"] == pytest.approx(carry, abs=1e-15)
    assert row["spread_change"] == pytest.approx(spread_change, abs=1e-15)
    assert row["default_missing"] == 0
    assert row["unexplained"] == pytest.approx(-0.003 - carry - spread_change, abs=1e-15)
    assert row["reason"] is None


@pytest.mark.parametrize("sign", [1, -1])
def test_C53_a_large_move_goes_to_the_third_part(tmp_path: Path, sign: int) -> None:
    # Duration times spread change of 0.49 and 0.51, around the limit of 0.5.
    bonds = [_bond(cs_s=0.2, cs_e=0.2 + sign * move / 5.0) for move in (0.49, 0.51)]
    _, parts = _parts(tmp_path, bonds)
    below, above = parts.rows(named=True)
    assert below["reason"] is None and below["default_missing"] == 0
    assert below["spread_change"] != 0
    assert above["reason"] == "large_move"
    assert above["spread_change"] == 0 and above["unexplained"] == 0
    assert above["default_missing"] == pytest.approx(-0.003 - above["carry"], abs=1e-15)
    for limit, reasons in ((0.3, ["large_move", "large_move"]), (1.0, [None, None])):
        assert _parts(tmp_path, bonds, large_move=limit)[1]["reason"].to_list() == reasons


def test_C81_a_default_or_a_missing_spread_keeps_the_whole_loss(tmp_path: Path) -> None:
    bonds = [
        _bond(ret_type="default_evnt", cs_e=None, ret_vw=-0.6),
        _bond(ret_type="trad_in_def", cs_e=0.0201, ret_vw=-0.3),
        _bond(cs_e=None, ret_vw=-0.2),
        _bond(cs_s=None, ret_vw=-0.1, mod_dur=None, convexity=None),
    ]
    _, parts = _parts(tmp_path, bonds)
    assert parts["reason"].to_list() == ["default", "default", "missing_spread", "missing_spread"]
    assert parts["spread_change"].to_list() == [0] * 4
    assert parts["unexplained"].to_list() == [0] * 4
    carry = 0.02 * 31 / 365
    assert parts["carry"].to_list() == pytest.approx([carry, carry, carry, 0.0], abs=1e-15)
    losses = [bond["ret_vw"] - bond["tret"] for bond in bonds]
    total = (parts["carry"] + parts["default_missing"]).to_list()
    assert total == pytest.approx(losses, abs=1e-15)


@pytest.mark.parametrize("missing", ["mod_dur", "convexity"])
def test_a_spread_without_its_duration_or_convexity_raises(tmp_path: Path, missing: str) -> None:
    with pytest.raises(ValueError, match="no start duration or convexity"):
        _parts(tmp_path, [_bond(**{missing: None})])


_spread = st.one_of(st.none(), st.floats(-0.05, 1.5))
_any_bond = st.fixed_dictionaries(
    {
        "cs_s": _spread,
        "cs_e": _spread,
        "mod_dur": st.floats(0.05, 25),
        "convexity": st.floats(0, 900),
        "ret_vw": st.one_of(st.none(), st.floats(-1, 2)),
        "tret": st.floats(-0.1, 0.1),
        "ret_type": st.sampled_from(["standard", "default_evnt", "trad_in_def"]),
    }
)


@settings(deadline=None, max_examples=200)
@given(st.lists(_any_bond, min_size=1, max_size=20), st.integers(0, 2**32))
def test_C53_the_parts_always_add_up_to_the_return(
    bonds: list[dict[str, object]], seed: int
) -> None:
    with TemporaryDirectory() as folder:
        panel, parts = _parts(Path(folder), bonds)
        shuffled = decompose.bond_parts(
            panel.sample(panel.height, shuffle=True, seed=seed),
            daily_path=Path(folder) / "daily.parquet",
        )
    assert_frame_equal(shuffled.sort("cusip"), parts.sort("cusip"))
    returns = {
        f"b{i:03d}": bond["ret_vw"] - bond["tret"]
        for i, bond in enumerate(bonds)
        if bond["ret_vw"] is not None
    }
    assert sorted(parts["cusip"]) == sorted(returns)
    for row in parts.rows(named=True):
        assert sum(row[name] for name in PARTS) == pytest.approx(returns[row["cusip"]], abs=1e-10)
        if row["reason"] is None:
            assert row["default_missing"] == 0
        else:
            assert row["spread_change"] == 0 and row["unexplained"] == 0

    weights = parts.select("cusip", "month", universe=pl.lit("ig"), return_weight=pl.lit(0.5))
    if not weights.height:
        return
    found = decompose.portfolio_parts(weights, parts, "ig")
    assert sum(found.select(PARTS).row(0)) == pytest.approx(0.5 * sum(returns.values()), abs=1e-10)


# --- The artificial panel -----------------------------------------------------------


@cache
def _world(year: int = 2010) -> tuple[SyntheticData, pl.DataFrame]:
    data = generate(
        SyntheticSettings(first_month=Month(year, 1), default_rate_hy=0.15, default_rate_ig=0.02),
        seed=11,
    )
    with TemporaryDirectory() as folder:
        data.panel.write_parquet(Path(folder) / "panel.parquet")
        return data, build_panel(Path(folder) / "panel.parquet")


@pytest.fixture(scope="module")
def daily_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("world") / "daily.parquet"
    _world()[0].daily.write_parquet(path)
    return path


def test_C53_on_the_artificial_panel_the_parts_are_the_planted_ones(daily_path: Path) -> None:
    data, panel = _world()
    parts = decompose.bond_parts(panel, daily_path=daily_path)
    planted = data.truth.select(
        pl.col("cusip").cast(pl.String),
        month=calendar.month_index("date"),
        planted_carry="carry",
        planted_change="spread_change",
        planted_rest="unexplained",
    )
    both = parts.join(planted, on=["cusip", "month"], how="left", validate="1:1")
    assert both.height == panel.height
    assert {"default", None} <= set(both["reason"])
    # Where the formula is not used, its planted term and the rest are both in the third part.
    normal = pl.col("reason").is_null()
    third = pl.col("planted_change") + pl.col("planted_rest")
    expected = both.select(
        carry="planted_carry",
        spread_change=pl.when(normal).then("planted_change").otherwise(0.0),
        default_missing=pl.when(normal).then(0.0).otherwise(third),
        unexplained=pl.when(normal).then("planted_rest").otherwise(0.0),
    )
    assert_frame_equal(both.select(PARTS), expected, abs_tol=1e-12, rel_tol=0)


def _signal(panel: pl.DataFrame, seed: int) -> pl.DataFrame:
    noise = np.random.default_rng(seed).normal(size=panel.height)
    return panel.select("cusip", "month", signal=pl.Series(noise))


def test_C80_the_parts_of_a_backtest_add_up_to_its_sharpe_ratios(daily_path: Path) -> None:
    panel = _world()[1]
    parts = decompose.bond_parts(panel, daily_path=daily_path)
    book = sorts.prepare(panel, CONFIG)
    a, b = (sorts.backtest(book, _signal(panel, seed)) for seed in (1, 2))
    for universe in sorts.UNIVERSES:
        split_a, split_b = (
            decompose.portfolio_parts(result.weights, parts, universe) for result in (a, b)
        )
        for split, result in ((split_a, a), (split_b, b)):
            gross = result.monthly.filter(universe=universe)
            assert split["month"].to_list() == gross["month"].to_list()
            added = sum(split[name] for name in PARTS)
            assert added.to_list() == pytest.approx(gross["gross"].to_list(), abs=1e-10)

        found = compare.equal_risk_parts(split_a, split_b, a.costs(universe), b.costs(universe))
        primary = compare.sharpe_difference(a.returns(universe), b.returns(universe), CONFIG)
        for sharpe_parts, total in (
            (found.a, primary.sharpe_a),
            (found.b, primary.sharpe_b),
            (found.gap, primary.difference),
        ):
            added = sum(getattr(sharpe_parts, name) for name in (*PARTS, "costs"))
            assert added == pytest.approx(total, abs=1e-10)


def test_C81_a_long_bond_that_defaults_without_an_end_spread(
    daily_path: Path, tmp_path: Path
) -> None:
    panel = _world()[1]
    result = sorts.backtest(sorts.prepare(panel, CONFIG), _signal(panel, 1))
    before = decompose.bond_parts(panel, daily_path=daily_path)
    # The largest loss a held long bond takes when it defaults.
    hit = (
        result.weights.filter(pl.col("return_weight") > 0)
        .join(before.filter(reason="default"), on=["cusip", "month"], validate="m:1")
        .sort("default_missing")
        .row(0, named=True)
    )
    assert hit["default_missing"] < -0.2
    row = panel.filter(cusip=hit["cusip"], month=hit["month"]).row(0, named=True)
    days = pl.read_parquet(daily_path)
    gone = (pl.col("cusip_id") == hit["cusip"]) & (pl.col("trd_exctn_dt").dt.date() == row["dt_e"])
    days.filter(~gone).write_parquet(tmp_path / "holed.parquet")

    after = decompose.bond_parts(panel, daily_path=tmp_path / "holed.parquet")
    bond = after.filter(cusip=hit["cusip"], month=hit["month"]).row(0, named=True)
    assert bond["reason"] == "default" and bond["spread_change"] == 0
    loss = float(row["ret_vw"]) - float(row["tret"])
    assert bond["carry"] + bond["default_missing"] == pytest.approx(loss, abs=1e-12)

    # Without that bond's loss the month's third part is higher by exactly its share.
    split = decompose.portfolio_parts(result.weights, after, hit["universe"])
    without = after.with_columns(
        default_missing=pl.when(cusip=hit["cusip"], month=hit["month"])
        .then(0.0)
        .otherwise("default_missing")
    )
    other = decompose.portfolio_parts(result.weights, without, hit["universe"])
    share = (split["default_missing"] - other["default_missing"]).sum()
    assert share == pytest.approx(hit["return_weight"] * bond["default_missing"], abs=1e-12)
    gross = result.monthly.filter(universe=hit["universe"], month=hit["month"])["gross"].item()
    added = sum(split.filter(month=hit["month"]).select(PARTS).row(0))
    assert added == pytest.approx(gross, abs=1e-10)


def test_a_held_bond_without_a_return_to_split_raises(daily_path: Path) -> None:
    panel = _world()[1]
    result = sorts.backtest(sorts.prepare(panel, CONFIG), _signal(panel, 1))
    parts = decompose.bond_parts(panel, daily_path=daily_path)
    held = result.weights.filter((pl.col("universe") == "ig") & (pl.col("return_weight") != 0))
    short = parts.join(held.head(1), on=["cusip", "month"], how="anti")
    with pytest.raises(ValueError, match="1 held bond-months"):
        decompose.portfolio_parts(result.weights, short, "ig")
    with pytest.raises(ValueError, match="unknown universe"):
        decompose.portfolio_parts(result.weights, parts, "IG")


def test_C20_no_part_of_a_locked_month_leaves(tmp_path: Path) -> None:
    data, panel = _world(2016)
    data.daily.write_parquet(tmp_path / "daily.parquet")
    parts = decompose.bond_parts(panel, daily_path=tmp_path / "daily.parquet")
    last = CONFIG.periods.development.last.index
    assert panel["month"].max() > last
    assert parts["month"].max() == last
    later = replace(CONFIG.periods.development, last=Month(2019, 12))
    moved = replace(CONFIG, periods=replace(CONFIG.periods, development=later))
    with pytest.raises(calendar.HoldoutRecordError, match="cannot end in"):
        decompose.bond_parts(panel, daily_path=tmp_path / "daily.parquet", config=moved)


def test_the_order_of_the_weights_does_not_matter(daily_path: Path) -> None:
    panel = _world()[1]
    result = sorts.backtest(sorts.prepare(panel, CONFIG), _signal(panel, 1))
    parts = decompose.bond_parts(panel, daily_path=daily_path)
    order = list(range(result.weights.height))
    Random(3).shuffle(order)
    expected = decompose.portfolio_parts(result.weights, parts, "hy")
    got = decompose.portfolio_parts(result.weights[order], parts[::-1], "hy")
    assert_frame_equal(got, expected, abs_tol=1e-15, rel_tol=0)
