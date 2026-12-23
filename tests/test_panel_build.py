import json
import logging
from dataclasses import replace
from functools import cache
from pathlib import Path

import polars as pl
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from polars.testing import assert_frame_equal

from cvml.checkpoint import Damaged
from cvml.config import Month, load_config
from cvml.data import calendar, panel
from cvml.synthetic import SyntheticSettings, generate

CONFIG = load_config()
DEVELOPMENT_END = CONFIG.periods.development.last.index


@pytest.fixture(autouse=True)
def closed_holdout(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    record = tmp_path / "HOLDOUT_OPENED.json"
    monkeypatch.setattr(calendar, "HOLDOUT_RECORD", record)
    return record


@cache
def _raw() -> pl.DataFrame:
    """An artificial raw panel of 2018 and 2019."""
    world = SyntheticSettings(
        n_issuers=40,
        n_months=24,
        first_month=Month(2018, 1),
        default_rate_hy=0.6,
        default_rate_ig=0.2,
    )
    return generate(world, seed=4).panel


def _record() -> str:
    """A complete holdout record for the current settings."""
    return json.dumps(
        {
            "commit": "0" * 40,
            "opened_at": "2030-01-01T00:00:00+00:00",
            "approved_by": "test",
            "settings_hash": calendar.settings_hash(),
        }
    )


def _write(table: pl.DataFrame, folder: Path, name: str = "panel.parquet") -> Path:
    path = folder / name
    table.write_parquet(path)
    return path


def _build(table: pl.DataFrame, folder: Path) -> pl.DataFrame:
    return panel.build_panel(_write(table, folder))


def test_C03_one_row_per_bond_month(tmp_path: Path) -> None:
    table = _build(_raw(), tmp_path)
    assert table.select("cusip", "date").n_unique() == table.height == _raw().height
    assert table.select("cusip", "month").n_unique() == table.height
    with pytest.raises(ValueError, match="repeat a bond-month"):
        _build(pl.concat([_raw(), _raw().head(2)]), tmp_path)


def test_only_the_needed_columns_and_the_flags(tmp_path: Path) -> None:
    table = _build(_raw(), tmp_path)
    assert table.columns == [*panel.COLUMNS, "month", "hy", "ineligible_reason", "eligible"]
    for banned in ("lib", "libd", "ytm", "bbtm"):
        assert banned not in table.columns
    assert table["month"].min() == Month(2018, 1).index
    assert table["hy"].to_list() == (table["spc_rat"] == 11).to_list()


def test_C06_signal_after_the_end_price_raises(tmp_path: Path) -> None:
    broken = _raw().with_columns(sig_dt=pl.col("dt_e"))
    with pytest.raises(ValueError, match="on or after the end price"):
        _build(broken, tmp_path)


def test_nan_is_missing_and_nothing_is_filled(tmp_path: Path) -> None:
    holes = _raw().with_columns(
        cs=pl.when(pl.int_range(pl.len()) % 7 == 0)
        .then(float("nan"))
        .otherwise("cs")
        .cast(pl.Float32)
    )
    table = _build(holes, tmp_path)
    assert table["cs"].is_nan().sum() == 0
    # Development months only: the spreads of holdout months are locked.
    missing = holes.filter(calendar.month_index("date") <= DEVELOPMENT_END)["cs"].is_nan().sum()
    assert table.filter(pl.col("month") <= DEVELOPMENT_END)["cs"].null_count() == missing > 0


def test_C10_in_default_is_not_eligible(tmp_path: Path) -> None:
    table = _build(_raw(), tmp_path)
    bad = table.filter(pl.col("ret_type") != "standard")
    assert bad.height > 0
    assert set(bad["ineligible_reason"]) == {"in_default"}
    assert not bad["eligible"].any()


def test_C10_every_reason_is_recorded_and_no_row_dropped(tmp_path: Path) -> None:
    number = pl.int_range(pl.len())
    changed = _raw().with_columns(
        cs=pl.when(number == 0).then(None).when(number == 1).then(0.0).otherwise("cs"),
        md_dur=pl.when(number.is_in([2])).then(None).otherwise("md_dur"),
        ret_type=pl.when(number < 4).then(pl.lit("standard")).otherwise(pl.col("ret_type")),
        permno=pl.when(number == 3).then(None).otherwise("permno"),
    )
    table = _build(changed, tmp_path)
    first = table.head(4)
    assert first["ineligible_reason"].to_list() == [
        "no_spread",
        "spread_not_positive",
        "no_duration",
        None,
    ]
    assert first["eligible"].to_list() == [False, False, False, True]
    assert table.height == changed.height
    assert table["eligible"].sum() == table["ineligible_reason"].null_count()


def test_C09_bond_defaulting_next_month_is_eligible(tmp_path: Path) -> None:
    table = _build(_raw(), tmp_path)
    reached = calendar.default_events(table).filter(
        (pl.col("reason") == "reached") & (pl.col("month") <= DEVELOPMENT_END)
    )
    assert reached.height > 0
    before = (
        reached.select("cusip", month=pl.col("month") - 1)
        .join(table, on=["cusip", "month"])
        .join(calendar.forward_returns(table), on=["cusip", "month"])
    )
    assert before.height == reached.height
    assert before["eligible"].all()
    assert before["next_ret_vw"].max() < -0.2


def test_C11_rows_are_logged(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.INFO):
        table = _build(_raw(), tmp_path)
    for step in ("read raw panel", "clean panel"):
        assert f"{step}: rows in {table.height}, out {table.height}" in caplog.text
    assert "eligibility flags" in caplog.text


@given(st.integers(0, 2**31))
@settings(
    max_examples=25, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture]
)
def test_C12_row_order_does_not_matter(tmp_path: Path, seed: int) -> None:
    straight = _build(_raw(), tmp_path)
    shuffled = _build(_raw().sample(fraction=1.0, shuffle=True, seed=seed), tmp_path)
    assert_frame_equal(shuffled, straight)


def test_C20_holdout_returns_are_not_in_the_table(tmp_path: Path) -> None:
    table = _build(_raw(), tmp_path)
    closed = table.filter(pl.col("month") > DEVELOPMENT_END)
    assert closed.height > 0
    for name in calendar.RETURN_COLUMNS:
        assert closed[name].null_count() == closed.height, name
    # The rows and their flags stay.
    assert closed["eligible"].any()
    december = table.filter(month=DEVELOPMENT_END)
    assert december["ret_vw"].null_count() == 0


def test_C20_the_record_opens_the_table(tmp_path: Path, closed_holdout: Path) -> None:
    closed_holdout.write_text(_record())
    table = _build(_raw(), tmp_path)
    assert table["ret_vw"].null_count() == 0


def test_C20_an_empty_record_opens_nothing(tmp_path: Path, closed_holdout: Path) -> None:
    path = _write(_raw(), tmp_path)
    derived = tmp_path / "derived"
    closed_holdout.write_text("{}")
    with pytest.raises(calendar.HoldoutRecordError):
        panel.build_panel(path)
    with pytest.raises(calendar.HoldoutRecordError):
        panel.load_panel(path, derived, commit="c1")
    assert not derived.exists()


@pytest.mark.parametrize(
    "column",
    ["mcap_e", "sze", "cs", "md_dur", "val_hz", "val_hz_dts", "val_ipr", "val_ipr_dts"],
)
def test_C20_values_of_holdout_months_are_locked(
    column: str, tmp_path: Path, closed_holdout: Path
) -> None:
    raw = _raw()
    assert raw[column].null_count() == 0
    table = _build(raw, tmp_path)
    late = table.filter(pl.col("month") > DEVELOPMENT_END)
    assert late.height > 0 and late[column].null_count() == late.height
    december = table.filter(month=DEVELOPMENT_END)
    assert december.height > 0 and december[column].null_count() == 0
    assert table.filter(pl.col("month") <= DEVELOPMENT_END)[column].null_count() == 0
    # It is not a return column, so next month's row does not carry it.
    assert column not in calendar.RETURN_COLUMNS
    assert f"next_{column}" not in calendar.forward_returns(table).columns

    closed_holdout.write_text(_record())
    assert _build(raw, tmp_path)[column].null_count() == 0


def test_C11_C20_the_lock_changes_no_flag(tmp_path: Path, closed_holdout: Path) -> None:
    number = pl.int_range(pl.len())
    raw = _raw().with_columns(
        cs=pl.when(number % 11 == 0).then(None).when(number % 13 == 0).then(0.0).otherwise("cs"),
        md_dur=pl.when(number % 17 == 0).then(None).otherwise("md_dur"),
    )
    flags = ["cusip", "month", "ineligible_reason", "eligible"]
    closed = _build(raw, tmp_path)
    closed_holdout.write_text(_record())
    opened = _build(raw, tmp_path)
    assert_frame_equal(closed.select(flags), opened.select(flags))
    late = closed.filter(pl.col("month") > DEVELOPMENT_END)
    reasons = {None, "no_spread", "spread_not_positive", "no_duration"}
    assert reasons <= set(late["ineligible_reason"])


def test_C20_settings_cannot_unlock_the_table(tmp_path: Path) -> None:
    periods = CONFIG.periods
    development = replace(periods.development, last=Month(2019, 12))
    config = replace(CONFIG, periods=replace(periods, development=development))
    path = _write(_raw(), tmp_path)
    with pytest.raises(calendar.HoldoutRecordError, match="cannot end in"):
        panel.build_panel(path, config)
    with pytest.raises(calendar.HoldoutRecordError, match="cannot end in"):
        panel.load_panel(path, tmp_path / "derived", commit="c1", config=config)
    assert not (tmp_path / "derived").exists()


def test_load_panel_writes_a_checkpoint_and_reads_it(tmp_path: Path) -> None:
    path = _write(_raw(), tmp_path)
    derived = tmp_path / "derived"
    first = panel.load_panel(path, derived, commit="c1")
    assert_frame_equal(first, panel.build_panel(path))
    (folder,) = (derived / "panel").iterdir()
    assert (folder / "DONE.json").exists()
    written = (folder / "panel.parquet").stat().st_mtime_ns
    assert_frame_equal(panel.load_panel(path, derived, commit="c1"), first)
    assert (folder / "panel.parquet").stat().st_mtime_ns == written

    (folder / "panel.parquet").write_bytes(b"damaged")
    with pytest.raises(Damaged):
        panel.load_panel(path, derived, commit="c1")


def test_load_panel_keys_on_commit_input_and_holdout(tmp_path: Path, closed_holdout: Path) -> None:
    path = _write(_raw(), tmp_path)
    derived = tmp_path / "derived"

    def units() -> int:
        return len(list((derived / "panel").iterdir()))

    panel.load_panel(path, derived, commit="c1")
    panel.load_panel(path, derived, commit="c2")
    assert units() == 2
    panel.load_panel(_write(_raw().head(50), tmp_path, "other.parquet"), derived, commit="c1")
    assert units() == 3

    closed_holdout.write_text(_record())
    opened = panel.load_panel(path, derived, commit="c1")
    assert units() == 4
    assert opened["ret_vw"].null_count() == 0
    closed_holdout.unlink()
    again = panel.load_panel(path, derived, commit="c1")
    assert again.filter(pl.col("month") > DEVELOPMENT_END)["ret_vw"].is_null().all()


def test_load_panel_needs_a_commit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = _write(_raw(), tmp_path)
    monkeypatch.delenv("CVML_COMMIT", raising=False)
    with pytest.raises(ValueError, match="CVML_COMMIT"):
        panel.load_panel(path, tmp_path / "derived")
    monkeypatch.setenv("CVML_COMMIT", "abc")
    assert panel.load_panel(path, tmp_path / "derived").height == _raw().height


def test_default_folders_follow_the_job(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CVML_ROOT", str(tmp_path))
    assert panel.default_derived_dir() == tmp_path / "data" / "derived"
    assert calendar.raw_panel_path().is_relative_to(tmp_path / "data" / "raw")
