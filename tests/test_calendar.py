import logging
from datetime import datetime
from functools import cache
from pathlib import Path

import polars as pl
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from polars.testing import assert_frame_equal

from cvml.config import Month, load_config
from cvml.data import calendar
from cvml.synthetic import SyntheticSettings, generate

CONFIG = load_config()
DEVELOPMENT_END = CONFIG.periods.development.last.index
PAIR = ["cusip", "month"]


@pytest.fixture(autouse=True)
def closed_holdout(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Every test starts with the holdout closed, whatever the repository holds."""
    record = tmp_path / "HOLDOUT_OPENED.json"
    monkeypatch.setattr(calendar, "HOLDOUT_RECORD", record)
    return record


def _month_end(month: int) -> datetime:
    """A day inside month index ``month``."""
    return datetime((month - 1) // 12, (month - 1) % 12 + 1, 28)


def _bonds(months: dict[str, list[int]], returns: dict[tuple[str, int], float] | None = None):
    """A tiny panel: ``months`` of 2010 (1 is January) for each bond."""
    keys = [(cusip, 2010 * 12 + m) for cusip, listed in months.items() for m in listed]
    values = returns or {}
    ret = [values.get((cusip, month - 2010 * 12), 0.001 * (month % 97)) for cusip, month in keys]
    return pl.DataFrame(
        {
            "cusip": [cusip for cusip, _ in keys],
            "date": [_month_end(month) for _, month in keys],
            "ret_vw": ret,
            "ret_vw_bgn": ret,
            "tret": [0.0] * len(keys),
            "rfret": [0.0] * len(keys),
            "ret_type": ["standard"] * len(keys),
        }
    )


@cache
def _around_holdout() -> pl.DataFrame:
    """An artificial panel of 2018 and 2019, unmasked."""
    world = SyntheticSettings(n_issuers=40, n_months=24, first_month=Month(2018, 1))
    return generate(world, seed=3).panel


def test_C07_gap_is_not_bridged() -> None:
    panel = _bonds({"a": [1, 2, 4], "b": [1, 2, 3, 4, 5]}, {("a", 4): 0.5})
    result = calendar.forward_returns(panel).filter(cusip="a")
    second = result.row(1, named=True)
    assert second["status"] == "gap"
    assert second["next_ret_vw"] is None
    assert 0.5 not in result.filter(month=2010 * 12 + 2)["next_ret_vw"].to_list()
    assert result["status"].to_list() == ["next_month", "gap", "gone"]


def test_C07_statuses() -> None:
    panel = _bonds({"gone": [1, 2], "gap": [1, 5], "whole": [1, 2, 3, 4, 5]})
    result = calendar.forward_returns(panel)
    status = {(c, m - 2010 * 12): s for c, _, m, s, *_ in result.iter_rows()}
    assert status[("gone", 1)] == "next_month"
    assert status[("gone", 2)] == "gone"
    assert status[("gap", 1)] == "gap"
    assert status[("gap", 5)] == "end_of_sample"
    assert status[("whole", 5)] == "end_of_sample"
    assert_frame_equal(
        calendar.next_month_status(panel), result.select("cusip", "date", "month", "status")
    )


@given(
    st.lists(st.sets(st.integers(1, 9), min_size=1), min_size=1, max_size=4),
    st.randoms(use_true_random=False),
)
@settings(max_examples=200, deadline=None)
def test_C07_C12_next_month_is_exactly_t_plus_1(bonds, random) -> None:
    months = {f"b{i}": sorted(listed) for i, listed in enumerate(bonds)}
    returns = {(c, m): random.uniform(-1, 1) for c, listed in months.items() for m in listed}
    panel = _bonds(months, returns)
    rows = list(range(panel.height))
    random.shuffle(rows)
    result = calendar.forward_returns(panel)
    assert_frame_equal(calendar.forward_returns(panel[rows]), result)
    assert result.height == panel.height
    last = max(max(listed) for listed in months.values())
    for cusip, _, month, status, value, *_ in result.iter_rows():
        m = month - 2010 * 12
        assert value == returns.get((cusip, m + 1))
        if m + 1 in months[cusip]:
            assert status == "next_month"
        elif m == last:
            assert status == "end_of_sample"
        else:
            assert status == ("gap" if max(months[cusip]) > m else "gone")


def test_C09_next_month_default_keeps_its_loss() -> None:
    world = SyntheticSettings(n_months=48, default_rate_hy=0.15, default_rate_ig=0.02)
    panel = generate(world, seed=5).panel
    events = calendar.default_events(panel)
    reached = events.filter(reason="reached")
    assert reached.height > 5
    before = reached.select("cusip", month=pl.col("month") - 1)
    joined = before.join(calendar.forward_returns(panel), on=PAIR, how="left")
    assert joined["status"].to_list() == ["next_month"] * reached.height
    assert joined["next_ret_type"].to_list() == ["default_evnt"] * reached.height
    actual = reached.join(
        panel.select(pl.col("cusip").cast(pl.String), "ret_vw", month=calendar.month_index("date")),
        on=PAIR,
        how="left",
        maintain_order="left",
    )
    assert joined["next_ret_vw"].to_list() == actual["ret_vw"].to_list()
    assert actual["ret_vw"].max() < -0.2


def test_C09_default_reasons() -> None:
    panel = _bonds({"a": [1, 2], "b": [1, 3], "c": [2], "d": [1, 2]})
    defaults = {("a", 2), ("b", 3), ("c", 2), ("d", 2)}
    in_default = {("d", 1)}
    month = calendar.month_index("date") - 2010 * 12
    panel = panel.with_columns(
        ret_type=pl.struct("cusip", m=month).map_elements(
            lambda row: (
                "default_evnt"
                if (row["cusip"], row["m"]) in defaults
                else "trad_in_def"
                if (row["cusip"], row["m"]) in in_default
                else "standard"
            ),
            return_dtype=pl.String,
        )
    )
    events = calendar.default_events(panel)
    assert dict(zip(events["cusip"], events["reason"], strict=True)) == {
        "a": "reached",
        "b": "no_row_month_before",
        "c": "first_row",
        "d": "previous_not_standard",
    }


def test_C11_unexplained_row_change_raises(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.INFO):
        calendar.account("step", 10, 8, {"a": 1, "b": 1})
    assert "rows in 10, out 8, dropped {'a': 1, 'b': 1}" in caplog.text
    for rows_out in (9, 11):
        with pytest.raises(calendar.RowAccountError, match="unexplained"):
            calendar.account("step", 10, rows_out)


def test_C11_forward_returns_keeps_every_row(caplog: pytest.LogCaptureFixture) -> None:
    panel = _around_holdout()
    with caplog.at_level(logging.INFO):
        assert calendar.forward_returns(panel).height == panel.height
    assert f"next month join: rows in {panel.height}, out {panel.height}" in caplog.text
    assert "by status" in caplog.text


def test_C03_repeated_bond_month_raises() -> None:
    panel = _bonds({"a": [1, 2]})
    with pytest.raises(ValueError, match="repeat a bond-month"):
        calendar.forward_returns(pl.concat([panel, panel.head(1)]))


def test_C12_shuffled_input_gives_identical_output() -> None:
    panel = _around_holdout()
    shuffled = panel.sample(fraction=1.0, shuffle=True, seed=1)
    for function in (
        calendar.forward_returns,
        calendar.next_month_status,
        calendar.default_events,
    ):
        assert_frame_equal(function(panel), function(shuffled))


def test_C20_returns_after_development_are_locked() -> None:
    panel = _around_holdout()
    result = calendar.forward_returns(panel)
    closed = result.filter(pl.col("month") >= DEVELOPMENT_END)
    open_ = result.filter(pl.col("month") < DEVELOPMENT_END)
    assert closed.height > 0 and open_.height > 0
    assert set(closed["status"]) == {"locked"}
    for name in (c for c in result.columns if c.startswith("next_")):
        assert closed[name].null_count() == closed.height, name
    assert "locked" not in set(open_["status"])
    # The last open row is November 2018: its return is December's.
    november = open_.filter(month=DEVELOPMENT_END - 1, status="next_month")
    assert november["next_ret_vw"].null_count() == 0 and november.height > 0


def test_C20_the_record_opens_the_holdout(closed_holdout: Path) -> None:
    panel = _around_holdout()
    closed_holdout.write_text("{}")
    result = calendar.forward_returns(panel)
    assert "locked" not in set(result["status"])
    late = result.filter(pl.col("month") >= DEVELOPMENT_END, status="next_month")
    assert late.height > 0 and late["next_ret_vw"].null_count() == 0


def test_C20_the_record_is_the_one_under_results() -> None:
    repository = Path(__file__).resolve().parents[1]
    source = Path(calendar.__file__).resolve()
    assert source.parents[3] == repository
    assert 'parents[3] / "results" / "HOLDOUT_OPENED.json"' in source.read_text()


def test_C20_functions_without_returns_serve_none() -> None:
    panel = _around_holdout()
    for table in (calendar.next_month_status(panel), calendar.default_events(panel)):
        assert not [name for name in table.columns if "ret" in name]


@pytest.mark.parametrize(
    "signals",
    ["md_dur", "ret_vw", "my_model", ["cs", "my_model"], [], ["cs", "cs"], "val_ipr "],
)
def test_C20_published_signals_only(signals, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="distinct names among"):
        calendar.published_signal_returns(signals, tmp_path / "not_read.parquet")


def test_C20_published_signal_returns_cover_the_whole_period(tmp_path: Path) -> None:
    panel = _around_holdout()
    path = tmp_path / "panel.parquet"
    panel.write_parquet(path)
    result = calendar.published_signal_returns(list(calendar.PUBLISHED_SIGNALS), path)
    assert result.columns == [
        "cusip",
        "date",
        "month",
        "sze",
        *calendar.PUBLISHED_SIGNALS,
        "status",
        "next_ret_vw",
        "next_tret",
        "next_rfret",
    ]
    assert result.height == panel.height
    assert "locked" not in set(result["status"])
    late = result.filter(pl.col("month") >= DEVELOPMENT_END, status="next_month")
    assert late.height > 0 and late["next_ret_vw"].null_count() == 0
    one = calendar.published_signal_returns("val_hz", path)
    assert_frame_equal(one, result.select(one.columns))


def test_C20_every_public_function_is_accounted_for() -> None:
    """A new public function must be placed here, so that someone checks what it serves."""
    public = {name for name in calendar.__all__ if callable(getattr(calendar, name))} - {
        "RowAccountError"
    }
    locked = {"forward_returns"}
    published_only = {"published_signal_returns"}
    no_returns = {
        "account",
        "default_events",
        "holdout_opened",
        "month_index",
        "next_month_status",
        "raw_panel_path",
        "returns_locked",
    }
    assert public == locked | published_only | no_returns
