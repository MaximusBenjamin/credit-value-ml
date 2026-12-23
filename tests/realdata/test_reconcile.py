"""C40-C42 on the real panel, and the sorting code on small hand-made panels.

The tests marked ``real`` run in a box job, where ``CVML_ROOT`` is set; without it
they are skipped. The others run anywhere. The reconciliation covers the whole
period: it uses only the publisher's own signals and factor returns.
"""

import os
from datetime import datetime

import polars as pl
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from polars.testing import assert_frame_equal

from cvml.data import calendar
from cvml.evaluate import reconcile

real = pytest.mark.skipif(not os.environ.get("CVML_ROOT"), reason="CVML_ROOT is not set")


@pytest.fixture(scope="module")
def result() -> pl.DataFrame:
    panel = calendar.published_signal_returns(reconcile.SIGNALS)
    table = reconcile.reconcile(panel, reconcile.load_published())
    with pl.Config(tbl_rows=-1, tbl_cols=-1, tbl_width_chars=200, float_precision=6):
        print(f"\n{table}")
    return table


def _matches(result: pl.DataFrame, return_type: str) -> None:
    rows = result.filter(variant=reconcile.CORRECT, return_type=return_type)
    assert rows["signal"].to_list() == ["val_hz", "val_ipr", "cs"]
    for row in rows.iter_rows(named=True):
        print(
            f"\n{row['signal']} {return_type}: {row['months']} months, "
            f"correlation {row['correlation']:.5f}, mean gap {100 * row['mean_gap']:+.4f}%, "
            f"largest difference {row['max_difference']:.1e}"
        )
        assert row["months"] == 279, row
        assert (row["first_month"], row["last_month"]) == ("2002-09", "2025-11"), row
        assert row["correlation"] >= 0.999, row
        assert abs(row["mean_gap"]) <= 0.00015, row
        assert row["max_difference"] <= 1e-6, row


@real
def test_C40_excess_returns_match_the_published_factors(result: pl.DataFrame) -> None:
    _matches(result, "exc")


@real
def test_C41_duration_adjusted_returns_match_the_published_factors(
    result: pl.DataFrame,
) -> None:
    _matches(result, "dur")


@real
def test_C42_all_thirty_comparisons_are_as_expected(result: pl.DataFrame) -> None:
    assert result.height == 30
    assert result.filter(~reconcile.as_expected(result)).height == 0


@real
def test_C42_the_signal_day_weight_fails_the_largest_difference(result: pl.DataFrame) -> None:
    rows = result.filter(variant="signal_day_weight")
    assert rows.height == 6
    for row in rows.iter_rows(named=True):
        print(
            f"\nsignal_day_weight {row['signal']} {row['return_type']}: largest difference "
            f"{row['max_difference']:.1e}, mean gap {100 * row['mean_gap']:+.3f}%"
        )
        assert row["max_difference"] > 1e-6 and not row["difference_ok"], row


@real
@pytest.mark.parametrize("mistake", ["same_month", "one_month_late", "equal_weights"])
def test_C42_each_mistake_fails(result: pl.DataFrame, mistake: str) -> None:
    rows = result.filter(variant=mistake)
    assert rows.height == 6
    for row in rows.iter_rows(named=True):
        print(
            f"\n{mistake} {row['signal']} {row['return_type']}: correlation "
            f"{row['correlation']:.3f}, mean gap {100 * row['mean_gap']:+.3f}%"
        )
        assert not (row["correlation_ok"] and row["gap_ok"]), row
    if mistake == "one_month_late":
        # The correlation stays high, so it is the gap limit that must catch this.
        assert not rows["gap_ok"].any()


def _panel(months: int, bonds: int, value) -> pl.DataFrame:
    """A panel as ``published_signal_returns`` gives it: ``value(bond, month)`` rows.

    ``value`` returns ``(signal, sze, mcap_e, next_ret)`` for months 0, 1, ... of 2010.
    """
    rows = []
    for month in range(months):
        for bond in range(bonds):
            signal, signal_day_size, size, ret = value(bond, month)
            rows.append(
                {
                    "cusip": f"b{bond:03d}",
                    "date": datetime(2010, month + 1, 28),
                    "month": 2010 * 12 + month + 1,
                    "sze": signal_day_size,
                    "mcap_e": size,
                    "cs": signal,
                    "next_ret_vw": ret,
                    "next_tret": None if ret is None else 0.001,
                    "next_rfret": None if ret is None else 0.002,
                }
            )
    kinds = {"sze": pl.Float64, "mcap_e": pl.Float64, "cs": pl.Float64}
    kinds |= {name: pl.Float64 for name in ("next_ret_vw", "next_tret", "next_rfret")}
    return pl.DataFrame(rows, schema_overrides=kinds)


def _twenty(bond: int, month: int):
    """Signal = bond number, so bonds 0-1 are the bottom decile and 18-19 the top."""
    # sze is the other way round from mcap_e in the top decile.
    signal_day_size = {19: 3.0}.get(bond, 1.0)
    size = {18: 3.0}.get(bond, 1.0)
    ret = {0: 0.01, 1: 0.03, 18: 0.05, 19: 0.09}.get(bond, 0.5) + 0.1 * month
    return float(bond), signal_day_size, size, ret


def _series(panel: pl.DataFrame, variant: str) -> dict[tuple[str, int], float]:
    table = reconcile.long_short(reconcile.variant_bonds(panel, variant), "cs")
    return {(kind, month - 2010 * 12): value for month, kind, value in table.iter_rows()}


def test_C40_hand_calculated_long_short() -> None:
    series = _series(_panel(2, 20, _twenty), reconcile.CORRECT)
    # Top: (3 * 0.05 + 1 * 0.09) / 4 = 0.06. Bottom: (0.01 + 0.03) / 2 = 0.02.
    # The month's step cancels between the legs, as do tret and rfret. Formation
    # months 1 and 2 earn their returns in months 2 and 3.
    expected = {("dur", 2): 0.04, ("dur", 3): 0.04, ("exc", 2): 0.04, ("exc", 3): 0.04}
    assert series == pytest.approx(expected)
    equal = _series(_panel(2, 20, _twenty), "equal_weights")
    assert equal == pytest.approx({key: 0.07 - 0.02 for key in expected})


def test_C42_the_signal_day_weight_gives_another_number() -> None:
    panel = _panel(2, 20, _twenty)
    # sze weights the top as (1 * 0.05 + 3 * 0.09) / 4 = 0.08; mcap_e gives 0.06.
    wrong = _series(panel, "signal_day_weight")
    assert wrong == pytest.approx(
        {("dur", 2): 0.06, ("dur", 3): 0.06, ("exc", 2): 0.06, ("exc", 3): 0.06}
    )
    assert set(_series(panel, reconcile.CORRECT).values()) != set(wrong.values())


def test_C40_a_bond_without_a_return_leaves_after_the_cuts() -> None:
    def gone(bond: int, month: int):
        signal, signal_day_size, size, ret = _twenty(bond, month)
        return signal, signal_day_size, size, None if bond == 19 else ret

    # The cuts stay where they were: bond 17 does not move up, bond 18 is alone.
    series = _series(_panel(1, 20, gone), reconcile.CORRECT)
    assert series == pytest.approx({("dur", 2): 0.03, ("exc", 2): 0.03})


def test_C42_the_mistakes_take_the_return_of_another_month() -> None:
    def growing(bond: int, month: int):
        signal, signal_day_size, size, _ = _twenty(bond, month)
        # Only the top decile earns, and more each month.
        return signal, signal_day_size, size, 0.01 * (month + 1) if bond >= 18 else 0.0

    panel = _panel(4, 20, growing)
    exc = {
        variant: {month: v for (kind, month), v in _series(panel, variant).items() if kind == "exc"}
        for variant in (reconcile.CORRECT, *reconcile.MISTAKES)
    }
    # Row month m (1-4) holds the return of month m + 1, which is 0.01 * m.
    assert exc[reconcile.CORRECT] == pytest.approx({2: 0.01, 3: 0.02, 4: 0.03, 5: 0.04})
    assert exc["same_month"] == pytest.approx({2: 0.01, 3: 0.02, 4: 0.03})
    assert exc["one_month_late"] == pytest.approx({3: 0.02, 4: 0.03, 5: 0.04})


@pytest.mark.parametrize(
    ("error", "passes"), [(0.0, True), (5e-7, True), (2e-6, False), (-2e-6, False)]
)
def test_C40_one_month_off_by_more_than_a_millionth_fails(
    monkeypatch: pytest.MonkeyPatch, error: float, passes: bool
) -> None:
    monkeypatch.setattr(reconcile, "EXPECTED_MONTHS", 4)

    def growing(bond: int, month: int):
        size = 1.0 + bond % 3
        return float(bond), size, size, 0.001 * (month + 1) * bond

    panel = _panel(4, 20, growing).with_columns(val_hz="cs", val_ipr="cs")
    bonds = reconcile.variant_bonds(panel, reconcile.CORRECT)
    first = 2010 * 12 + 2
    published = pl.concat(
        reconcile.long_short(bonds, signal).select(
            "month",
            "return_type",
            signal=pl.lit(signal),
            published=pl.col("ours") + pl.when(pl.col("month") == first).then(error).otherwise(0.0),
        )
        for signal in reconcile.SIGNALS
    )
    rows = reconcile.reconcile(panel, published).filter(variant=reconcile.CORRECT)
    assert rows.height == 6
    # The two older limits cannot see an error this small.
    assert rows["correlation_ok"].all() and rows["gap_ok"].all()
    assert rows["difference_ok"].to_list() == [passes] * 6
    assert rows["passes"].to_list() == [passes] * 6
    assert rows["max_difference"].to_list() == pytest.approx([abs(error)] * 6, abs=1e-12)


def _by_hand(bonds: list[tuple[float | None, float | None, float | None]]) -> float | None:
    """One month's long-short return from ``(signal, size, return)``, without polars."""
    signals = sorted(s for s, _, _ in bonds if s is not None)
    if not signals:
        return None

    def cut(share: float) -> float:
        place = share * (len(signals) - 1)
        below = int(place)
        above = min(below + 1, len(signals) - 1)
        return signals[below] + (place - below) * (signals[above] - signals[below])

    low, high = cut(0.1), cut(0.9)
    legs = []
    for inside in (lambda s: s > high, lambda s: s <= low and not s > high):
        held = [
            (size, ret)
            for s, size, ret in bonds
            if s is not None and inside(s) and size is not None and size > 0 and ret is not None
        ]
        if not held:
            return None
        legs.append(sum(w * r for w, r in held) / sum(w for w, _ in held))
    return legs[0] - legs[1]


_SIZE = st.one_of(st.none(), st.integers(1, 100).map(float))
# (signal, sze, mcap_e, next_ret)
_BOND = st.tuples(
    st.one_of(st.none(), st.integers(-20, 20).map(float)),
    _SIZE,
    _SIZE,
    st.one_of(st.none(), st.floats(-0.9, 0.9)),
)


@given(st.lists(_BOND, min_size=2, max_size=40), st.randoms(use_true_random=False))
@settings(max_examples=300, deadline=None)
def test_C40_sort_matches_a_plain_calculation_in_any_row_order(bonds, random) -> None:
    panel = _panel(1, len(bonds), lambda bond, _: bonds[bond])
    rows = list(range(panel.height))
    random.shuffle(rows)
    for variant, size in ((reconcile.CORRECT, 2), ("signal_day_weight", 1)):
        table = reconcile.long_short(reconcile.variant_bonds(panel, variant), "cs")
        shuffled = reconcile.long_short(reconcile.variant_bonds(panel[rows], variant), "cs")
        assert_frame_equal(shuffled, table, abs_tol=1e-12)
        expected = _by_hand([(bond[0], bond[size], bond[3]) for bond in bonds])
        found = table.filter(return_type="dur")["ours"].to_list()
        if expected is None:
            assert found == []
        else:
            # dur takes off tret = 0.001 from both legs, so it cancels.
            assert found == pytest.approx([expected], abs=1e-12)
