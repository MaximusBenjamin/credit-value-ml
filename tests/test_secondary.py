import polars as pl
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from polars.testing import assert_frame_equal

from cvml.config import load_config
from cvml.evaluate import secondary

CONFIG = load_config()

Key = tuple[int, str, str]

SHARPE_KEYS = [(q, "sharpe", u) for q in (1, 5, 6, 7) for u in ("hy", "ig")]
FIT_KEYS = [(q, "fit", u) for q in (5, 6) for u in ("hy", "ig")]
NET_KEYS = [(7, "net_sign", u) for u in ("hy", "ig")]


def _tests(estimates: dict[Key, float], p_values: dict[Key, float]) -> pl.DataFrame:
    """A complete input. Unnamed tests favour their claim with p = 0.001."""
    rows = []
    for key in SHARPE_KEYS + FIT_KEYS + NET_KEYS:
        favourable = secondary.FAVOURABLE[key[:2]]
        p_value = None if key[1] == "net_sign" else p_values.get(key, 0.001)
        rows.append((*key[:2], key[2], estimates.get(key, 0.1 * favourable), p_value))
    return pl.DataFrame(rows, schema=secondary.INPUT, orient="row")


def _column(table: pl.DataFrame, name: str) -> dict[Key, object]:
    return {
        (row["question"], row["test"], row["universe"]): row[name]
        for row in table.iter_rows(named=True)
    }


def test_C91_holm_by_hand_for_the_two_families() -> None:
    sharpe = [0.001, 0.004, 0.006, 0.01, 0.03, 0.04, 0.2, 0.9]
    fit = [0.02, 0.01, 0.5, 0.03]
    p_values = dict(zip(SHARPE_KEYS, sharpe, strict=True)) | dict(zip(FIT_KEYS, fit, strict=True))
    adjusted = _column(secondary.secondary_table(_tests({}, p_values), CONFIG), "adjusted_p_value")
    # Times 8, 7, ..., 1 in order of size, never falling.
    assert [adjusted[key] for key in SHARPE_KEYS] == pytest.approx(
        [0.008, 0.028, 0.036, 0.05, 0.12, 0.12, 0.4, 0.9], abs=1e-12
    )
    assert [adjusted[key] for key in FIT_KEYS] == pytest.approx([0.06, 0.04, 0.5, 0.06], abs=1e-12)
    assert [adjusted[key] for key in NET_KEYS] == [None, None]


@pytest.mark.parametrize(
    ("fit_sign", "fit_p", "sharpe_sign", "sharpe_p", "sentence"),
    [
        (1, 0.001, 1, 0.001, "helps"),
        (1, 0.001, 1, 0.5, secondary.FIT_ONLY),
        (1, 0.001, -1, 0.001, secondary.FIT_ONLY),
        (1, 0.5, 1, 0.001, "not shown"),
        (-1, 0.001, 1, 0.001, "not shown"),
    ],
)
@pytest.mark.parametrize("question", [5, 6])
def test_adapting_and_window_need_the_fit_and_the_sharpe_test(
    question: int, fit_sign: int, fit_p: float, sharpe_sign: int, sharpe_p: float, sentence: str
) -> None:
    fit, sharpe = (question, "fit", "ig"), (question, "sharpe", "ig")
    # The longer window fits better when its error minus M1's is negative.
    fit_estimate = 0.01 * fit_sign * (1 if question == 5 else -1)
    table = secondary.secondary_table(
        _tests({fit: fit_estimate, sharpe: 0.2 * sharpe_sign}, {fit: fit_p, sharpe: sharpe_p}),
        CONFIG,
    )
    claim = secondary.CLAIMS[question]
    expected = {"helps": claim, "not shown": f"not shown that {claim}"}.get(sentence, sentence)
    found = _column(table, "sentence")
    assert found[fit] == found[sharpe] == expected
    # The other universe is judged by itself.
    assert found[(question, "sharpe", "hy")] == claim
    assert found[(1, "sharpe", "ig")] is None


@pytest.mark.parametrize(
    ("net", "p_value", "helps"),
    [(0.1, 0.001, True), (-0.1, 0.001, False), (0.1, 0.5, False), (0.0, 0.001, False)],
)
def test_classification_needs_its_sharpe_test_and_the_nets_sign(
    net: float, p_value: float, helps: bool
) -> None:
    key = (7, "sharpe", "hy")
    table = secondary.secondary_table(_tests({(7, "net_sign", "hy"): net}, {key: p_value}), CONFIG)
    claim = secondary.CLAIMS[7]
    assert _column(table, "sentence")[key] == (claim if helps else f"not shown that {claim}")
    assert _column(table, "significant")[(7, "net_sign", "hy")] is None


def test_significance_is_judged_after_holm() -> None:
    # 0.02 passes alone, but not as the largest of eight.
    p_values = {key: 0.02 for key in SHARPE_KEYS}
    table = secondary.secondary_table(_tests({}, p_values), CONFIG)
    assert not any(_column(table, "significant")[key] for key in SHARPE_KEYS)
    assert all(_column(table, "significant")[key] for key in FIT_KEYS)


@pytest.mark.parametrize("fault", ["missing", "double", "other"])
def test_a_family_is_corrected_whole_or_not_at_all(fault: str) -> None:
    tests = _tests({}, {})
    if fault == "missing":
        tests = tests.slice(1)
    elif fault == "double":
        tests = pl.concat([tests, tests.head(1)])
    else:
        tests = pl.concat([tests, tests.head(1).with_columns(question=pl.lit(2, dtype=pl.Int64))])
    with pytest.raises(ValueError, match="not complete"):
        secondary.secondary_table(tests, CONFIG)


@settings(max_examples=50, deadline=None)
@given(
    p_values=st.lists(st.floats(0, 1), min_size=12, max_size=12),
    order=st.permutations(range(14)),
)
def test_the_order_of_the_input_changes_nothing(p_values: list[float], order: list[int]) -> None:
    tests = _tests({}, dict(zip(SHARPE_KEYS + FIT_KEYS, p_values, strict=True)))
    assert_frame_equal(
        secondary.secondary_table(tests[order], CONFIG),
        secondary.secondary_table(tests, CONFIG),
    )
