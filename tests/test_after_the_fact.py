"""The checks chosen after a result was seen, and the committed tables."""

import math
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from polars.testing import assert_frame_equal

from cvml import run_signals
from cvml.config import load_config
from cvml.evaluate import after_the_fact, stats
from cvml.evaluate.compare import Condition, UniverseVerdict, Verdict

RESULTS = Path(__file__).resolve().parents[1] / "results"
DEV = RESULTS / "dev"
FOLDERS = {"development": DEV, "holdout": RESULTS / "holdout"}
MONTHS = {
    "development": [run_signals.month_text(m) for m in range(2008 * 12 + 1, 2018 * 12 + 13)],
    "holdout": [run_signals.month_text(m) for m in range(2019 * 12 + 1, 2025 * 12 + 12)],
}


@pytest.mark.parametrize("period", FOLDERS)
def test_every_check_uses_its_own_months_and_returns(period: str) -> None:
    months_of = MONTHS[period]
    rng = np.random.default_rng(3)
    series = {
        (universe, model, column): rng.normal(0.002, 0.01, len(months_of))
        for universe in ("ig", "hy")
        for model in ("l0", "l1", "m1", "m2")
        for column in ("gross", "ret")
    }
    tables = [
        pl.DataFrame(
            {
                "universe": universe,
                "bonds": bonds,
                "model": model,
                "month": months_of,
                # The other set of bonds must not be read.
                **{c: series[universe, model, c] + (bonds != "all") for c in ("gross", "ret")},
            }
        )
        for universe in ("ig", "hy")
        for model in ("l0", "l1", "m1", "m2")
        for bonds in ("all", "published")
    ]
    monthly = pl.concat(tables).sample(fraction=1, shuffle=True, seed=1)
    found = after_the_fact.after_the_fact(monthly, load_config(), period)

    left_out = ("2008-12", "2009-03") if period == "development" else ("2020-05", "2025-09")
    kept = {
        "after_costs": ("ret", [True] * len(months_of)),
        "before_costs": ("gross", [True] * len(months_of)),
        "without_two_months": ("ret", [m not in left_out for m in months_of]),
    }
    if period == "development":
        kept["from_2010"] = ("ret", [m[:4] >= "2010" for m in months_of])
    assert found.height == 2 * 4 * len(kept)
    for row in found.iter_rows(named=True):
        column, months = kept[row["check"]]
        a, b = (series[row["universe"], row[side], column][months] for side in ("arm", "against"))
        sharpe_a, sharpe_b = (x.mean() / x.std(ddof=1) * math.sqrt(12) for x in (a, b))
        assert row["n_months"] == sum(months)
        assert row["difference"] == pytest.approx(sharpe_a - sharpe_b)
        assert row["return_gap"] == pytest.approx((a - b).mean() * 12)
        assert row["summed_return_gap"] == pytest.approx((a - b).sum())
        if row["check"] == "without_two_months":
            assert row["p_value"] is row["ci_low"] is row["return_gap_p_value"] is None
        else:
            assert row["ci_low"] < row["difference"] < row["ci_high"]
            assert row["return_gap_p_value"] == pytest.approx(stats.ewc(a - b, 0.4).p_value)


@pytest.mark.parametrize("period", FOLDERS)
def test_C112_the_committed_table_follows_from_the_committed_months(
    tmp_path: Path, period: str
) -> None:
    source = FOLDERS[period]
    name = "monthly_long_short.csv"
    (tmp_path / name).write_bytes((source / name).read_bytes())
    assert after_the_fact.main(["--period", period], folder=tmp_path) == 0
    found, committed = (pl.read_csv(f / "after_the_fact.csv") for f in (tmp_path, source))
    assert_frame_equal(found, committed, rel_tol=0, abs_tol=2e-10)

    # Where the main result has the same row, both say the same.
    keys = ["universe", "arm", "against"]
    main = pl.read_csv(source / "comparison.csv").filter(setting="main", bonds="all")
    both = committed.filter(check="after_costs").join(main, on=keys, suffix="_main")
    assert both.height == 4
    for column in ("difference", "p_value", "ci_low", "ci_high"):
        assert both[column].to_list() == pytest.approx(both[f"{column}_main"].to_list(), abs=1e-7)


@pytest.mark.parametrize(
    ("period", "two_months"),
    [
        ("development", after_the_fact.TWO_MONTHS),
        ("holdout", after_the_fact.HOLDOUT_TWO_MONTHS),
    ],
)
def test_C112_the_two_months_add_most_to_the_high_yield_gap(
    period: str, two_months: tuple[str, str]
) -> None:
    monthly = pl.read_csv(FOLDERS[period] / "monthly_long_short.csv")
    m1, l1 = (
        monthly.filter(universe="hy", bonds="all", model=model).select("month", "ret")
        for model in ("m1", "l1")
    )
    gap = m1.join(l1, on="month", suffix="_l1").sort(
        pl.col("ret") - pl.col("ret_l1"), descending=True
    )
    assert sorted(gap["month"][:2]) == list(two_months)


def test_the_committed_verdicts_name_what_failed() -> None:
    rows = pl.read_csv(DEV / "comparison.csv").filter(pl.col("verdict").is_not_null())
    assert rows["universe"].to_list() == ["ig", "hy"]
    for row in rows.iter_rows(named=True):
        conditions = {c: row[c.name.lower()] for c in Condition if row[c.name.lower()] is not None}
        judged = UniverseVerdict(Verdict(row["verdict"]), conditions, row["p_value_holm"])
        assert row["failed_conditions"] == "; ".join(c.name.lower() for c in judged.failed)
        assert row["verdict_whatever_the_holdout"] == judged.settled == Verdict.NO_EDGE
