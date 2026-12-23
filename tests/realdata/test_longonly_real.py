"""C58 and C59 on the real panel: the long-only limits, every development month.

Runs in a box job, where ``CVML_ROOT`` is set; without it these tests are
skipped. The holdout stays closed. The signal is the published spread ``cs``,
or zero; no model is involved. Printed are limits, turnover and counts and, as
C59 asks of the zero signal only, its active share, tracking error and active
return by year.
"""

import os
import resource
import time
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from cvml.config import load_config
from cvml.data import panel
from cvml.evaluate.compare import PARTS
from cvml.evaluate.decompose import bond_parts, portfolio_parts
from cvml.models.protocol import issuer_groups
from cvml.portfolio import longonly

CONFIG = load_config()
# The formation months whose returns are the development period.
FIRST_FORMATION = CONFIG.periods.development.first.index - 1
LAST_FORMATION = CONFIG.periods.development.last.index - 1
TOLERANCE = 1e-6
pytestmark = pytest.mark.skipif(not os.environ.get("CVML_ROOT"), reason="CVML_ROOT is not set")


@pytest.fixture(scope="module")
def table(tmp_path_factory: pytest.TempPathFactory) -> pl.DataFrame:
    derived: Path = tmp_path_factory.mktemp("derived")
    return panel.load_panel(derived=derived, commit=os.environ.get("CVML_COMMIT", "test"))


@pytest.fixture(scope="module")
def book(table: pl.DataFrame) -> longonly.Book:
    return longonly.prepare(table)


@pytest.fixture(scope="module")
def parts(table: pl.DataFrame) -> pl.DataFrame:
    return bond_parts(table)


def _facts(table: pl.DataFrame) -> pl.DataFrame:
    return table.select(
        pl.col("cusip").cast(pl.String),
        "month",
        "hy",
        "eligible",
        industry=pl.col("ff17num").cast(pl.Int64),
        issuer=issuer_groups(table),
        duration=pl.col("md_dur").cast(pl.Float64),
        dts=pl.col("md_dur").cast(pl.Float64) * pl.col("cs").cast(pl.Float64),
        mcap=pl.col("mcap_e").cast(pl.Float64),
        face=pl.col("fce_val"),
    )


def _gaps(facts: pl.DataFrame, weights: pl.DataFrame) -> pl.DataFrame:
    """Every limit per universe and month, from the panel and the weights alone."""
    keys = ("universe", "month")
    rows = (
        weights.with_columns(formation=pl.col("month") - 1)
        .join(
            facts.select("cusip", "industry", "issuer", formation="month"),
            on=["cusip", "formation"],
            how="left",
            validate="m:1",
        )
        # A sold bond may have no row; a carried one keeps its last eligible values.
        .sort("formation")
        .join_asof(
            facts.filter("eligible")
            .select("cusip", "duration", "dts", formation="month")
            .sort("formation"),
            on="formation",
            by="cusip",
            check_sortedness=False,
        )
        .with_columns(
            active=pl.col("weight") - pl.col("benchmark_weight"),
            held=pl.col("weight") > 0,
        )
    )
    held = rows.filter((pl.col("weight") > 0) | (pl.col("benchmark_weight") > 0))
    assert held.select(pl.col("industry", "issuer", "duration", "dts").null_count()).row(0) == (
        0,
        0,
        0,
        0,
    )
    total = held.group_by(keys).agg(
        invested=pl.col("weight").sum(),
        lowest=pl.col("weight").min(),
        bond=pl.col("active").max(),
        duration=(pl.col("active") * pl.col("duration")).sum(),
        dts=(pl.col("active") * pl.col("dts")).sum()
        / (pl.col("benchmark_weight") * pl.col("dts")).sum(),
        away=pl.col("active").abs().sum() / 2,
    )
    industry = held.group_by(*keys, "industry").agg(pl.col("active").sum())
    industry = industry.group_by(keys).agg(industry=pl.col("active").abs().max())
    issuer = held.group_by(*keys, "issuer").agg(pl.col("active").sum())
    issuer = issuer.group_by(keys).agg(issuer=pl.col("active").max())
    traded = rows.group_by(keys).agg(one_way=pl.col("trade").abs().sum() / 2)
    for other in (industry, issuer, traded):
        total = total.join(other, on=keys, validate="1:1")
    return total.sort(keys)


def _benchmark_from_the_panel(facts: pl.DataFrame, weights: pl.DataFrame) -> None:
    face = (
        pl.when("hy").then(longonly.BENCHMARK_FACE["hy"]).otherwise(longonly.BENCHMARK_FACE["ig"])
    )
    expected = facts.filter(
        pl.col("eligible"), pl.col("face") >= face, pl.col("mcap") > 0
    ).with_columns(
        universe=pl.when("hy").then(pl.lit("hy")).otherwise(pl.lit("ig")),
        share=pl.col("mcap") / pl.col("mcap").sum().over("month", "hy"),
        month=pl.col("month") + 1,
    )
    got = weights.filter(pl.col("benchmark_weight") > 0)
    expected = expected.join(got.select("month").unique(), on="month", how="semi")
    joined = got.join(
        expected.select("universe", "month", "cusip", "share"),
        on=["universe", "month", "cusip"],
        how="full",
    )
    assert joined.height == got.height == expected.height
    np.testing.assert_allclose(joined["benchmark_weight"], joined["share"], atol=1e-12)


@pytest.mark.parametrize("name", ["cs", "zero"])
def test_C58_C59_every_limit_every_development_month(
    table: pl.DataFrame, book: longonly.Book, parts: pl.DataFrame, name: str
) -> None:
    value = pl.col("cs").cast(pl.Float64) if name == "cs" else pl.lit(0.0)
    signal = table.filter(
        pl.col("eligible"), pl.col("month").is_between(FIRST_FORMATION, LAST_FORMATION)
    ).select("cusip", "month", signal=value)
    start = time.monotonic()
    result = longonly.long_only(book, signal)
    seconds = time.monotonic() - start

    for universe in ("ig", "hy"):
        split = portfolio_parts(result.active_weights(), parts, universe)
        joined = result.monthly.filter(universe=universe).join(split, on="month", how="left")
        total = sum(joined[part].fill_null(0).to_numpy() for part in PARTS)
        np.testing.assert_allclose(total - joined["cost"], joined["active"], atol=1e-10)

    facts = _facts(table)
    _benchmark_from_the_panel(facts, result.weights)
    gaps = _gaps(facts, result.weights).join(
        result.monthly.select("universe", "month", "forced", "relaxed", "turnover", "active_share"),
        on=["universe", "month"],
        validate="1:1",
    )
    assert gaps.height == result.monthly.height == 2 * (LAST_FORMATION - FIRST_FORMATION + 1)
    summary = gaps.group_by("universe").agg(
        months=pl.len(),
        relaxed=pl.col("relaxed").sum(),
        invested_error=(pl.col("invested") - 1).abs().max(),
        lowest=pl.col("lowest").min(),
        duration=pl.col("duration").abs().max(),
        dts=pl.col("dts").abs().max(),
        industry=pl.col("industry").max(),
        issuer=pl.col("issuer").max(),
        bond=pl.col("bond").max(),
        turnover_over_forced=(pl.col("one_way") - pl.col("forced"))
        .filter(~pl.col("relaxed"))
        .max(),
        mean_turnover=pl.col("one_way").mean(),
        mean_forced=pl.col("forced").mean(),
    )
    sizes = result.monthly.group_by("universe").agg(
        held=pl.col("n_held").median(),
        carried=pl.col("n_carried").sum(),
        no_return=pl.col("n_missing_return").sum(),
    )
    by_year = result.monthly.group_by("universe", ((pl.col("month") - 1) // 12).alias("year")).agg(
        active_share=pl.col("active_share").mean(),
        tracking_error=pl.col("active").std() * 12**0.5,
        active_return=pl.col("active").mean() * 12,
    )
    if name == "cs":
        by_year = by_year.drop("tracking_error", "active_return")
    with pl.Config(tbl_rows=-1, tbl_cols=-1, tbl_width_chars=200, float_precision=8):
        print(f"\nsignal {name}: {seconds:.0f} s for {gaps.height} programmes")
        print(
            summary.sort("universe").unpivot(index="universe").pivot("universe", index="variable")
        )
        print(sizes.sort("universe"))
        print(by_year.sort("universe", "year"))
        relaxed = gaps.filter("relaxed").select("universe", "month", "one_way", "forced")
        print(f"relaxed months\n{relaxed}")
    print(f"peak memory {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6:.1f} GB")

    assert gaps["lowest"].min() >= 0
    assert (gaps["invested"] - 1).abs().max() <= TOLERANCE
    assert gaps["duration"].abs().max() <= longonly.DURATION_LIMIT + TOLERANCE
    assert gaps["dts"].abs().max() <= longonly.DTS_LIMIT + TOLERANCE
    assert gaps["industry"].max() <= longonly.INDUSTRY_LIMIT + TOLERANCE
    assert gaps["issuer"].max() <= longonly.ISSUER_LIMIT + TOLERANCE
    assert gaps["bond"].max() <= longonly.BOND_LIMIT + TOLERANCE
    np.testing.assert_allclose(gaps["one_way"], gaps["turnover"], atol=1e-9)
    np.testing.assert_allclose(gaps["away"], gaps["active_share"], atol=1e-9)
    kept = gaps.filter(~pl.col("relaxed"))
    assert (kept["one_way"] - kept["forced"]).max() <= longonly.TURNOVER_LIMIT + TOLERANCE
