"""The numbers of ``checks.csv`` that follow from a committed result table."""

from pathlib import Path

import polars as pl
import pytest

RESULTS = Path(__file__).resolve().parents[1] / "results"
UNIVERSES = ("ig", "hy")


def _written(prefix: str) -> dict[str, float]:
    rows = pl.read_csv(RESULTS / "checks.csv").filter(pl.col("name").str.starts_with(prefix))
    return dict(rows.select("name", "value").iter_rows())


def test_C114_replaced_share_is_half_the_turnover() -> None:
    main = pl.read_csv(RESULTS / "dev" / "main.csv").filter(bonds="all")
    expected = {
        f"replaced_share_{model}_{universe}": main.filter(model=model, universe=universe)[
            "turnover"
        ].item()
        / 2
        for model in ("l0", "l1", "m1", "m2")
        for universe in UNIVERSES
    }
    assert _written("replaced_share_") == pytest.approx(expected, rel=0, abs=1e-8)


def test_C114_fit_average_follows_from_the_monthly_fit() -> None:
    fit = pl.read_csv(RESULTS / "dev" / "fit.csv").filter(protocol="b")
    expected = {}
    for model in ("l1", "m1"):
        for universe in UNIVERSES:
            months = fit.filter(arm=model, universe=universe)
            assert months.height == months["month"].n_unique() == 132
            expected[f"fit_r2_{model}_{universe}"] = months["r2"].mean()
    assert _written("fit_r2_") == pytest.approx(expected, rel=0, abs=1e-8)
