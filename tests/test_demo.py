"""The example on made-up data, on a smaller world than the one it shows."""

import socket
from dataclasses import replace
from functools import cache

import polars as pl
import pytest

from cvml import demo
from cvml.config import Config, load_config
from cvml.data import equity, panel
from cvml.portfolio import sorts
from cvml.synthetic import SyntheticSettings

# 24 months with a signal, the fewest the test of a gap accepts.
SMALL = SyntheticSettings(n_issuers=150, n_months=36, hy_share=0.4, fair_value="interactions")


def _config() -> Config:
    """The study's settings with one assignment of issuers to folds, for speed."""
    config = load_config()
    return replace(config, protocol=replace(config.protocol, fold_assignments=1))


@cache
def _run() -> tuple[dict, list[tuple[sorts.Book, pl.DataFrame]]]:
    """The gaps, and the book and signal of each portfolio. Nothing may leave the machine
    or look for a public file."""
    sorted_ = []
    backtest = sorts.backtest

    def recorded(book: sorts.Book, signal: pl.DataFrame) -> sorts.Backtest:
        sorted_.append((book, signal))
        return backtest(book, signal)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(socket.socket, "connect", lambda *a: pytest.fail("used the network"))
        patch.setattr(panel, "raw_panel_path", lambda: pytest.fail("looked for the bond file"))
        patch.setattr(equity, "stock_path", lambda: pytest.fail("looked for the stock file"))
        patch.setattr(sorts, "backtest", recorded)
        return demo.run(SMALL, _config()), sorted_


def test_both_models_signal_every_eligible_bond_once() -> None:
    _, sorted_ = _run()

    assert len(sorted_) == 2  # L1 and M1
    for book, signal in sorted_:
        eligible = book.rows.filter("eligible").select("cusip", "month")
        assert eligible["month"].n_unique() == 24
        assert signal.height == eligible.height
        assert signal.join(eligible, on=["cusip", "month"]).height == eligible.height
        assert signal.select("cusip", "month").is_unique().all()
    assert not sorted_[0][1]["signal"].equals(sorted_[1][1]["signal"])


def test_the_gap_is_that_of_two_portfolios_that_find_the_planted_mispricing() -> None:
    gaps, _ = _run()

    assert list(gaps) == ["ig", "hy"]
    for gap in gaps.values():
        assert gap.n_months == 24
        # Cheap bonds are bought: a signal with the wrong sign would lose.
        assert gap.sharpe_a > 0 and gap.sharpe_b > 0
        assert gap.difference == pytest.approx(gap.sharpe_a - gap.sharpe_b)
        assert gap.ci_low < gap.difference < gap.ci_high


def test_the_printout_says_the_data_are_made_up_and_gives_each_gap(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    gaps, _ = _run()
    monkeypatch.setattr(demo, "run", lambda: gaps)

    demo.main()

    lines = capsys.readouterr().out.splitlines()
    assert lines[0].startswith("MADE-UP DATA")
    for universe, gap in gaps.items():
        row = next(line.split() for line in lines if line.startswith(universe.upper() + " "))
        shown = [gap.sharpe_b, gap.sharpe_a, gap.difference, gap.ci_low, "to", gap.ci_high]
        assert row[1:] == [x if isinstance(x, str) else f"{x:.2f}" for x in shown]
