"""A small run of the whole path on made-up data::

    python -m cvml.demo

It builds an artificial panel (:mod:`cvml.synthetic`), fits the linear model L1
and the tree model M1 under protocol B, sorts each signal into a long-short
portfolio, takes off trading costs and prints the gap between the two Sharpe
ratios with its 95% interval. It needs no download and no GPU.

The panel, the settings, the sort and the test are the study's own code. The
data are made up and the model settings are fixed here, not tuned, so the
printed numbers say nothing about real bonds.
"""

from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl

from cvml.config import Config, load_config
from cvml.data.equity import load_stock
from cvml.data.panel import build_panel
from cvml.evaluate import compare
from cvml.features import build
from cvml.models import common, linear
from cvml.models.protocol import protocol_b
from cvml.portfolio import sorts
from cvml.synthetic import SyntheticSettings, generate

__all__ = ["SETTINGS", "WORLD", "main", "run"]

# The made-up world. The true fair spread has products of inputs, which L1 cannot
# follow and M1 can. About a third of the issuers are high yield, so that both
# universes have enough bonds every month to be sorted.
WORLD = SyntheticSettings(n_issuers=200, n_months=60, hy_share=0.35, fair_value="interactions")

# Fixed model settings. The study tunes them; the example does not.
SETTINGS: dict[common.ModelName, dict[str, float]] = {
    "l1": {"penalty": 0.01},
    "m1": {
        "depth": 3,
        "learning_rate": 0.1,
        "trees": 100,
        "row_share": 0.8,
        "column_share": 0.8,
        "min_child_weight": 10.0,
        "l2": 1.0,
    },
}


def run(
    world: SyntheticSettings = WORLD, config: Config | None = None
) -> dict[str, compare.SharpeDifference]:
    """The gap in yearly Sharpe ratio, M1 minus L1, per universe of a made-up panel.

    ``world`` is the artificial world and ``config`` defaults to the settings file.
    Signals are made in every month from the first one with a full training window
    on. Returns a :class:`~cvml.evaluate.compare.SharpeDifference` for ``ig`` and
    ``hy``. Raises :class:`ValueError` when that leaves too few months to test.
    """
    config = config or load_config()
    data = generate(world, seed=config.base_seed)
    with TemporaryDirectory() as folder:
        # Through files, to be read the way the public ones are.
        panel_file, stock_file = Path(folder) / "panel.parquet", Path(folder) / "stock.parquet"
        data.panel.write_parquet(panel_file)
        data.stock.write_parquet(stock_file)
        bonds = build_panel(panel_file, config)
        stock = load_stock(stock_file, config)

    features = build.build_features(bonds, stock, config)
    inputs = {
        "l1": linear.l1_design(build.linear_inputs(features)),
        "m1": build.tree_inputs(features).to_numpy(),
    }
    y = common.target(bonds).to_numpy()
    month = bonds["month"].to_numpy()
    # The last month has no next return.
    scored = np.unique(month)[config.protocol.train_months - 1 : -1]

    signals: dict[common.ModelName, list[pl.DataFrame]] = {model: [] for model in SETTINGS}
    for universe in sorts.UNIVERSES:
        splits = list(protocol_b(bonds, common.in_play(bonds, universe), scored, config))
        for model, settings in SETTINGS.items():
            print(f"fitting {model.upper()}, {universe.upper()}: {len(splits)} fits", flush=True)
            scores = common.fit_splits(
                model,
                inputs[model],
                y,
                splits,
                settings,
                unit=f"demo/{universe}",
                base_seed=config.base_seed,
            )
            # The average over the fold assignments.
            mean = scores.group_by("row").agg(pl.col("predicted").mean()).sort("row")
            row = mean["row"].to_numpy()
            signals[model].append(
                pl.DataFrame(
                    {
                        "cusip": bonds["cusip"].gather(row).cast(pl.String),
                        "month": month[row],
                        "signal": y[row] - mean["predicted"].to_numpy(),
                    }
                )
            )

    book = sorts.prepare(bonds, config)
    # No portfolio before the first signal.
    book = replace(book, rows=book.rows.filter(pl.col("month") >= scored[0]))
    results = {model: sorts.backtest(book, pl.concat(found)) for model, found in signals.items()}
    return {
        universe: compare.sharpe_difference(
            results["m1"].returns(universe), results["l1"].returns(universe), config
        )
        for universe in sorts.UNIVERSES
    }


def main() -> None:
    """Run the example and print what it found."""
    print(
        "MADE-UP DATA: every bond here is invented by cvml.synthetic. The numbers show that\n"
        "the code runs, and say nothing about real bonds.\n"
    )
    gaps = run()
    print(
        f"\nMADE-UP DATA. Yearly Sharpe ratio of the long-short portfolio over "
        f"{gaps['ig'].n_months} months,\nnet of trading costs:\n\n"
        "universe     L1     M1   M1 - L1   95% interval"
    )
    for universe, gap in gaps.items():
        print(
            f"{universe.upper():8} {gap.sharpe_b:6.2f} {gap.sharpe_a:6.2f} {gap.difference:9.2f}"
            f"   {gap.ci_low:.2f} to {gap.ci_high:.2f}"
        )


if __name__ == "__main__":
    main()
