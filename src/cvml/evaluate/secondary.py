"""Holm correction and the sentences of the secondary questions::

    table = secondary_table(tests, config)

Two families are corrected on their own: the eight Sharpe tests of questions 1,
5, 6 and 7 in both universes, and the four fit tests of questions 5 and 6. The
sentences "adapting helps", "the longer window helps" and "classification helps"
come from this table alone, one universe at a time.

``python -m cvml.evaluate.secondary [--period development]`` runs last: it reads
``longonly.csv``, ``adapting.csv`` and ``classification.csv`` of the same run,
writes ``secondary_tests.csv`` and puts the sentence of question 7 before the
readings in ``classification.csv``.
"""

import argparse
import logging
import sys
from collections.abc import Sequence
from pathlib import Path

import polars as pl

from cvml.config import Config, load_config
from cvml.evaluate import adapting, classification, stats
from cvml.portfolio.sorts import UNIVERSES
from cvml.run_signals import add_period_argument, results_dir

# The questions of each family. A family is tested whole or not at all.
FAMILIES = {"sharpe": (1, 5, 6, 7), "fit": (5, 6)}
# The extra row of question 7: the neural net's gap, of which only the sign counts.
NET_SIGN = "net_sign"
# The sign of an estimate that speaks for the question. A Sharpe gap is the first
# portfolio of its pair minus the second; a fit gap is the variant's error minus
# M1's, so the longer window fits better when it is negative.
FAVOURABLE = {
    (1, "sharpe"): 1,
    (5, "sharpe"): 1,
    (6, "sharpe"): 1,
    (7, "sharpe"): 1,
    (7, NET_SIGN): 1,
    (5, "fit"): 1,
    (6, "fit"): -1,
}
CLAIMS = {5: "adapting helps", 6: "the longer window helps", 7: "classification helps"}
FIT_ONLY = "fits better, no detectable gain in the portfolio"
INPUT = ["question", "test", "universe", "estimate", "p_value"]


def secondary_table(tests: pl.DataFrame, config: Config) -> pl.DataFrame:
    """Every secondary test with its raw and Holm-adjusted p-value.

    ``tests`` has the columns of :data:`INPUT`: one ``sharpe`` row for each of
    questions 1, 5, 6 and 7 and universe, one ``fit`` row for questions 5 and 6, and
    for question 7 a ``net_sign`` row (the Sharpe gap of M2-class over M2-squared, no
    p-value needed). The Sharpe pairs are M1 minus L1 long only (1), M1 minus
    M1-fixed (5), M1-long minus M1 (6) and M1-class minus M1 (7). ``estimate`` is a
    gap in yearly Sharpe ratio (in information ratio for question 1), or in monthly
    squared error for a ``fit`` row. ``config`` gives the significance level.

    Returns the same rows with ``adjusted_p_value``, ``significant`` and
    ``sentence``. ``significant`` says that the adjusted p-value is at most the
    significance level and the estimate has the favourable sign; it is empty for
    ``net_sign``. ``sentence`` is the outcome of questions 5, 6 and 7 for the row's
    universe, empty for question 1. Raises :class:`ValueError` when a family is not
    complete or holds other tests.
    """
    expected = {
        (question, test, universe)
        for test, questions in FAMILIES.items()
        for question in questions
        for universe in UNIVERSES
    } | {(7, NET_SIGN, universe) for universe in UNIVERSES}
    found = list(tests.select("question", "test", "universe").iter_rows())
    if len(found) != len(set(found)) or set(found) != expected:
        missing = sorted(expected - set(found))
        raise ValueError(f"the families are not complete or hold other tests; missing: {missing}")

    ordered = tests.select(INPUT).sort("test", "question", "universe")
    adjusted: list[float | None] = [None] * ordered.height
    for family in FAMILIES:
        positions = [i for i, test in enumerate(ordered["test"]) if test == family]
        values = stats.holm(ordered["p_value"].to_numpy()[positions])
        for position, value in zip(positions, values, strict=True):
            adjusted[position] = float(value)

    passed: dict[tuple[int, str, str], bool] = {}
    for row, p_value in zip(ordered.iter_rows(named=True), adjusted, strict=True):
        key = (row["question"], row["test"], row["universe"])
        favourable = row["estimate"] * FAVOURABLE[key[:2]] > 0
        # The neural net's row has no test: its sign alone counts.
        passed[key] = favourable and (
            row["test"] == NET_SIGN
            or (p_value is not None and p_value <= config.decision.significance)
        )

    return ordered.with_columns(
        adjusted_p_value=pl.Series(adjusted, dtype=pl.Float64),
        significant=pl.Series(
            [
                None if test == NET_SIGN else passed[question, test, universe]
                for question, test, universe in ordered.select(INPUT[:3]).iter_rows()
            ],
            dtype=pl.Boolean,
        ),
        sentence=pl.Series(
            [
                _sentence(question, universe, passed)
                for question, universe in ordered.select("question", "universe").iter_rows()
            ],
            dtype=pl.String,
        ),
    )


def _sentence(question: int, universe: str, passed: dict[tuple[int, str, str], bool]) -> str | None:
    if question not in CLAIMS:
        return None
    second = NET_SIGN if question == 7 else "fit"
    sharpe = passed[question, "sharpe", universe]
    other = passed[question, second, universe]
    if sharpe and other:
        return CLAIMS[question]
    if other and second == "fit":
        return FIT_ONLY
    return f"not shown that {CLAIMS[question]}"


def main(argv: Sequence[str] | None = None, *, job_dir: Path | None = None) -> int:
    """Write ``secondary_tests.csv`` from the tables of this run.

    It also puts the sentence of question 7 before each reading in
    ``classification.csv``. ``argv`` are the arguments, ``--period development`` or
    ``--period holdout``. ``job_dir`` is the job folder, by default that of the run;
    its results folder must hold ``longonly.csv``, ``adapting.csv`` and
    ``classification.csv``. Returns the exit code, 0. Raises :class:`OSError` without
    those files and what :func:`secondary_table` raises.
    """
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(prog="python -m cvml.evaluate.secondary")
    add_period_argument(parser)
    folder = results_dir(parser.parse_args(argv).period, job_dir)
    # As text, so that the values of this file are written back as they were.
    classes = pl.read_csv(folder / "classification.csv", infer_schema=False)
    gaps = classes.filter(table="gaps").with_columns(
        pl.col("difference", "ci_low", "ci_high", "p_value").cast(pl.Float64)
    )

    tests = secondary_table(
        pl.concat(
            [
                pl.read_csv(folder / "longonly.csv", infer_schema_length=None)
                .filter(arm="m1")
                .select(
                    question=pl.lit(1),
                    test=pl.lit("sharpe"),
                    universe="universe",
                    estimate="ir_gap",
                    p_value="p_value",
                ),
                adapting.secondary_inputs(
                    pl.read_csv(folder / "adapting.csv", infer_schema_length=None)
                ),
                *(
                    gaps.filter(arm=arm, against=against).select(
                        question=pl.lit(7),
                        test=pl.lit(test),
                        universe="universe",
                        estimate="difference",
                        p_value="p_value",
                    )
                    for test, (arm, against) in (
                        ("sharpe", classification.TESTED),
                        (NET_SIGN, ("m2-class", "m2-squared")),
                    )
                ),
            ],
            how="vertical_relaxed",
        ),
        load_config(),
    )
    tests.write_csv(folder / "secondary_tests.csv", float_precision=10)
    _sentence_first(classes, gaps, tests).write_csv(folder / "classification.csv")
    return 0


def _sentence_first(classes: pl.DataFrame, gaps: pl.DataFrame, tests: pl.DataFrame) -> pl.DataFrame:
    """``classification.csv`` with the sentence of question 7 before each reading.

    Without "classification helps" the text of the first line of the reading
    table stands in place of any other. ``line`` stays as found.
    """
    readings = {}
    for universe, line in classes.filter(table="readings").select("universe", "line").iter_rows():
        found = tests.filter(question=7, test="sharpe", universe=universe)["sentence"].item()
        intervals = {
            (row["arm"], row["against"]): (row["ci_low"], row["ci_high"])
            for row in gaps.filter(universe=universe).iter_rows(named=True)
        }
        shown = line if found == CLAIMS[7] else "no_evidence"
        readings[universe] = f"{found.capitalize()}. {classification.sentence(shown, intervals)}"
    values = [
        readings[universe] if table == "readings" else None
        for table, universe in classes.select("table", "universe").iter_rows()
    ]
    return classes.with_columns(reading=pl.Series(values, dtype=pl.String))


if __name__ == "__main__":
    sys.exit(main())
