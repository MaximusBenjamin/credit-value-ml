"""Holm correction and the sentences of the secondary questions::

    table = secondary_table(tests, config)

Two families are corrected on their own: the eight Sharpe tests of questions 1,
5, 6 and 7 in both universes, and the four fit tests of questions 5 and 6. The
sentences "adapting helps", "the longer window helps" and "classification helps"
come from this table alone, one universe at a time.
"""

import polars as pl

from cvml.config import Config
from cvml.evaluate import stats
from cvml.portfolio.sorts import UNIVERSES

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
    questions 1, 5, 6 and 7 and universe, one ``fit`` row for questions 5 and 6,
    and for question 7 a ``net_sign`` row (the Sharpe gap of M2-class over
    M2-squared, no p-value needed). The Sharpe pairs are M1 minus L1 long only
    (1), M1 minus M1-fixed (5), M1-long minus M1 (6) and M1-class minus M1 (7).

    ``significant`` says that the adjusted p-value is at most the significance
    level and the estimate has the favourable sign. ``sentence`` is the outcome
    of questions 5, 6 and 7 for the row's universe.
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
