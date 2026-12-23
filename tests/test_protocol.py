import dataclasses
import datetime as dt
import hashlib
import os
import subprocess
import sys
from functools import cache

import numpy as np
import numpy.typing as npt
import polars as pl
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from cvml.config import load_config
from cvml.models.protocol import (
    Split,
    assign_folds,
    fit_predict,
    fold_of,
    issuer_groups,
    protocol_a,
    protocol_b,
)
from cvml.synthetic import SyntheticData, SyntheticSettings, generate

CONFIG = load_config()
FOLDS = CONFIG.protocol.folds
ASSIGNMENTS = CONFIG.protocol.fold_assignments
WINDOW = CONFIG.protocol.train_months
HALF_LIFE = CONFIG.protocol.half_life_months


def _panel(rows: list[tuple[int, float | None, str | None]]) -> pl.DataFrame:
    """A table of identifiers only: month number from January 2010, permno, issuer_cusip."""
    return pl.DataFrame(
        {
            "date": [dt.datetime(2010 + m // 12, m % 12 + 1, 28) for m, _, _ in rows],
            "permno": [p for _, p, _ in rows],
            "issuer_cusip": [c for _, _, c in rows],
        },
        schema={"date": pl.Datetime("us"), "permno": pl.Float64, "issuer_cusip": pl.Categorical},
    )


def _everything(panel: pl.DataFrame) -> npt.NDArray[np.bool_]:
    return np.ones(panel.height, dtype=bool)


def _months(panel: pl.DataFrame) -> npt.NDArray[np.int64]:
    return (panel["date"].dt.year().cast(pl.Int64) * 12 + panel["date"].dt.month()).to_numpy()


def _shared(column: pl.Series, split: Split) -> set[object]:
    """Identifiers found both among the training rows and among the scored rows."""
    train = set(column.gather(split.train).drop_nulls().to_list())
    score = set(column.gather(split.score).drop_nulls().to_list())
    return train & score


def _identifiers(panel: pl.DataFrame) -> tuple[pl.Series, pl.Series]:
    return panel["permno"].fill_nan(None), panel["issuer_cusip"].cast(pl.String)


@cache
def _data(**changes: float) -> SyntheticData:
    return generate(SyntheticSettings(**changes), seed=11)  # type: ignore[arg-type]


# Many issuers with two issuer_cusip and many rows without permno.
_HARD = {"two_cusip_rate": 0.5, "missing_permno_rate": 0.2}


def _universes(panel: pl.DataFrame) -> list[npt.NDArray[np.bool_]]:
    high_yield = (panel["spc_rat"] == CONFIG.universe.hy_spc_rat).to_numpy()
    return [high_yield, ~high_yield]


# --- issuer groups and folds -------------------------------------------------


def test_C37_rows_are_linked_through_shared_identifiers() -> None:
    panel = _panel(
        [
            (0, 1, "AAAAAA"),
            (0, None, "AAAAAA"),  # same issuer, permno missing
            (0, 1, "BBBBBB"),  # same issuer, second issuer_cusip
            (0, None, "BBBBBB"),
            (0, 2, "BBBBBB"),  # a second permno on a shared issuer_cusip
            (0, 2, "CCCCCC"),
            (0, None, "DDDDDD"),  # never linked
            (0, 3, "000001"),
            (0, None, "000003"),  # digits: not the same as permno 3
            (0, float("nan"), "AAAAAA"),
            (0, 4, None),
        ]
    )
    assert issuer_groups(panel).to_list() == [
        *["permno:1"] * 6,
        "cusip:DDDDDD",
        "permno:3",
        "cusip:000003",
        "permno:1",
        "permno:4",
    ]


def test_C37_rows_that_cannot_be_grouped_are_refused() -> None:
    with pytest.raises(ValueError, match="neither permno nor issuer_cusip"):
        issuer_groups(_panel([(0, None, None)]))
    with pytest.raises(ValueError, match="not whole"):
        issuer_groups(_panel([(0, 1.5, "AAAAAA")]))


def test_C39_fold_is_the_documented_hash() -> None:
    for assignment in range(ASSIGNMENTS):
        digest = hashlib.sha256(f"permno:10001|{assignment}|7".encode()).hexdigest()
        assert fold_of("permno:10001", assignment, 7, 5) == int(digest, 16) % 5


def test_C37_link_outside_the_universe_still_counts() -> None:
    panel = _panel([(0, None, "XXXXXX"), (0, 1, "YYYYYY"), (0, 1, "XXXXXX")])
    in_universe = np.array([True, True, False])
    folds = assign_folds(panel, CONFIG)
    assert (folds == folds[0]).all()
    for split in protocol_b(panel, in_universe, [2010 * 12 + 1], CONFIG):
        assert split.train.size == 0
        assert split.score.tolist() == [0, 1]


_ROWS = st.lists(
    st.tuples(
        st.integers(0, 17),
        st.one_of(st.none(), st.integers(1, 12).map(float)),
        st.sampled_from("ABCDEFGHIJKLMNOP"),
    ),
    min_size=1,
    max_size=60,
)


@settings(max_examples=200, deadline=None)
@given(rows=_ROWS)
def test_C37_no_identifier_on_both_sides_of_any_split(
    rows: list[tuple[int, float | None, str]],
) -> None:
    panel = _panel(rows)
    months = _months(panel)
    permno, cusip = _identifiers(panel)
    scored = np.zeros((panel.height, ASSIGNMENTS), dtype=int)
    for split in protocol_b(panel, _everything(panel), months.tolist(), CONFIG):
        (month,) = split.score_months
        assert not _shared(permno, split)
        assert not _shared(cusip, split)
        assert ((months[split.train] <= month) & (months[split.train] > month - WINDOW)).all()
        assert (months[split.score] == month).all()
        assert split.assignment is not None
        scored[split.score, split.assignment] += 1
    assert (scored == 1).all()


# --- the artificial panel ----------------------------------------------------


@pytest.mark.parametrize("changes", [{}, _HARD])
def test_C37_no_issuer_is_on_both_sides(changes: dict[str, float]) -> None:
    panel = _data(**changes).panel
    permno, cusip = _identifiers(panel)
    months = np.unique(_months(panel)).tolist()
    seen = set()
    for universe in _universes(panel):
        for split in protocol_b(panel, universe, months, CONFIG):
            assert universe[split.train].all() and universe[split.score].all()
            assert not _shared(permno, split)
            assert not _shared(cusip, split)
            seen.add((split.assignment, split.fold))
    assert seen == {(a, k) for a in range(ASSIGNMENTS) for k in range(FOLDS)}


def test_C37_true_issuers_stay_whole() -> None:
    # Every issuer has a permno here, so the identifiers can link all its rows.
    data = _data(unlinked_rate=0.0, **_HARD)
    panel, issuer = data.panel, data.truth["issuer_id"]
    permno, cusip = _identifiers(panel)
    rows = pl.DataFrame({"issuer": issuer, "cusip": cusip, "permno": permno})
    # The case is really there: several issuer_cusip, and permno missing in part.
    per_issuer = rows.group_by("issuer").agg(
        cusips=pl.col("cusip").n_unique(),
        missing=pl.col("permno").is_null().any(),
    )
    assert per_issuer.filter((pl.col("cusips") > 1) & pl.col("missing")).height > 0
    # And the data allows the link: no issuer_cusip is without a permno throughout.
    assert rows.group_by("cusip").agg(pl.col("permno").count())["permno"].min() > 0

    for split in protocol_b(panel, _everything(panel), np.unique(_months(panel)).tolist(), CONFIG):
        assert not _shared(issuer, split)


def test_C37_grouping_without_links_would_leak() -> None:
    """The panel is hard enough to catch the obvious shortcut: permno, else issuer_cusip."""
    data = _data(unlinked_rate=0.0, **_HARD)
    permno, cusip = _identifiers(data.panel)
    naive = pl.DataFrame([permno.cast(pl.Int64).cast(pl.String).alias("p"), cusip]).select(
        pl.coalesce("p", "issuer_cusip")
    )
    folds = np.array([fold_of(g, 0, CONFIG.base_seed, FOLDS) for g in naive.to_series()])
    issuer = data.truth["issuer_id"].to_numpy()
    assert any(len(np.unique(folds[issuer == i])) > 1 for i in np.unique(issuer))


def test_C38_protocol_b_window_and_weights() -> None:
    panel = _data().panel
    months = _months(panel)
    present = np.unique(months)
    splits = list(protocol_b(panel, _everything(panel), present.tolist(), CONFIG))
    assert {split.score_months[0] for split in splits} == set(present.tolist())
    for split in splits:
        (month,) = split.score_months
        age = month - months[split.train]
        assert months[split.train].max() == month
        assert age.max() == min(WINDOW - 1, month - present[0])
        np.testing.assert_allclose(split.weight, 0.5 ** (age / HALF_LIFE))
        assert (months[split.score] == month).all()
    # Halving: full weight at t, half three months earlier.
    last = splits[-1]
    age = last.score_months[0] - months[last.train]
    assert set(last.weight[age == 0]) == {1.0}
    assert set(last.weight[age == 3]) == {0.5}


def test_C38_protocol_b_trains_on_every_other_fold_in_the_window() -> None:
    panel = _data().panel
    months = _months(panel)
    folds = assign_folds(panel, CONFIG)
    month = int(months.max())
    for split in protocol_b(panel, _everything(panel), [month], CONFIG):
        assert split.assignment is not None
        fold = folds[:, split.assignment]
        window = (months > month - WINDOW) & (months <= month)
        np.testing.assert_array_equal(split.train, np.flatnonzero(window & (fold != split.fold)))
        np.testing.assert_array_equal(
            split.score, np.flatnonzero((months == month) & (fold == split.fold))
        )


def test_C38_protocol_a_uses_only_the_past() -> None:
    panel = _data().panel
    months = _months(panel)
    wanted = np.unique(months)[12:]  # from the second year on
    rows = _universes(panel)[1]
    splits = list(protocol_a(panel, rows, wanted.tolist(), CONFIG))
    assert [len(split.score_months) for split in splits] == [12] * 4
    scored = []
    for split in splits:
        january = (split.score_months[0] - 1) // 12 * 12 + 1
        assert months[split.train].max() == january - 1
        assert months[split.train].max() < min(split.score_months)
        np.testing.assert_array_equal(split.train, np.flatnonzero(rows & (months < january)))
        assert (split.weight == 1.0).all() and split.weight.size == split.train.size
        assert split.assignment is None and split.fold is None
        scored.extend(split.score.tolist())
    np.testing.assert_array_equal(np.sort(scored), np.flatnonzero(rows & (months >= wanted[0])))


def test_C38_protocol_a_refits_in_january_even_when_asked_for_later_months() -> None:
    panel = _data().panel
    months = _months(panel)
    june = 2012 * 12 + 6
    (split,) = protocol_a(panel, _everything(panel), [june], CONFIG)
    assert split.score_months == (june,)
    assert months[split.train].max() == 2011 * 12 + 12
    assert (months[split.score] == june).all()


_DIGEST = """
import hashlib
import numpy as np
import polars as pl
from cvml.config import load_config
from cvml.models.protocol import assign_folds, protocol_a, protocol_b
from cvml.synthetic import SyntheticSettings, generate

config = load_config()
panel = generate(SyntheticSettings(), seed=11).panel
months = (panel["date"].dt.year() * 12 + panel["date"].dt.month()).unique().sort().to_list()
rows = np.ones(panel.height, dtype=bool)
digest = hashlib.sha256(assign_folds(panel, config).tobytes())
for protocol in (protocol_a, protocol_b):
    for split in protocol(panel, rows, months[12:], config):
        digest.update(repr((split.score_months, split.assignment, split.fold)).encode())
        for values in (split.train, split.weight, split.score):
            digest.update(values.tobytes())
print(digest.hexdigest())
"""


def test_C39_same_splits_in_separate_processes() -> None:
    digests = [
        subprocess.run(
            [sys.executable, "-c", _DIGEST],
            env={**os.environ, "PYTHONHASHSEED": hash_seed},
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        for hash_seed in ("1", "2")
    ]
    assert len(digests[0]) == 64
    assert digests[0] == digests[1]


def test_C39_assignments_differ_from_each_other() -> None:
    folds = assign_folds(_data().panel, CONFIG)
    assert folds.shape == (_data().panel.height, ASSIGNMENTS)
    assert set(np.unique(folds).tolist()) == set(range(FOLDS))
    for one in range(ASSIGNMENTS):
        for other in range(one + 1, ASSIGNMENTS):
            assert (folds[:, one] != folds[:, other]).mean() > 0.5


def test_C39_seed_changes_the_folds() -> None:
    panel = _data().panel
    other = dataclasses.replace(CONFIG, base_seed=CONFIG.base_seed + 1)
    assert (assign_folds(panel, CONFIG) != assign_folds(panel, other)).any()


def test_splits_read_only_dates_and_identifiers() -> None:
    panel = _data().panel
    month = [int(_months(panel).max())]
    bare = panel.select("date", "permno", "issuer_cusip")
    for protocol in (protocol_a, protocol_b):
        full = list(protocol(panel, _everything(panel), month, CONFIG))
        reduced = list(protocol(bare, _everything(bare), month, CONFIG))
        assert len(full) == len(reduced) > 0
        for one, two in zip(full, reduced, strict=True):
            np.testing.assert_array_equal(one.train, two.train)
            np.testing.assert_array_equal(one.score, two.score)


# --- the model interface -----------------------------------------------------


class _Recorder:
    """A model that keeps what it was handed and predicts its second input."""

    def fit(
        self,
        X: npt.NDArray[np.float64],
        y: npt.NDArray[np.float64],
        w: npt.NDArray[np.float64],
    ) -> None:
        self.fitted = (X, y, w)

    def predict(self, X: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        return X[:, 1]


def _split() -> Split:
    return Split((1,), 0, 0, np.array([0, 2]), np.array([0.5, 1.0]), np.array([3, 1]), n_rows=4)


def test_model_gets_the_training_rows_and_weights_and_nothing_else() -> None:
    X = np.arange(8.0).reshape(4, 2)
    y = np.array([10.0, 11.0, 12.0, 13.0])
    model = _Recorder()
    predicted = fit_predict(model, X, y, _split())
    np.testing.assert_array_equal(model.fitted[0], X[[0, 2]])
    np.testing.assert_array_equal(model.fitted[1], [10.0, 12.0])
    np.testing.assert_array_equal(model.fitted[2], [0.5, 1.0])
    np.testing.assert_array_equal(predicted, [7.0, 3.0])


def test_model_refuses_inputs_that_are_not_the_whole_numeric_table() -> None:
    y = np.zeros(4)
    with pytest.raises(TypeError, match="floats"):
        fit_predict(_Recorder(), np.array([["cusip", 1.0]] * 4, dtype=object), y, _split())
    with pytest.raises(ValueError, match="rows of the panel"):
        fit_predict(_Recorder(), np.zeros((3, 2)), y, _split())
    with pytest.raises(ValueError, match="rows of the panel"):
        fit_predict(_Recorder(), np.zeros((4, 2)), np.zeros(5), _split())


def test_rows_must_be_a_mask_over_the_panel() -> None:
    panel = _panel([(0, 1, "AAAAAA"), (0, 2, "BBBBBB")])
    for rows in (np.array([0, 1]), np.array([True])):
        with pytest.raises(ValueError, match="boolean mask"):
            next(protocol_b(panel, rows, [2010 * 12 + 1], CONFIG))
