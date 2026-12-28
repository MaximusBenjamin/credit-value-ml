"""The two linear models: L0, the classic reference, and L1, the linear opponent.

Both are used like every model of the study: a design function turns a feature
table into one row of numbers per panel row, in the panel's order, so that the
row positions of :mod:`cvml.models.protocol` fit it; the model then has
``fit(X, y, w)`` and ``predict(X)``. A row that is not eligible is all NaN and
both models refuse it, so pass eligible rows only.

**L0** is least squares on the two rating flags, ``call``, the logarithm of
maturity, ``vol12`` and industry dummies, fitted on one month and universe and
scored on the same rows. A missing ``vol12`` is the median of its month and
universe, with a flag.

**L1** is ridge regression on every input of :func:`cvml.features.build.linear_inputs`,
with a natural spline of five knots in maturity and in ``vol12`` and the
interaction of each yes/no input with those two. There is no other interaction:
these define "linear" for the study. Its penalty is a tuned setting.
"""

from typing import Self

import numpy as np
import polars as pl
from numpy.typing import NDArray
from scipy import linalg

from cvml.features.registry import REGISTRY

__all__ = [
    "FLAGS",
    "KNOTS",
    "L0",
    "L0_COLUMNS",
    "L1",
    "L1_COLUMNS",
    "SPACE",
    "SPLINED",
    "l0_design",
    "l1_design",
    "natural_spline",
]

# The yes/no inputs. Each is interacted with both splines in L1. ``spc_rat`` is
# the same for every bond of a universe, so its columns are zero in a model of one.
FLAGS = ("call", "144a", "spc_rat", "mdc_rat")
# The inputs L1 bends.
SPLINED = ("log_tmat", "vol12")
# Fixed knots on the rank scale of the linear inputs, which runs from -0.5 to
# 0.5: its 5th, 27.5th, 50th, 72.5th and 95th percentiles.
KNOTS = (-0.45, -0.225, 0.0, 0.225, 0.45)
# What tuning searches, per setting of L1: (low, high, kind). The inputs have a
# variance of about 1/12, so the range runs from almost no shrinkage to almost
# only the mean.
SPACE = {"penalty": (1e-6, 10.0, "log")}

_INDUSTRIES = tuple(range(1, 18))  # Fama-French 17
_INDUSTRY_COLUMNS = tuple(f"ff17num_{code}" for code in _INDUSTRIES)
_L0_NUMBERS = ("spc_rat", "mdc_rat", "call", "log_tmat")
_PLAIN = tuple(e.name for e in REGISTRY if not e.categorical and e.name not in SPLINED)
_MISSING = tuple(f"{e.name}_missing" for e in REGISTRY)
_SPLINE_COLUMNS = tuple(f"{name}_spline{k}" for name in SPLINED for k in range(1, len(KNOTS)))

L0_COLUMNS = (*_L0_NUMBERS, "vol12", "vol12_missing", *_INDUSTRY_COLUMNS)
L1_COLUMNS = (
    *_PLAIN,
    *_MISSING,
    *_INDUSTRY_COLUMNS,
    *_SPLINE_COLUMNS,
    *(f"{flag}*{column}" for flag in FLAGS for column in _SPLINE_COLUMNS),
)

Floats = NDArray[np.float64]


def l0_design(features: pl.DataFrame) -> Floats:
    """The inputs of L0, the columns :data:`L0_COLUMNS`.

    ``features`` is the table of :func:`cvml.features.build.build_features`, with raw
    values. Returns a float array with one row per row of ``features``; a row that is
    not eligible is all NaN. A missing ``vol12`` is filled with the median over the
    eligible rows of the row's month and universe, or 0 where none has a value (the
    first months of the panel). Raises :class:`ValueError` if an eligible row lacks
    another input or has an industry code outside 1 to 17.
    """
    needed = (*_L0_NUMBERS, "ff17num")
    eligible = features.filter("eligible")
    lacking = [name for name in needed if eligible[name].null_count()]
    if lacking:
        raise ValueError(f"eligible rows without {', '.join(lacking)}")
    _check_industries(eligible["ff17num"], lowest=1)

    median = pl.col("vol12").median().over("month", "hy", "eligible")
    filled = features.with_columns(
        vol12=pl.col("vol12").fill_null(median).fill_null(0.0),
        vol12_missing=pl.col("vol12").is_null(),
        **{
            f"ff17num_{code}": pl.col("ff17num").cast(pl.Int64).eq_missing(code)
            for code in _INDUSTRIES
        },
    )
    return filled.select(
        pl.when("eligible").then(pl.col(name).cast(pl.Float64)).alias(name) for name in L0_COLUMNS
    ).to_numpy()


def l1_design(linear: pl.DataFrame) -> Floats:
    """The inputs of L1, the columns :data:`L1_COLUMNS`.

    ``linear`` is the table of :func:`cvml.features.build.linear_inputs`: ranks,
    missing flags and the industry code. Returns a float array with one row per row
    of ``linear``. Each output row is made from its own input row alone. A row that
    is null there (not eligible) is all NaN. Raises :class:`ValueError` for an
    industry code outside 0 to 17.

    A flag's column is its rank, which is half of "yes/no minus the share of yes"
    (up to n / (n - 1)). Its interactions use twice that, so that their coefficients
    are differences in slope between yes and no.
    """
    rows = linear.select(pl.col((*_PLAIN, *_MISSING, "ff17num", *SPLINED)).cast(pl.Float64))
    # A null row has a null industry: keep it apart from code 0, "missing".
    absent = rows["ff17num"].is_null().to_numpy()
    _check_industries(rows["ff17num"].drop_nulls(), lowest=0)
    industry = rows["ff17num"].fill_null(0.0).to_numpy()
    dummies = (industry[:, None] == np.array(_INDUSTRIES)).astype(np.float64)

    plain = rows.select(*_PLAIN, *_MISSING).to_numpy()
    splines = np.hstack([natural_spline(rows[name].to_numpy()) for name in SPLINED])
    interactions = [2.0 * rows[flag].to_numpy()[:, None] * splines for flag in FLAGS]
    design: Floats = np.hstack([plain, dummies, splines, *interactions])
    design[absent] = np.nan
    return design


def natural_spline(x: Floats) -> Floats:
    """The natural cubic spline basis with knots :data:`KNOTS`, four columns.

    ``x`` is one input on the rank scale, -0.5 to 0.5. Returns a float array shaped
    (rows, 4). The basis is cubic between the knots and linear outside them. The
    columns are fixed combinations chosen so that, for ``x`` uniform on [-0.5, 0.5]
    as ranks are, each has mean 0 and the variance of ``x`` and no two are
    correlated; the first is ``x`` itself. A ridge penalty then weighs the bends as
    much as the straight line, instead of switching them off for being numerically
    small.
    """
    # Term by term, not a matrix product: BLAS can round a row differently when
    # other rows are added or removed, and a row's inputs must not change.
    terms = _truncated_cubic(x)
    mixed = sum(np.outer(terms[:, k], _ORTHOGONAL[k, 1:]) for k in range(terms.shape[1]))
    basis: Floats = mixed * np.sqrt(1.0 / 12.0)
    return basis


def _truncated_cubic(x: Floats) -> Floats:
    """1, ``x`` and the three bends of a restricted cubic spline, as columns."""
    first, *_, before, last = KNOTS

    def cube(knot: float) -> Floats:
        beyond = np.maximum(x - knot, 0.0)
        result: Floats = beyond * beyond * beyond
        return result

    bends = [
        (
            cube(knot)
            - cube(before) * (last - knot) / (last - before)
            + cube(last) * (before - knot) / (last - before)
        )
        / (last - first) ** 2
        for knot in KNOTS[:-2]
    ]
    return np.column_stack([np.ones_like(x), x, *bends])


def _orthogonaliser() -> Floats:
    """The matrix that makes :func:`_truncated_cubic` orthonormal on [-0.5, 0.5].

    Gauss-Legendre points on each piece between knots integrate the products of
    two cubics exactly.
    """
    nodes, weights = np.polynomial.legendre.leggauss(4)
    edges = np.array([-0.5, *KNOTS, 0.5])
    half = np.diff(edges)[:, None] / 2.0
    points = (edges[:-1][:, None] + half + half * nodes).ravel()
    mass = (half * weights).ravel()
    _, triangle = np.linalg.qr(np.sqrt(mass)[:, None] * _truncated_cubic(points))
    result: Floats = linalg.solve_triangular(triangle, np.diag(np.sign(np.diag(triangle))))
    return result


_ORTHOGONAL = _orthogonaliser()


class L0:
    """Least squares with an intercept. Fit and score the rows of one month and universe."""

    def fit(self, X: Floats, y: Floats, w: Floats) -> Self:
        """Fit on ``X``, ``y`` and row weights ``w``; return the model itself.

        Raises :class:`ValueError` for missing values or bad weights.
        """
        _check_training(X, y, w)
        root = np.sqrt(w)
        design = np.column_stack([np.ones(len(X)), X])
        # Minimum-norm solution: the industry dummies add up to the intercept,
        # and a flag can be constant. The fitted values do not depend on it.
        solution = np.linalg.lstsq(design * root[:, None], y * root, rcond=None)[0]
        self.intercept_ = float(solution[0])
        self.coefficients_: Floats = solution[1:]
        return self

    def predict(self, X: Floats) -> Floats:
        """One prediction per row of ``X``. Raises :class:`ValueError` before a fit."""
        return _predict(self, X)


class L1:
    """Ridge regression with an unpenalised intercept.

    Minimises ``sum(w * residual ** 2) / sum(w) + penalty * sum(coefficient ** 2)``,
    so that one penalty means the same for a small and a large training window.
    """

    def __init__(self, penalty: float) -> None:
        if not (np.isfinite(penalty) and penalty > 0):
            raise ValueError(f"the penalty must be a positive number, got {penalty}")
        self.penalty = float(penalty)

    def fit(self, X: Floats, y: Floats, w: Floats) -> Self:
        """Fit on ``X``, ``y`` and row weights ``w``; return the model itself.

        Raises :class:`ValueError` for missing values or bad weights.
        """
        _check_training(X, y, w)
        total = w.sum()
        x_mean = w @ X / total
        y_mean = w @ y / total
        centred = X - x_mean
        weighted = centred * w[:, None]
        gram = centred.T @ weighted / total
        gram[np.diag_indices_from(gram)] += self.penalty
        self.coefficients_: Floats = linalg.solve(
            gram, weighted.T @ (y - y_mean) / total, assume_a="pos"
        )
        self.intercept_ = float(y_mean - x_mean @ self.coefficients_)
        return self

    def predict(self, X: Floats) -> Floats:
        """One prediction per row of ``X``. Raises :class:`ValueError` before a fit."""
        return _predict(self, X)


def _predict(model: L0 | L1, X: Floats) -> Floats:
    if not hasattr(model, "coefficients_"):
        raise ValueError("the model has not been fitted")
    _check_inputs_matrix(X)
    if X.shape[1] != len(model.coefficients_):
        raise ValueError(f"X has {X.shape[1]} columns, the fit had {len(model.coefficients_)}")
    predicted: Floats = model.intercept_ + X @ model.coefficients_
    return predicted


def _check_inputs_matrix(X: Floats) -> None:
    if X.ndim != 2:
        raise ValueError("X must have two dimensions, rows by columns")
    if not np.isfinite(X).all():
        raise ValueError("X holds missing or infinite values: pass eligible rows only")


def _check_training(X: Floats, y: Floats, w: Floats) -> None:
    _check_inputs_matrix(X)
    if y.shape != (len(X),) or w.shape != (len(X),):
        raise ValueError("y and w must hold one value per row of X")
    if not np.isfinite(y).all():
        raise ValueError("y holds missing or infinite values: pass eligible rows only")
    if not (np.isfinite(w).all() and (w >= 0).all() and w.sum() > 0):
        raise ValueError("w must be finite, not negative and not all zero")


def _check_industries(codes: pl.Series, lowest: int) -> None:
    unknown = codes.filter((codes < lowest) | (codes > _INDUSTRIES[-1])).len()
    if unknown:
        raise ValueError(f"{unknown} rows have an industry code outside {lowest}-17")
