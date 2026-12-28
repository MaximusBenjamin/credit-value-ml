"""M1, the flexible model: gradient-boosted trees, for every loss of the study.

``X`` holds the columns of :func:`cvml.features.build.tree_inputs`, raw values
with their gaps: a tree learns where a missing value goes. ``ff17num`` is a code
without an order and is split as a category, as XGBoost 3.5.0 does by default:
one industry against all others.

``loss`` decides what ``y`` and the prediction are:

* ``squared`` (M1): one number per row.
* ``huber`` (M1-huber): one number per row, pseudo-Huber with ``huber_slope`` as
  δ, ``δ² (√(1 + (r/δ)²) - 1)``. XGBoost takes the gradient of exactly this and,
  for the step length, ``1 / √(1 + (r/δ)²)`` in place of its second derivative.
* ``ordinal`` (M1-class): four 0/1 columns, 1 = above the cut. Each has its own
  tree in every round, and the prediction is the four probabilities of being
  above, as they come out.

The number of trees is a tuned setting; nothing is stopped early on other data.

A model fits and predicts on one thread, whatever the machine or ``CVML_THREADS``
say, so that it repeats exactly; callers run many fits side by side.
"""

import json
from collections.abc import Sequence
from typing import Self

import numpy as np
import xgboost
from numpy.typing import NDArray

from cvml.features.registry import REGISTRY

__all__ = ["COLUMNS", "CUTS", "LOSSES", "M1", "SPACE"]

# Every setting: the lowest and highest value the tuning may try, and how to draw it.
SPACE: dict[str, tuple[float, float, str]] = {
    "depth": (2, 8, "int"),
    "learning_rate": (0.02, 0.2, "log"),
    "trees": (100, 800, "int"),
    "row_share": (0.5, 1.0, "float"),
    "column_share": (0.5, 1.0, "float"),
    "min_child_weight": (1.0, 100.0, "log"),
    "l2": (0.1, 100.0, "log"),
}
LOSSES = ("squared", "huber", "ordinal")
# The yes/no questions of the ordinal loss: the cuts between five quintiles.
CUTS = 4
# The columns of ``X`` unless others are named.
COLUMNS = tuple(entry.name for entry in REGISTRY)
_CATEGORIES = frozenset(entry.name for entry in REGISTRY if entry.categorical)

_OBJECTIVES = {
    "squared": "reg:squarederror",
    "huber": "reg:pseudohubererror",
    "ordinal": "binary:logistic",
}

Floats = NDArray[np.float64]


class M1:
    """Boosted trees with the settings of :data:`SPACE`.

    ``columns`` names the columns of ``X``, in order. ``seed`` draws the rows and
    columns each tree sees. ``device`` is ``cpu`` or ``cuda``.
    """

    def __init__(
        self,
        *,
        depth: int,
        learning_rate: float,
        trees: int,
        row_share: float,
        column_share: float,
        min_child_weight: float,
        l2: float,
        loss: str = "squared",
        huber_slope: float | None = None,
        seed: int,
        device: str = "cpu",
        columns: Sequence[str] = COLUMNS,
    ) -> None:
        if loss not in LOSSES:
            raise ValueError(f"unknown loss: {loss!r}")
        if (loss == "huber") != (huber_slope is not None):
            raise ValueError("huber_slope is needed for the huber loss, and only for it")
        if huber_slope is not None and not (np.isfinite(huber_slope) and huber_slope > 0):
            raise ValueError(f"huber_slope must be a positive number, got {huber_slope}")
        if not (depth >= 1 and trees >= 1):
            raise ValueError(f"depth and trees must be at least 1, got {depth} and {trees}")
        if not (np.isfinite(learning_rate) and learning_rate > 0):
            raise ValueError(f"learning_rate must be a positive number, got {learning_rate}")
        for name, share in (("row_share", row_share), ("column_share", column_share)):
            if not 0 < share <= 1:
                raise ValueError(f"{name} must be in (0, 1], got {share}")
        for name, value in (("min_child_weight", min_child_weight), ("l2", l2)):
            if not (np.isfinite(value) and value >= 0):
                raise ValueError(f"{name} must not be negative, got {value}")
        if not 0 <= seed < 2**31:
            raise ValueError(f"seed must be in [0, 2**31), got {seed}")
        if device not in ("cpu", "cuda"):
            raise ValueError(f"device must be 'cpu' or 'cuda', got {device!r}")
        if len(set(columns)) != len(columns) or not columns:
            raise ValueError("columns must name every column of X once")
        self.loss = loss
        self.trees = int(trees)
        self.device = device
        self.columns = tuple(columns)
        self.types = ["c" if name in _CATEGORIES else "q" for name in self.columns]
        self.params: dict[str, object] = {
            "objective": _OBJECTIVES[loss],
            "tree_method": "hist",
            "device": device,
            "nthread": 1,
            "seed": int(seed),
            "max_depth": int(depth),
            "eta": float(learning_rate),
            "subsample": float(row_share),
            "colsample_bytree": float(column_share),
            "min_child_weight": float(min_child_weight),
            "lambda": float(l2),
        }
        if huber_slope is not None:
            self.params["huber_slope"] = float(huber_slope)
        if loss == "ordinal":
            self.params["multi_strategy"] = "one_output_per_tree"

    def fit(self, X: Floats, y: Floats, w: Floats) -> Self:
        """Fit on ``X``, ``y`` and row weights ``w``; return the model itself.

        ``y`` has one value per row, or four columns of 0 and 1 for the ordinal loss.
        Raises :class:`ValueError` for bad inputs, and :class:`RuntimeError` if a GPU was
        asked for and none was used.
        """
        self._check_inputs(X)
        _check_target(self.loss, len(X), y, w)
        data = xgboost.QuantileDMatrix(
            X,
            label=y,
            weight=w,
            feature_types=self.types,
            enable_categorical=True,
            nthread=1,
        )
        booster = xgboost.train(self.params, data, num_boost_round=self.trees)
        if self.device == "cuda":
            used = json.loads(booster.save_config())["learner"]["generic_param"]["device"]
            if not used.startswith("cuda"):
                raise RuntimeError(f"no GPU: XGBoost fitted on {used!r} instead of the GPU")
        self.booster_ = booster
        return self

    def predict(self, X: Floats) -> Floats:
        """One value per row; for the ordinal loss one row of four probabilities."""
        if not hasattr(self, "booster_"):
            raise ValueError("the model has not been fitted")
        self._check_inputs(X)
        data = xgboost.DMatrix(X, feature_types=self.types, enable_categorical=True, nthread=1)
        predicted: Floats = self.booster_.predict(data).astype(np.float64)
        return predicted

    def _check_inputs(self, X: Floats) -> None:
        if X.ndim != 2 or X.shape[1] != len(self.columns):
            raise ValueError(f"X must have the {len(self.columns)} columns {self.columns}")
        if np.isinf(X).any():
            raise ValueError("X holds infinite values; a missing value is NaN")
        for position, kind in enumerate(self.types):
            if kind == "c":
                codes = X[:, position]
                codes = codes[~np.isnan(codes)]
                if ((codes < 0) | (codes != np.floor(codes))).any():
                    name = self.columns[position]
                    raise ValueError(f"{name} holds a code that is not a whole number from 0 on")


def _check_target(loss: str, rows: int, y: Floats, w: Floats) -> None:
    shape = (rows, CUTS) if loss == "ordinal" else (rows,)
    if y.shape != shape:
        raise ValueError(f"y must have shape {shape} for the {loss} loss, got {y.shape}")
    if not np.isfinite(y).all():
        raise ValueError("y holds missing or infinite values: pass eligible rows only")
    if loss == "ordinal" and not ((y == 0) | (y == 1)).all():
        raise ValueError("y must hold only 0 and 1 for the ordinal loss")
    if w.shape != (rows,):
        raise ValueError("w must hold one value per row of X")
    if not (np.isfinite(w).all() and (w >= 0).all() and w.sum() > 0):
        raise ValueError("w must be finite, not negative and not all zero")
