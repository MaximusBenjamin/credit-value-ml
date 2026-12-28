"""M2: a small neural net, many copies trained at once as one batched set of weights.

The net is a multi-layer perceptron with SiLU, dropout, AdamW and weight decay.
Its inputs are those of the linear models as :func:`design` lays them out: the
ranks, the missing flags and one column per industry. It never sees a key or a
return.

**Batched.** All fits of one unit of work (the 15 of a tuning trial, or the 5
folds x 5 assignments x seeds of a scored month) are one stack of weights,
multiplied with ``baddbmm``. Each net has its own training rows, row weights,
initial weights and order of rows. AdamW works element by element, so a net in a
stack is trained as it would be alone.

**Steps.** Every net takes the same number of steps an epoch, the number the
longest one needs at ``batch_size`` rows a step; a shorter net has smaller steps.
No net is ever stepped on an empty batch.

**Losses**, per row, with ``r`` the residual: ``huber`` is the pseudo-Huber loss
``d**2 * (sqrt(1 + (r / d)**2) - 1)`` with ``d`` the ``huber_slope``; ``squared``
is ``r**2``; ``ordinal`` is the sum of four log losses, for targets that are 1
above a cut and 0 at or below it, and predicts the probabilities of being above.

**Repeating.** Every random number comes from a generator seeded with SHA-256 of
the study's seed and the caller's seed text. The numbers a net gets depend on the nets
it is stacked with, so stack the fits of one unit only, never across units.

PyTorch is imported when a net is first trained, so that this module can be
imported where it is absent, and by a supervisor, which must not import it.
"""

import hashlib
import itertools
import os
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal, Self, get_args

import numpy as np
import polars as pl
from numpy.typing import NDArray

from cvml.features.registry import REGISTRY
from cvml.models.protocol import Split

__all__ = [
    "BATCH_SIZE",
    "COLUMNS",
    "DROPOUT",
    "LAYERS",
    "MLP",
    "ORDINAL_OUTPUTS",
    "SPACE",
    "WIDTH",
    "DivergedError",
    "Loss",
    "Settings",
    "design",
    "fit_predict_splits",
    "mean_and_spread",
]

Loss = Literal["huber", "squared", "ordinal"]
# "Is the bond above the 20th, 40th, 60th, 80th percentile?"
ORDINAL_OUTPUTS = 4
# The limits of the architecture, both ends included. LAYERS counts hidden layers.
LAYERS = (2, 3)
WIDTH = (64, 256)
DROPOUT = (0.0, 0.3)
# What tuning searches: setting name to lowest, highest and kind of scale.
SPACE: dict[str, tuple[float, float, str]] = {
    "layers": (*LAYERS, "int"),
    "width": (*WIDTH, "log_int"),
    "dropout": (*DROPOUT, "float"),
    "learning_rate": (3e-4, 1e-2, "log"),
    "weight_decay": (1e-5, 1e-1, "log"),
    "epochs": (5, 40, "int"),
}
# Rows a net sees at each step. Not tuned.
BATCH_SIZE = 1024
# Rows a net is scored on at once.
_SCORE_CHUNK = 8192
_GPU_FRACTION = "0.8"

_INDUSTRIES = tuple(range(1, 18))  # Fama-French 17
_RANKED = tuple(e.name for e in REGISTRY if not e.categorical)
_MISSING = tuple(f"{e.name}_missing" for e in REGISTRY)
COLUMNS = (*_RANKED, *_MISSING, *(f"ff17num_{code}" for code in _INDUSTRIES))

Floats = NDArray[np.float64]
Ints = NDArray[np.int64]


class DivergedError(ValueError):
    """A net's training diverged: it predicts a value that is not finite."""


@dataclass(frozen=True)
class Settings:
    """What tuning chooses. ``epochs`` is the number of passes over the training rows."""

    layers: int
    width: int
    dropout: float
    learning_rate: float
    weight_decay: float
    epochs: int
    batch_size: int = BATCH_SIZE

    def __post_init__(self) -> None:
        """Raise :class:`ValueError` for a setting outside its limits."""
        for name, (low, high) in (("layers", LAYERS), ("width", WIDTH), ("dropout", DROPOUT)):
            if not low <= getattr(self, name) <= high:
                raise ValueError(f"{name} must be between {low} and {high}")
        if not (np.isfinite(self.learning_rate) and self.learning_rate > 0):
            raise ValueError("learning_rate must be a positive number")
        if not (np.isfinite(self.weight_decay) and self.weight_decay >= 0):
            raise ValueError("weight_decay must not be negative")
        if self.epochs < 1 or self.batch_size < 1:
            raise ValueError("epochs and batch_size must be at least 1")


def design(linear: pl.DataFrame) -> Floats:
    """The inputs of the net, the columns :data:`COLUMNS`.

    ``linear`` is the table of :func:`cvml.features.build.linear_inputs`. Returns a
    float array with one row per row of ``linear``. The industry code becomes one
    column per industry, all 0 when it is missing (the missing flag says so). A row
    that is null there (not eligible) is all NaN, and training and scoring refuse it.
    Raises :class:`ValueError` for an industry code outside 0 to 17.
    """
    rows = linear.select(pl.col((*_RANKED, *_MISSING, "ff17num")).cast(pl.Float64))
    codes = rows["ff17num"]
    known = codes.drop_nulls()
    unknown = known.filter((known < 0) | (known > _INDUSTRIES[-1]) | (known != known.floor()))
    if unknown.len():
        raise ValueError(f"{unknown.len()} rows have an industry code outside 0-17")
    dummies = codes.fill_null(0.0).to_numpy()[:, None] == np.array(_INDUSTRIES)
    table: Floats = np.hstack(
        [rows.select(*_RANKED, *_MISSING).to_numpy(), dummies.astype(np.float64)]
    )
    table[codes.is_null().to_numpy()] = np.nan
    return table


def fit_predict_splits(
    X: Floats,
    y: Floats,
    splits: Sequence[Split],
    settings: Settings,
    *,
    loss: Loss,
    unit: str,
    seeds: int,
    base_seed: int,
    huber_slope: float | None = None,
    device: str = "cuda",
) -> pl.DataFrame:
    """Train ``seeds`` nets for every split, all at once, and predict their score rows.

    ``X`` (the columns of :func:`design`) and ``y`` hold one row per panel row, in
    the panel's order; rows the splits do not name may be anything. ``splits`` come
    from :mod:`cvml.models.protocol` and ``settings`` is a :class:`Settings`. ``loss``
    is ``huber``, ``squared`` or ``ordinal``; for ``ordinal``, ``y`` has four columns
    of 0 and 1. ``huber`` needs ``huber_slope``, the residual around which the loss
    turns from a square into a line. ``unit`` is the text every seed is made from,
    the unit's name without the model, so that two losses share their random draws,
    and ``base_seed`` is the study's seed. ``device`` is ``cuda``, or ``cpu`` for
    tests.

    Returns one row per split, seed and scored row: ``row`` (the position in the
    panel), ``assignment``, ``fold``, ``seed``, and ``predicted``, or ``p1`` to
    ``p4`` for ``ordinal``: the probabilities as the net gives them, not sorted.

    Raises :class:`ValueError` for nothing to fit or bad data,
    :class:`DivergedError` when a net's training diverged, and
    :class:`RuntimeError` without the GPU that was asked for.
    """
    if not splits or seeds < 1:
        raise ValueError("there is nothing to fit")
    for split in splits:
        if len(X) != split.n_rows or len(y) != split.n_rows:
            raise ValueError(f"X and y must have the {split.n_rows} rows of the panel")
        if not split.train.size or not split.score.size:
            raise ValueError("a split has no row to train on or none to score")

    used = np.unique(np.concatenate([rows for s in splits for rows in (s.train, s.score)]))
    inputs, target = _checked(
        X[used], y[used], loss, np.concatenate([s.train for s in splits]), used
    )
    nets = [(split, seed) for split in splits for seed in range(seeds)]
    torch = _torch()
    fitted = _Stack(
        torch,
        inputs,
        target,
        train=[np.searchsorted(used, split.train) for split, _ in nets],
        weights=[split.weight for split, _ in nets],
        seeds=[
            _seed(base_seed, unit, s.score_months, s.assignment, s.fold, seed) for s, seed in nets
        ],
        stack_seed=_seed(base_seed, unit, "stack"),
        settings=settings,
        loss=loss,
        huber_slope=huber_slope,
        device=device,
    )
    predicted = fitted.predict(inputs, [np.searchsorted(used, split.score) for split, _ in nets])

    sizes = [split.score.size for split, _ in nets]
    columns = {
        "row": np.concatenate([split.score for split, _ in nets]),
        "assignment": pl.Series(
            np.repeat([-1 if s.assignment is None else s.assignment for s, _ in nets], sizes)
        ),
        "fold": pl.Series(np.repeat([-1 if s.fold is None else s.fold for s, _ in nets], sizes)),
        "seed": np.repeat([seed for _, seed in nets], sizes),
    }
    values = np.concatenate(predicted)
    names = _outputs(loss)
    columns |= {name: values[:, i] for i, name in enumerate(names)}
    # Protocol A holds no issuer out: no assignment and no fold.
    return pl.DataFrame(columns).with_columns(
        pl.when(pl.col("assignment", "fold") >= 0).then(pl.col("assignment", "fold"))
    )


def mean_and_spread(scores: pl.DataFrame) -> pl.DataFrame:
    """The average prediction of every row and how far its nets disagree.

    ``scores`` is the table of :func:`fit_predict_splits` for one of the two losses
    that predict a number; it needs ``row`` and ``predicted``. Returns per ``row``:
    ``predicted``, the mean over assignments and seeds; ``predicted_spread``, the
    standard deviation across them; and their number, ``nets``. Sorted by ``row``.
    Raises :class:`ValueError` without ``predicted``: class probabilities are not
    averaged here.
    """
    if "predicted" not in scores.columns:
        raise ValueError("mean_and_spread needs the column predicted")
    return (
        scores.group_by("row")
        .agg(
            predicted=pl.col("predicted").mean(),
            predicted_spread=pl.col("predicted").std(),
            nets=pl.len(),
        )
        .sort("row")
    )


class MLP:
    """One net on its own, with the ``fit`` and ``predict`` of every model of the study.

    The study's runs use :func:`fit_predict_splits`, which trains many at once.
    """

    def __init__(
        self,
        *,
        layers: int,
        width: int,
        dropout: float,
        learning_rate: float,
        weight_decay: float,
        epochs: int,
        batch_size: int = BATCH_SIZE,
        loss: Loss = "huber",
        huber_slope: float | None = None,
        seed: int,
        device: str = "cuda",
    ) -> None:
        self.settings = Settings(
            layers, width, dropout, learning_rate, weight_decay, epochs, batch_size
        )
        self.loss, self.seed = loss, seed
        self.huber_slope, self.device = huber_slope, device

    def fit(self, X: Floats, y: Floats, w: Floats) -> Self:
        """Train on ``X``, ``y`` and row weights ``w``; return the model itself."""
        inputs, target = _checked(X, y, self.loss, np.arange(len(X)), np.arange(len(X)))
        self.n_columns_ = X.shape[1]
        self._fitted = _Stack(
            _torch(),
            inputs,
            target,
            train=[np.arange(len(X))],
            weights=[w],
            seeds=[_seed(self.seed)],
            stack_seed=_seed(self.seed, "stack"),
            settings=self.settings,
            loss=self.loss,
            huber_slope=self.huber_slope,
            device=self.device,
        )
        return self

    def predict(self, X: Floats) -> Floats:
        """One prediction per row of ``X``, or four probabilities for the ordinal loss."""
        if not hasattr(self, "_fitted"):
            raise ValueError("the model has not been fitted")
        if X.ndim != 2 or X.shape[1] != self.n_columns_:
            raise ValueError(f"X must have the {self.n_columns_} columns of the fit")
        _check_finite(X)
        (predicted,) = self._fitted.predict(np.asarray(X, np.float32), [np.arange(len(X))])
        return predicted if self.loss == "ordinal" else predicted[:, 0]


class _Stack:
    """Nets trained together. ``train`` holds each net's rows of ``inputs``."""

    def __init__(
        self,
        torch: Any,
        inputs: NDArray[np.float32],
        target: NDArray[np.float32],
        *,
        train: Sequence[Ints],
        weights: Sequence[Floats],
        seeds: Sequence[int],
        stack_seed: int,
        settings: Settings,
        loss: Loss,
        huber_slope: float | None,
        device: str,
    ) -> None:
        if loss == "huber" and not (huber_slope and huber_slope > 0):
            raise ValueError("the huber loss needs a positive huber_slope")
        for rows, weight in zip(train, weights, strict=True):
            if weight.shape != (len(rows),):
                raise ValueError("w must hold one value per training row")
            if not (np.isfinite(weight).all() and (weight >= 0).all() and weight.sum() > 0):
                raise ValueError("w must be finite, not negative and not all zero")

        self.torch, self.loss, self.settings = torch, loss, settings
        self.device = _device(torch, device)
        lengths = np.array([len(rows) for rows in train])
        longest = int(lengths.max())
        steps = -(-longest // settings.batch_size)
        if lengths.min() < steps:
            raise ValueError("a net has fewer training rows than the steps of an epoch")

        sizes = [inputs.shape[1], *[settings.width] * settings.layers, target.shape[1]]
        self.weights, self.biases = _initial(torch, seeds, sizes, self.device)
        self._train(inputs, target, train, weights, lengths, steps, stack_seed, huber_slope)

    def _train(
        self,
        inputs: NDArray[np.float32],
        target: NDArray[np.float32],
        train: Sequence[Ints],
        weights: Sequence[Floats],
        lengths: Ints,
        steps: int,
        stack_seed: int,
        huber_slope: float | None,
    ) -> None:
        torch, settings, device = self.torch, self.settings, self.device
        nets, longest = len(train), int(lengths.max())
        data = torch.from_numpy(inputs).to(device)
        goal = torch.from_numpy(target).to(device)

        rows = np.zeros((nets, longest), np.int64)
        weight = np.zeros((nets, longest), np.float32)
        for net, (own, w) in enumerate(zip(train, weights, strict=True)):
            rows[net, : len(own)] = own
            # Divided by the weight an average step holds, so that a step's loss
            # is an unbiased estimate of the net's weighted mean loss.
            weight[net, : len(own)] = w * (steps / w.sum())
        places, taken = _places(lengths, steps)
        width = taken.shape[2]

        rows_on = torch.from_numpy(rows).to(device)
        weight_on = torch.from_numpy(weight).to(device)
        places_on = torch.from_numpy(places.reshape(nets, -1)).to(device)
        taken_on = torch.from_numpy(taken).to(device)
        padding = torch.arange(longest, device=device)[None, :] >= torch.from_numpy(lengths).to(
            device
        ).unsqueeze(1)
        generator = torch.Generator(device=device).manual_seed(stack_seed)
        for tensor in (*self.weights, *self.biases):
            tensor.requires_grad_(True)
        optimiser = torch.optim.AdamW(
            [
                {"params": self.weights, "weight_decay": settings.weight_decay},
                {"params": self.biases, "weight_decay": 0.0},
            ],
            lr=settings.learning_rate,
        )

        for _ in range(settings.epochs):
            keys = torch.rand((nets, longest), generator=generator, device=device)
            keys.masked_fill_(padding, 2.0)  # the padding sorts behind the rows
            order = keys.argsort(dim=1, stable=True)
            batch_rows = rows_on.gather(1, order).gather(1, places_on).view(nets, steps, width)
            batch_weight = weight_on.gather(1, order).gather(1, places_on).view(nets, steps, width)
            batch_weight = batch_weight * taken_on
            for step in range(steps):
                index = batch_rows[:, step].reshape(-1)
                x = data.index_select(0, index).view(nets, width, -1)
                truth = goal.index_select(0, index).view(nets, width, -1)
                output = self._forward(x, generator)
                each = _losses(torch, self.loss, output, truth, huber_slope)
                optimiser.zero_grad(set_to_none=True)
                (each.sum(dim=2) * batch_weight[:, step]).sum().backward()
                optimiser.step()
        for tensor in (*self.weights, *self.biases):
            tensor.requires_grad_(False)

    def _forward(self, x: Any, generator: Any = None) -> Any:
        """``x`` is (nets, rows, inputs). Dropout only with a ``generator``."""
        torch, keep = self.torch, 1.0 - self.settings.dropout
        hidden = x
        for layer, (weight, bias) in enumerate(zip(self.weights, self.biases, strict=True)):
            hidden = torch.baddbmm(bias, hidden, weight)
            if layer < len(self.weights) - 1:
                hidden = torch.nn.functional.silu(hidden)
                if generator is not None and keep < 1.0:
                    mask = torch.empty_like(hidden).bernoulli_(keep, generator=generator)
                    hidden = hidden * mask / keep
        return hidden

    def predict(self, inputs: NDArray[np.float32], score: Sequence[Ints]) -> list[Floats]:
        """For each net, its outputs on its own rows of ``inputs``, shaped (rows, outputs)."""
        torch = self.torch
        sizes = [len(rows) for rows in score]
        longest = max(sizes)
        padded = np.zeros((len(score), longest), np.int64)
        for net, own in enumerate(score):
            padded[net, : len(own)] = own
        data = torch.from_numpy(inputs).to(self.device)
        rows = torch.from_numpy(padded).to(self.device)
        parts = []
        with torch.no_grad():
            for start in range(0, longest, _SCORE_CHUNK):
                chunk = rows[:, start : start + _SCORE_CHUNK]
                x = data.index_select(0, chunk.reshape(-1)).view(*chunk.shape, -1)
                output = self._forward(x)
                if self.loss == "ordinal":
                    output = torch.sigmoid(output)
                parts.append(output.cpu())
        every = torch.cat(parts, dim=1).numpy().astype(np.float64)
        if not np.isfinite(every).all():
            raise DivergedError("a net predicts a value that is not finite: its training diverged")
        return [every[net, :size] for net, size in enumerate(sizes)]


def _places(lengths: Ints, steps: int) -> tuple[Ints, NDArray[np.bool_]]:
    """Which places of its shuffled rows each net takes at each step.

    Both are shaped (nets, steps, width). Step ``s`` of a net with ``n`` rows takes
    the places from ``s * n // steps`` up to ``(s + 1) * n // steps``. ``taken``
    marks them; the other entries of a step fill its width and count for nothing.
    """
    edges = np.arange(steps + 1)[None, :] * lengths[:, None] // steps
    size = np.diff(edges, axis=1)
    offsets = np.arange(int(size.max()))[None, None, :]
    taken: NDArray[np.bool_] = offsets < size[:, :, None]
    places: Ints = np.where(taken, edges[:, :-1, None] + offsets, 0)
    return places, taken


def _losses(torch: Any, loss: Loss, output: Any, truth: Any, huber_slope: float | None) -> Any:
    """The loss of every row and output."""
    if loss == "huber":
        assert huber_slope is not None
        return huber_slope**2 * (torch.sqrt(1 + ((truth - output) / huber_slope) ** 2) - 1)
    if loss == "squared":
        return (truth - output) ** 2
    return torch.nn.functional.binary_cross_entropy_with_logits(output, truth, reduction="none")


def _initial(
    torch: Any, seeds: Sequence[int], sizes: Sequence[int], device: Any
) -> tuple[list[Any], list[Any]]:
    """Weights (nets, in, out) and biases (nets, 1, out), each net from its own seed.

    Uniform on +-1 / sqrt(inputs of the layer), as PyTorch's linear layer starts.
    """
    pairs = list(itertools.pairwise(sizes))
    weights = [torch.empty(len(seeds), before, after) for before, after in pairs]
    biases = [torch.empty(len(seeds), 1, after) for _, after in pairs]
    for net, seed in enumerate(seeds):
        generator = torch.Generator().manual_seed(seed)
        for (before, _), weight, bias in zip(pairs, weights, biases, strict=True):
            bound = before**-0.5
            weight[net].uniform_(-bound, bound, generator=generator)
            bias[net].uniform_(-bound, bound, generator=generator)
    return [w.to(device) for w in weights], [b.to(device) for b in biases]


def _outputs(loss: Loss) -> list[str]:
    if loss == "ordinal":
        return [f"p{i}" for i in range(1, ORDINAL_OUTPUTS + 1)]
    return ["predicted"]


def _checked(
    X: Floats, y: Floats, loss: Loss, train: Ints, used: Ints
) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    """Inputs and target as the net reads them. ``train`` and ``used`` are panel positions."""
    if loss not in get_args(Loss):
        raise ValueError(f"unknown loss: {loss!r}")
    if X.ndim != 2:
        raise ValueError("X must have two dimensions, rows by columns")
    _check_finite(X)
    shape = (len(X), ORDINAL_OUTPUTS) if loss == "ordinal" else (len(X),)
    if y.shape != shape:
        raise ValueError(f"y must have the shape {shape} for the {loss} loss")
    target = np.array(y, np.float32).reshape(len(X), -1)
    trained = target[np.searchsorted(used, np.unique(train))]
    if not np.isfinite(trained).all():
        raise ValueError("y holds missing or infinite values: pass eligible rows only")
    if loss == "ordinal" and not np.isin(trained, (0.0, 1.0)).all():
        raise ValueError("the ordinal loss needs labels of 0 and 1")
    target[~np.isfinite(target)] = 0.0  # rows that are only scored
    return np.asarray(X, np.float32), target


def _check_finite(X: Floats) -> None:
    if not np.isfinite(X).all():
        raise ValueError("X holds missing or infinite values: pass eligible rows only")


def _seed(*parts: object) -> int:
    """A seed that is the same in every process and on every machine."""
    text = "|".join(str(part) for part in parts)
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], "big") >> 1


def _torch() -> Any:
    """PyTorch, set to repeat itself and to the job's number of threads."""
    # Read by CuBLAS at the first use of the GPU.
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import torch

    torch.use_deterministic_algorithms(True)
    threads = os.environ.get("CVML_THREADS")
    if threads:
        torch.set_num_threads(int(threads))
    return torch


def _device(torch: Any, name: str) -> Any:
    device = torch.device(name)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("no GPU is visible; on the box, start the job with --gpu")
        fraction = float(os.environ.get("CVML_GPU_FRACTION", _GPU_FRACTION))
        torch.cuda.set_per_process_memory_fraction(fraction)
    return device
