"""Completion marks: a finished unit of work is kept, an unfinished one is never read.

A unit is a folder of parquet tables. :func:`write_unit` writes it beside its
final name, checks what reached the disk, writes the mark ``DONE.json`` and only
then renames the folder. So a process that dies at any moment leaves either a
whole unit or none; what it leaves behind starts with ``.tmp-`` and is never
read.

A unit counts only if its mark exists, its key matches and its files match the
sizes and SHA-256 sums in the mark. No mark: compute it. Another key:
:class:`OtherKey`, a refusal. Anything else wrong: :class:`Damaged`, a stop,
because damage is not what a crash leaves behind.
"""

import hashlib
import io
import json
import os
import re
import shutil
import time
import uuid
from collections.abc import Iterator, Mapping
from dataclasses import asdict, dataclass
from pathlib import Path

import polars as pl

MARK = "DONE.json"
# A mark renamed to this belongs to a unit whose recomputation gave another result.
DISTRUSTED = "DISTRUSTED.json"
# Names of units and tables. A leading dot is kept for temporary folders.
NAME = re.compile(r"[A-Za-z0-9_=-][A-Za-z0-9._=-]*")


@dataclass(frozen=True)
class Key:
    """What a unit was computed from."""

    commit: str
    settings_hash: str
    input_hash: str
    folds_digest: str | None = None


@dataclass(frozen=True)
class Mark:
    """What a finished unit's ``DONE.json`` records.

    ``files`` maps a file name to its size in bytes and its SHA-256, and
    ``finished_ns`` is the time it was finished, in nanoseconds since 1970.
    """

    key: Key
    files: dict[str, tuple[int, str]]
    finished_ns: int


class CheckpointError(Exception):
    """A unit that must not be used."""


class Missing(CheckpointError):
    """The unit has no mark: it has to be computed."""


class OtherKey(CheckpointError):
    """The unit was computed from something else."""


class Damaged(CheckpointError):
    """The unit is not what its mark says."""


def read_mark(folder: Path, key: Key) -> Mark | None:
    """The mark of a finished unit, after checking every file; ``None`` without a mark.

    ``folder`` is the unit's folder and ``key`` what it must have been computed from.
    Raises :class:`OtherKey` for another key, and :class:`Damaged` for a distrusted
    unit or a mark or file that is not what it should be.
    """
    if (folder / DISTRUSTED).exists():
        raise Damaged(
            f"{folder}: recomputing this unit gave another result ({DISTRUSTED}); "
            "find out why, then remove the folder"
        )
    try:
        text = (folder / MARK).read_bytes()
    except FileNotFoundError:
        return None
    except OSError as error:
        raise Damaged(f"{folder}: the mark cannot be read: {error}") from error
    try:
        raw = json.loads(text)
        files = {
            str(name): (int(entry["bytes"]), str(entry["sha256"]))
            for name, entry in raw["files"].items()
        }
        mark = Mark(Key(**raw["key"]), files, int(raw["finished_ns"]))
    except (ValueError, KeyError, TypeError, AttributeError) as error:
        raise Damaged(f"{folder}: the mark is not readable: {error!r}") from error
    if mark.key != key:
        wanted, found = asdict(key), asdict(mark.key)
        differs = ", ".join(name for name in wanted if wanted[name] != found[name])
        raise OtherKey(
            f"{folder}: made with another {differs}; refusing to use or replace it. "
            f"Found {found}, wanted {wanted}"
        )
    if not mark.files:
        raise Damaged(f"{folder}: the mark lists no file")
    for name, (size, digest) in mark.files.items():
        try:
            with (folder / name).open("rb") as handle:
                actual_size = os.fstat(handle.fileno()).st_size
                actual_digest = hashlib.file_digest(handle, "sha256").hexdigest()
        except OSError as error:
            raise Damaged(f"{folder}: {name} cannot be read: {error}") from error
        if actual_size != size:
            raise Damaged(f"{folder}: {name} has {actual_size} bytes, the mark says {size}")
        if actual_digest != digest:
            raise Damaged(f"{folder}: {name} does not match its SHA-256 in the mark")
    return mark


def load_unit(folder: Path, key: Key) -> dict[str, pl.DataFrame]:
    """The tables of a finished unit, by name.

    ``folder`` and ``key`` are as for :func:`read_mark`. Raises :class:`Missing` when
    the unit is not finished, and what :func:`read_mark` raises.
    """
    mark = read_mark(folder, key)
    if mark is None:
        raise Missing(f"{folder}: not finished")
    return {name.removesuffix(".parquet"): pl.read_parquet(folder / name) for name in mark.files}


def write_unit(folder: Path, key: Key, tables: Mapping[str, pl.DataFrame]) -> None:
    """Write a unit so that it appears whole, marked and checked, or not at all.

    ``folder`` is the unit's folder, ``key`` what the tables were computed from and
    ``tables`` maps a name to each table. A unit already finished under ``key`` is
    left as it is. A folder without a mark is replaced. Nulls are kept. Raises
    :class:`ValueError` for no table, a bad name, or a NaN or infinity, and what
    :func:`read_mark` raises.
    """
    if not tables:
        raise ValueError(f"{folder}: a unit needs at least one table")
    for name in (folder.name, *tables):
        if not NAME.fullmatch(name):
            raise ValueError(f"not a unit or table name: {name!r}")
    if read_mark(folder, key) is not None:
        return
    _make_folders(folder.parent)
    partial = folder.parent / f".tmp-{folder.name}-{uuid.uuid4().hex}"
    partial.mkdir()
    try:
        files = {f"{name}.parquet": _write_table(partial, name, t) for name, t in tables.items()}
        mark = partial / MARK
        mark.write_text(
            json.dumps(
                {"key": asdict(key), "files": files, "finished_ns": time.time_ns()}, indent=1
            )
        )
        _flush(mark)
        _flush(partial)
        # Looked at again: another process may have finished it meanwhile.
        if read_mark(folder, key) is not None:
            return
        if folder.exists():
            shutil.rmtree(folder)
        partial.rename(folder)
        _flush(folder.parent)
    finally:
        shutil.rmtree(partial, ignore_errors=True)


def distrust(folder: Path) -> None:
    """Take the mark off a unit whose result cannot be trusted, for good.

    ``folder`` is the unit's folder. Raises :class:`OSError` when it has no mark.
    """
    (folder / MARK).rename(folder / DISTRUSTED)
    _flush(folder)


def leaves(series: pl.Series, path: str) -> Iterator[tuple[str, pl.Series]]:
    """The flat series inside a column, with list lengths and struct nulls beside them.

    ``series`` is the column and ``path`` the name its parts are labelled from.
    Yields (label, series) pairs.
    """
    if isinstance(series.dtype, pl.List | pl.Array):
        if isinstance(series.dtype, pl.Array):
            series = series.cast(pl.List(series.dtype.inner))
        yield f"{path}.len", series.list.len()
        yield from leaves(series.explode(), f"{path}[]")
    elif isinstance(series.dtype, pl.Struct):
        yield f"{path}.is_null", series.is_null()
        for field in series.struct.fields:
            yield from leaves(series.struct.field(field), f"{path}.{field}")
    else:
        yield path, series


def _write_table(folder: Path, name: str, table: pl.DataFrame) -> dict[str, int | str]:
    """Write one table, flush it, read it back and check it."""
    path = folder / f"{name}.parquet"
    table.write_parquet(path)
    _flush(path)
    data = path.read_bytes()
    back = pl.read_parquet(io.BytesIO(data))
    if back.height != table.height:
        raise Damaged(f"{path}: {table.height} rows written, {back.height} read back")
    for column in back.get_columns():
        for label, leaf in leaves(column, column.name):
            if leaf.dtype.is_float() and not leaf.drop_nulls().is_finite().all():
                raise ValueError(f"table {name}: column {label} holds NaN or infinity")
    return {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}


def _flush(path: Path) -> None:
    """Make sure a file, or a folder's list of names, is on the disk."""
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _make_folders(folder: Path) -> None:
    missing = []
    while not folder.exists():
        missing.append(folder)
        folder = folder.parent
    for new in reversed(missing):
        new.mkdir(exist_ok=True)
        _flush(new.parent)
