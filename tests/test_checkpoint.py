"""Completion marks: whole and marked, or not read at all."""

import json
import math
import signal
import subprocess
import sys
import tempfile
from dataclasses import replace
from pathlib import Path

import polars as pl
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from polars.testing import assert_frame_equal

from cvml.checkpoint import (
    MARK,
    Damaged,
    Key,
    Missing,
    OtherKey,
    distrust,
    load_unit,
    read_mark,
    write_unit,
)

KEY = Key("c0ffee", "settings-1", "inputs-1", "folds-1")
TABLES = {
    "signal": pl.DataFrame({"cusip": ["a", "b", None], "signal": [0.25, -1.5, None]}),
    "fit": pl.DataFrame({"rows": [3], "loss": [[0.1, 0.2]]}),
}


def assert_tables(found: dict[str, pl.DataFrame]) -> None:
    assert found.keys() == TABLES.keys()
    for name, table in TABLES.items():
        assert_frame_equal(found[name], table)


def test_a_written_unit_reads_back_with_its_mark(tmp_path: Path) -> None:
    folder = tmp_path / "L1" / "2008-01"
    write_unit(folder, KEY, TABLES)
    assert_tables(load_unit(folder, KEY))
    mark = json.loads((folder / MARK).read_text())
    assert mark["key"]["folds_digest"] == "folds-1"
    for name, entry in mark["files"].items():
        assert entry["bytes"] == (folder / name).stat().st_size
        assert len(entry["sha256"]) == 64
    assert [path.name for path in folder.parent.iterdir()] == ["2008-01"]


def test_a_finished_unit_is_not_written_again(tmp_path: Path) -> None:
    write_unit(tmp_path / "u", KEY, TABLES)
    before = (tmp_path / "u" / MARK).read_bytes()
    write_unit(tmp_path / "u", KEY, {"other": pl.DataFrame({"x": [1]})})
    assert (tmp_path / "u" / MARK).read_bytes() == before
    assert_tables(load_unit(tmp_path / "u", KEY))


def test_C95_a_folder_without_a_mark_is_computed_again(tmp_path: Path) -> None:
    write_unit(tmp_path / "u", KEY, TABLES)
    (tmp_path / "u" / MARK).unlink()
    assert read_mark(tmp_path / "u", KEY) is None
    with pytest.raises(Missing):
        load_unit(tmp_path / "u", KEY)
    write_unit(tmp_path / "u", KEY, TABLES)
    assert_tables(load_unit(tmp_path / "u", KEY))


@pytest.mark.parametrize("field", ["commit", "settings_hash", "input_hash", "folds_digest"])
def test_C95_a_mark_of_another_key_is_refused_and_kept(tmp_path: Path, field: str) -> None:
    write_unit(tmp_path / "u", KEY, TABLES)
    other = replace(KEY, **{field: "something-else"})
    before = (tmp_path / "u" / MARK).read_bytes()
    for action in (read_mark, load_unit):
        with pytest.raises(OtherKey, match=field):
            action(tmp_path / "u", other)
    with pytest.raises(OtherKey, match="refusing"):
        write_unit(tmp_path / "u", other, TABLES)
    assert (tmp_path / "u" / MARK).read_bytes() == before


@settings(deadline=None, max_examples=200, suppress_health_check=[HealthCheck.too_slow])
@given(data=st.data())
def test_C95_any_cut_or_changed_byte_stops_the_reader(data: st.DataObject) -> None:
    with tempfile.TemporaryDirectory() as temp:
        folder = Path(temp) / "u"
        write_unit(folder, KEY, TABLES)
        path = folder / data.draw(st.sampled_from(["signal.parquet", "fit.parquet"]))
        content = path.read_bytes()
        at = data.draw(st.integers(0, len(content) - 1))
        if data.draw(st.booleans()):
            path.write_bytes(content[:at])
        else:
            flip = data.draw(st.integers(1, 255))
            path.write_bytes(content[:at] + bytes([content[at] ^ flip]) + content[at + 1 :])
        for action in (read_mark, load_unit):
            with pytest.raises(Damaged, match=path.name):
                action(folder, KEY)
        with pytest.raises(Damaged):
            write_unit(folder, KEY, TABLES)


@pytest.mark.parametrize(
    "content",
    [b"", b"{", b"[]", b'{"key": {}}', b'{"key": 1, "files": {}, "finished_ns": 1}'],
)
def test_C95_an_unreadable_mark_is_damage(tmp_path: Path, content: bytes) -> None:
    write_unit(tmp_path / "u", KEY, TABLES)
    (tmp_path / "u" / MARK).write_bytes(content)
    with pytest.raises(Damaged):
        read_mark(tmp_path / "u", KEY)


def test_C95_a_removed_file_is_damage(tmp_path: Path) -> None:
    write_unit(tmp_path / "u", KEY, TABLES)
    (tmp_path / "u" / "fit.parquet").unlink()
    with pytest.raises(Damaged, match=r"fit\.parquet"):
        read_mark(tmp_path / "u", KEY)


def test_a_distrusted_unit_is_neither_read_nor_replaced(tmp_path: Path) -> None:
    write_unit(tmp_path / "u", KEY, TABLES)
    distrust(tmp_path / "u")
    for action in (read_mark, load_unit):
        with pytest.raises(Damaged, match="another result"):
            action(tmp_path / "u", KEY)
    with pytest.raises(Damaged):
        write_unit(tmp_path / "u", KEY, TABLES)


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf])
@pytest.mark.parametrize(
    "column",
    [
        lambda v: pl.Series([1.0, v]),
        lambda v: pl.Series([1.0, v], dtype=pl.Float32),
        lambda v: pl.Series([[1.0], [2.0, v]]),
        lambda v: pl.Series([{"a": [1.0]}, {"a": [v]}]),
        lambda v: pl.Series([[1.0, 2.0], [v, 0.0]], dtype=pl.Array(pl.Float64, 2)),
    ],
)
def test_values_that_are_not_finite_leave_no_unit(tmp_path: Path, column, bad: float) -> None:
    with pytest.raises(ValueError, match="NaN or infinity"):
        write_unit(tmp_path / "u", KEY, {"t": pl.DataFrame({"x": column(bad)})})
    assert list(tmp_path.iterdir()) == []


def test_nulls_and_an_empty_table_are_kept(tmp_path: Path) -> None:
    empty = pl.DataFrame({"x": []}, schema={"x": pl.Float64})
    nulls = pl.DataFrame({"x": [None, [None, 1.0], []]}, schema={"x": pl.List(pl.Float64)})
    write_unit(tmp_path / "u", KEY, {"empty": empty, "nulls": nulls})
    found = load_unit(tmp_path / "u", KEY)
    assert_frame_equal(found["empty"], empty)
    assert_frame_equal(found["nulls"], nulls)


def test_bad_requests_are_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="at least one"):
        write_unit(tmp_path / "u", KEY, {})
    for folder, tables in ((tmp_path / ".u", TABLES), (tmp_path / "u", {"a/b": TABLES["fit"]})):
        with pytest.raises(ValueError, match="not a unit or table name"):
            write_unit(folder, KEY, tables)


# A writer that is killed at the n-th step it takes towards the disk.
KILLED_WRITER = """
import os, signal, sys
from pathlib import Path
import polars as pl
from cvml.checkpoint import Key, write_unit

folder, left = Path(sys.argv[1]), int(sys.argv[2])

def step():
    global left
    left -= 1
    if left == 0:
        os.kill(os.getpid(), signal.SIGKILL)

def wrap(owner, name, torn=False):
    real = getattr(owner, name)
    def wrapped(*args, **kwargs):
        global left
        if torn and left == 1:
            # Half of the file reaches the disk.
            real(*args, **kwargs)
            path = Path(args[1] if isinstance(args[0], pl.DataFrame) else args[0])
            os.truncate(path, path.stat().st_size // 2)
        step()
        result = real(*args, **kwargs)
        step()
        return result
    setattr(owner, name, wrapped)

wrap(pl.DataFrame, "write_parquet", torn=True)
wrap(Path, "write_text", torn=True)
wrap(Path, "mkdir")
wrap(Path, "rename")
wrap(os, "fsync")

tables = {
    "signal": pl.DataFrame({"cusip": ["a", "b", None], "signal": [0.25, -1.5, None]}),
    "fit": pl.DataFrame({"rows": [3], "loss": [[0.1, 0.2]]}),
}
write_unit(folder, Key("c0ffee", "settings-1", "inputs-1", "folds-1"), tables)
"""


@pytest.mark.parametrize("unmarked_folder_in_the_way", [False, True])
def test_C74_a_writer_killed_at_any_step_leaves_a_whole_unit_or_none(
    tmp_path: Path, unmarked_folder_in_the_way: bool
) -> None:
    script = tmp_path / "writer.py"
    script.write_text(KILLED_WRITER)
    seen = []
    for step in range(1, 100):
        folder = tmp_path / f"run{step}" / "stage" / "u"
        if unmarked_folder_in_the_way:
            folder.mkdir(parents=True)
            (folder / "signal.parquet").write_bytes(b"half")
        done = subprocess.run(
            [sys.executable, str(script), str(folder), str(step)], check=False, timeout=60
        )
        finished = read_mark(folder, KEY) is not None
        if finished:
            assert_tables(load_unit(folder, KEY))
        seen.append(finished)
        # What the dead writer left never stands in the way of the next one.
        write_unit(folder, KEY, TABLES)
        assert_tables(load_unit(folder, KEY))
        if done.returncode == 0:
            break
        assert done.returncode == -signal.SIGKILL
    else:
        pytest.fail("the writer never finished")
    # There was a kill before the unit appeared and one after it, and it never went away.
    assert seen == sorted(seen)
    assert seen.count(False) >= 10
    assert seen.count(True) >= 2
