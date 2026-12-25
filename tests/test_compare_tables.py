"""``scripts/compare_tables.py``: planted differences of every kind are found."""

import importlib.util
import math
import subprocess
import sys
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory

import polars as pl
import pytest
from hypothesis import given
from hypothesis import strategies as st

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "compare_tables.py"


def _load():
    spec = importlib.util.spec_from_file_location("compare_tables", SCRIPT)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


compare = _load()

TABLE = {
    "model": ["L1", "M1", "M2"],
    "month": [date(2008, 1, 31), date(2008, 2, 29), date(2008, 3, 31)],
    "bonds": [1200, 1300, 1400],
    "sharpe": [1234.5, 0.0, None],
    "note": ["a", "", None],
}


def _write(folder: Path, table: pl.DataFrame, name: str = "main.csv") -> Path:
    path = folder / name
    path.parent.mkdir(parents=True, exist_ok=True)
    table.write_csv(path, float_precision=10)
    return path


def _changed(column: str, row: int, value: object) -> pl.DataFrame:
    values = list(TABLE[column])
    values[row] = value
    return pl.DataFrame({**TABLE, column: values}, strict=False)


@pytest.fixture
def pair(tmp_path: Path) -> tuple[Path, Path]:
    folders = tmp_path / "one", tmp_path / "two"
    for folder in folders:
        _write(folder, pl.DataFrame(TABLE))
    return folders


def _run(pair: tuple[Path, Path], *options: str, tolerance: str = "1e-9") -> int:
    return compare.main([str(pair[0]), str(pair[1]), "--tolerance", tolerance, *options])


def test_equal_folders_agree_and_each_file_gets_its_largest_difference(pair, capsys) -> None:
    for folder in pair:
        _write(folder, pl.DataFrame(TABLE), "sub/other.csv")
    assert _run(pair) == 0
    out = capsys.readouterr().out
    assert "main.csv: largest difference 0, ok" in out
    assert "sub/other.csv: largest difference 0, ok" in out
    assert out.endswith("same results\n")


@pytest.mark.parametrize(
    ("column", "row", "value", "place"),
    [
        ("sharpe", 0, 1234.5 * (1 + 3e-9), "row 1, column 'sharpe'"),  # relative
        ("sharpe", 1, 3e-9, "row 2, column 'sharpe'"),  # absolute, near zero
        ("model", 2, "m2", "row 3, column 'model'"),
        ("month", 0, date(2008, 1, 30), "row 1, column 'month'"),
        ("bonds", 2, 1401, "row 3, column 'bonds'"),
        ("sharpe", 2, 0.0, "row 3, column 'sharpe': missing against '0.0000000000'"),
        ("sharpe", 0, None, "row 1, column 'sharpe'"),
        ("sharpe", 1, float("nan"), "row 2, column 'sharpe'"),
        ("note", 1, None, "row 2, column 'note': '' against missing"),
    ],
)
def test_a_planted_difference_is_found(pair, capsys, column, row, value, place) -> None:
    _write(pair[1], _changed(column, row, value))
    assert _run(pair) == 1
    out = capsys.readouterr().out
    assert "main.csv:" in out and "FAIL, 1 found" in out
    assert place in out


def test_a_count_is_exact_however_large_and_a_count_is_not_a_number(pair, capsys) -> None:
    _write(pair[0], _changed("bonds", 0, 10**12))
    _write(pair[1], _changed("bonds", 0, 10**12 + 1))
    assert _run(pair, tolerance="1e-6") == 1
    _write(pair[0], pl.DataFrame(TABLE))
    _write(pair[1], pl.DataFrame(TABLE).with_columns(pl.col("bonds").cast(pl.Float64)))
    assert _run(pair, tolerance="1e-6") == 1
    assert "'1200' against '1200.0000000000'" in capsys.readouterr().out


@pytest.mark.parametrize("cells", [("1234e999", "1235e999"), ("ab12", "ab13"), ("inf", "-inf")])
def test_a_text_that_is_no_finite_number_is_exact(cells) -> None:
    assert compare.difference(*cells) is None


def test_the_tolerance_decides_and_the_largest_difference_is_printed(pair, capsys) -> None:
    _write(pair[1], _changed("sharpe", 0, 1234.5 * (1 + 5e-7)))
    assert _run(pair, tolerance="1e-6") == 0
    assert "main.csv: largest difference 5e-07, ok" in capsys.readouterr().out
    assert _run(pair, tolerance="1e-9") == 1
    assert "(difference 5e-07)" in capsys.readouterr().out


def test_every_place_is_printed(pair, capsys) -> None:
    _write(pair[1], pl.DataFrame(TABLE).with_columns(model=pl.lit("x")))
    assert _run(pair) == 1
    out = capsys.readouterr().out
    assert all(f"row {row}, column 'model'" in out for row in (1, 2, 3))


@pytest.mark.parametrize(
    ("table", "message"),
    [
        (pl.DataFrame(TABLE)[[1, 0, 2]], "row 1, column 'model': 'L1' against 'M1'"),
        (pl.DataFrame(TABLE).head(2), "number of rows: 3 against 2"),
        (pl.DataFrame(TABLE).rename({"note": "Note"}), "column names:"),
        (pl.DataFrame(TABLE).select("month", pl.exclude("month")), "column names:"),
        (pl.DataFrame(TABLE).drop("note"), "column names:"),
    ],
)
def test_row_order_and_columns_are_exact(pair, capsys, table, message) -> None:
    _write(pair[1], table)
    assert _run(pair) == 1
    assert message in capsys.readouterr().out


@pytest.mark.parametrize("side", [0, 1])
def test_a_missing_or_extra_file_fails(pair, capsys, side) -> None:
    _write(pair[side], pl.DataFrame(TABLE), "extra.csv")
    assert _run(pair) == 1
    assert f"extra.csv: FAIL, not in {pair[1 - side]}" in capsys.readouterr().out


def test_an_empty_or_absent_folder_fails(tmp_path: Path, capsys) -> None:
    empty, absent = tmp_path / "empty", tmp_path / "absent"
    empty.mkdir()
    assert _run((empty, empty)) == 1
    assert _run((empty, absent)) == 1
    assert f"no CSV table to compare in {absent}" in capsys.readouterr().out


@pytest.mark.parametrize("content", [b"", b"a,b\n1,2,3\n", b"a\n\xff\n"])
def test_a_table_that_cannot_be_read_fails(pair, capsys, content) -> None:
    for folder in pair:
        (folder / "main.csv").write_bytes(content)
    assert _run(pair) == 1
    assert "cannot read" in capsys.readouterr().out


def test_what_is_left_out_is_printed(pair, capsys) -> None:
    _write(pair[1], pl.DataFrame(TABLE).with_columns(notes=pl.lit("late"), extra=pl.lit(1)))
    _write(pair[0], pl.DataFrame(TABLE), "attrition.csv")
    options = ["--leave-out-column", "notes", "--leave-out-column", "extra"]
    options += ["--leave-out-column", "typo", "--leave-out-file", "attrition.csv"]
    options += ["--leave-out-file", "gone.csv"]
    assert _run(pair, *options) == 0
    out = capsys.readouterr().out
    assert "left out: column 'notes' of main.csv" in out
    assert "left out: column 'extra' of main.csv" in out
    assert "left out: column 'typo' (no compared table has it)" in out
    assert "left out: file attrition.csv\n" in out
    assert "left out: file gone.csv (there is no such table)" in out


def test_leaving_out_every_table_fails(pair) -> None:
    assert _run(pair, "--leave-out-file", "main.csv") == 1


def test_only_csv_files_are_opened(pair, capsys) -> None:
    record = pair[0] / "HOLDOUT_OPENED.json"
    record.write_text("not read")
    record.chmod(0)
    assert _run(pair) == 0
    assert "not opened, not a CSV file: HOLDOUT_OPENED.json" in capsys.readouterr().out


@pytest.mark.parametrize("tolerance", ["inf", "nan", "-1e-9", "small"])
def test_a_tolerance_that_could_hide_anything_is_refused(pair, tolerance) -> None:
    with pytest.raises(SystemExit) as stopped:
        _run(pair, f"--tolerance={tolerance}")
    assert stopped.value.code == 2


@pytest.mark.parametrize(("value", "code"), [("a", 0), ("b", 1)])
def test_the_command_gives_the_exit_code(pair, value, code) -> None:
    _write(pair[1], _changed("note", 0, value))
    command = [sys.executable, str(SCRIPT), str(pair[0]), str(pair[1]), "--tolerance", "1e-9"]
    assert subprocess.run(command, capture_output=True, check=False).returncode == code


# Small, ordinary and large sizes of both signs.
numbers = st.floats(-1e12, 1e12) | st.floats(-1e-6, 1e-6)


@given(numbers, numbers, st.sampled_from([0.0, 1e-9, 1e-6]))
def test_two_numbers_agree_exactly_by_the_rule(a: float, b: float, tolerance: float) -> None:
    gap = compare.difference(repr(a), repr(b))
    assert gap is not None
    assert (gap <= tolerance) == (abs(a - b) / max(1.0, abs(a), abs(b)) <= tolerance)
    if not math.isclose(gap, tolerance, rel_tol=1e-9):  # rounding at the boundary itself
        assert (gap <= tolerance) == math.isclose(a, b, rel_tol=tolerance, abs_tol=tolerance)


@given(
    st.lists(st.tuples(st.integers(0, 3), st.floats(-3, 3)), min_size=2, max_size=8),
    st.data(),
)
def test_rows_out_of_order_are_found(rows: list[tuple[int, float]], data: st.DataObject) -> None:
    other = data.draw(st.permutations(rows))
    with TemporaryDirectory() as folder:
        paths = []
        for name, content in (("one.csv", rows), ("two.csv", other)):
            table = pl.DataFrame(content, schema=["count", "value"], orient="row")
            paths.append(_write(Path(folder), table, name))
        failures = compare.compare_file(*paths, 1e-9, set())[1]
    moved = any(
        x[0] != y[0] or compare.difference(f"{x[1]:.10f}", f"{y[1]:.10f}") > 1e-9
        for x, y in zip(rows, other, strict=True)
    )
    assert bool(failures) == moved
