#!/usr/bin/env python3
"""Say whether two folders hold the same result tables.

    compare_tables.py <folder> <folder> --tolerance 1e-9
        [--leave-out-column <name>] [--leave-out-file <name>]

Every ``*.csv`` file in or below the two folders is compared, and no other file is opened. Both
options may be given more than once; a file is named by its path inside the folder.

Two numbers agree when their difference is at most the tolerance times the largest of 1 and their
sizes: relative for large numbers, absolute near zero. Everything else must be the same text:
words, dates, whole numbers (counts), missing values, row order and column names.

Exit status: 0 everything compared agrees, 1 something does not, 2 wrong arguments.
"""

from __future__ import annotations

import argparse
import math
import re
from collections.abc import Sequence
from pathlib import Path

import polars as pl

# Written with a point or an exponent. A whole number is a count and has to match as text.
_DECIMAL = re.compile(r"[+-]?(\d+\.\d*([eE][+-]?\d+)?|\.\d+([eE][+-]?\d+)?|\d+[eE][+-]?\d+)")


def difference(one: str | None, other: str | None) -> float | None:
    """``|a - b| / max(1, |a|, |b|)`` of two decimal numbers, or None.

    ``one`` and ``other`` are the texts of two cells. None when they are not both
    finite decimal numbers.
    """
    if not (one and other and _DECIMAL.fullmatch(one) and _DECIMAL.fullmatch(other)):
        return None
    a, b = float(one), float(other)
    if not (math.isfinite(a) and math.isfinite(b)):  # a hash can look like 1e999
        return None
    return abs(a - b) / max(1.0, abs(a), abs(b))


def _shown(cell: str | None) -> str:
    return "missing" if cell is None else repr(cell)


def compare_file(
    one: Path, other: Path, tolerance: float, leave_out: set[str]
) -> tuple[float, list[str], set[str]]:
    """Compare two CSV files cell by cell.

    ``one`` and ``other`` are the files, ``tolerance`` is the largest difference of
    two numbers that counts as the same and ``leave_out`` names columns not to
    compare. Returns the largest difference of two numbers, one message per place
    that fails, and the columns left out. A file that can not be read is a failure.
    """
    tables = []
    for path in (one, other):
        try:
            # Every cell as text; a missing value stays apart from an empty text.
            tables.append(pl.read_csv(path, infer_schema=False))
        except (OSError, pl.exceptions.PolarsError) as error:
            return 0.0, [f"cannot read {path}: {str(error).splitlines()[0]}"], set()
    left_out = leave_out & {name for table in tables for name in table.columns}
    a, b = (table.drop(leave_out, strict=False) for table in tables)

    failures = []
    if a.columns != b.columns:
        failures.append(f"column names: {a.columns} against {b.columns}")
    if a.height != b.height:
        failures.append(f"number of rows: {a.height} against {b.height}")
    largest = 0.0
    for name in (name for name in a.columns if name in b.columns):
        for row, (x, y) in enumerate(zip(a[name], b[name], strict=False), start=1):
            if x == y:
                continue
            gap = difference(x, y)
            if gap is not None:
                largest = max(largest, gap)
            if gap is None or gap > tolerance:
                size = "" if gap is None else f" (difference {gap:.3g})"
                place = f"row {row}, column {name!r}"
                failures.append(f"{place}: {_shown(x)} against {_shown(y)}{size}")
    return largest, failures, left_out


def _tolerance(text: str) -> float:
    value = float(text)
    if not 0 <= value < math.inf:
        raise argparse.ArgumentTypeError("must be a finite number, 0 or more")
    return value


def main(argv: Sequence[str] | None = None) -> int:
    """Compare two folders; the exit code is 0 when everything compared agrees.

    ``argv`` are the arguments, by default those of the command line. Returns 1 when
    something differs; wrong arguments exit with 2.
    """
    parser = argparse.ArgumentParser(description="Compare two folders of result tables.")
    parser.add_argument("folders", nargs=2, type=Path, metavar="folder")
    parser.add_argument("--tolerance", type=_tolerance, required=True)
    parser.add_argument("--leave-out-column", action="append", default=[], metavar="name")
    parser.add_argument("--leave-out-file", action="append", default=[], metavar="name")
    args = parser.parse_args(argv)

    same = True
    tables: list[dict[str, Path]] = []
    others: set[str] = set()
    present: set[str] = set()
    for folder in args.folders:
        files = {p.relative_to(folder).as_posix(): p for p in folder.rglob("*") if p.is_file()}
        csv = {name for name in files if name.lower().endswith(".csv")}
        present |= csv
        others |= files.keys() - csv
        tables.append({name: files[name] for name in csv - set(args.leave_out_file)})
        if not tables[-1]:
            print(f"FAIL: no CSV table to compare in {folder}")
            same = False

    for name in args.leave_out_file:
        print(f"left out: file {name}" + ("" if name in present else " (there is no such table)"))
    for name in sorted(others):
        print(f"not opened, not a CSV file: {name}")

    columns: set[str] = set()
    for name in sorted(tables[0].keys() | tables[1].keys()):
        missing = [
            folder for folder, held in zip(args.folders, tables, strict=True) if name not in held
        ]
        if missing:
            print(f"{name}: FAIL, not in {missing[0]}")
            same = False
            continue
        largest, failures, left_out = compare_file(
            tables[0][name], tables[1][name], args.tolerance, set(args.leave_out_column)
        )
        for column in sorted(left_out):
            print(f"left out: column {column!r} of {name}")
        columns |= left_out
        verdict = f"FAIL, {len(failures)} found" if failures else "ok"
        print(f"{name}: largest difference {largest:.3g}, {verdict}")
        for failure in failures:
            print(f"  {failure}")
        same = same and not failures
    for column in args.leave_out_column:
        if column not in columns:
            print(f"left out: column {column!r} (no compared table has it)")

    print("same results" if same else "NOT the same results")
    return 0 if same else 1


if __name__ == "__main__":
    raise SystemExit(main())
