"""Fill the numbers of a text from the result files.

    python scripts/fill_numbers.py TEMPLATE TEXT [--check]

TEMPLATE holds placeholders; TEXT is the finished text that the script writes from it.
A placeholder names a CSV file, a row, a column and a format:

    {{results/checks.csv; name=long_only_forced_sales_ig; value; .1%}}

* file: from the top of the repository.
* row: ``column=value`` conditions, separated by commas, compared as text. Exactly one
  row must fit them all. A value may hold commas: only one before ``column=`` separates.
* column: the column of that row to put in.
* format: a Python format for the number, such as ``.2f``, ``,.0f`` or ``.1%``; ``s``
  puts the text of the cell in as it is. An empty cell can not be filled in, nor can
  ``nan`` or ``inf`` as a number.

A TEXT named README.md is written only between ``<!-- numbers:start -->`` and
``<!-- numbers:end -->``; the rest of it is left alone.

With ``--check`` nothing is written. It fails if TEXT is not what TEMPLATE gives, if a
placeholder can not be filled, or if TEMPLATE has a number outside the placeholders
that is not in :data:`CONSTANTS`. Digits that are part of a name (M1, vol12), of a web
address, or that number a list are not numbers.
"""

import argparse
import csv
import math
import re
import sys
from collections.abc import Sequence
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
START, END = "<!-- numbers:start -->", "<!-- numbers:end -->"

# The only numbers a text may state by itself, each as the words it stands in, with the
# reason. They are fixed by the design of the study or name a source; none is a result.
CONSTANTS = {
    "2002": "first year of the data",
    "2007": "last year of the warm-up",
    "2008": "first year of the development period; also the 2008 crisis",
    "2009": "end of the 2008-09 crisis years",
    "2018": "last year of the development period",
    "2019": "first year of the holdout",
    "2025": "last year of the data",
    "95%": "level of every interval",
    "5%": "level of the decision test",
    "80%": "power at which the smallest detectable edge is stated",
    "12 months": "training window of the main protocol",
    "CC BY 4.0": "name of the licence of the data",
}

_PLACEHOLDER = re.compile(r"\{\{(.*?)\}\}", re.DOTALL)
# Longest first, so that "95%" is not taken for "5%" after a "9".
_ALLOWED = re.compile(
    r"(?<!\w)(?<!\d[.,])(?:"
    + "|".join(re.escape(words) for words in sorted(CONSTANTS, key=len, reverse=True))
    + r")(?![\w%])(?![.,]\d)"
)
_NOT_NUMBERS = re.compile(
    r"\]\([^)\s]*\)"  # the target of a link
    r"|https?://[^\s)>]+"
    r"|^[ \t]*\d{1,2}\.(?=[ \t])",  # the marker of a numbered list
    re.MULTILINE,
)
_NUMBER = re.compile(r"(?<![A-Za-z0-9_])\d+(?:[.,]\d+)*")


def _value(placeholder: str, root: Path) -> str:
    """The text that stands for one placeholder. Raises ``ValueError`` with the reason."""
    fields = [field.strip() for field in placeholder.split(";")]
    if len(fields) != 4:
        raise ValueError("needs file; row; column; format")
    file, row, column, spec = fields
    wanted = {}
    for condition in re.split(r",(?=\s*\w+\s*=)", row):
        name, separator, value = condition.partition("=")
        if not separator:
            raise ValueError(f"row condition {condition.strip()!r} is not column=value")
        wanted[name.strip()] = value.strip()
    try:
        with (root / file).open(encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            header = reader.fieldnames or []
            rows = list(reader)
    except OSError as error:
        raise ValueError(f"can not read {file}: {error.strerror}") from error
    for name in (*wanted, column):
        if name not in header:
            raise ValueError(f"{file} has no column {name!r}")
    fit = [r for r in rows if all(r[name] == value for name, value in wanted.items())]
    if len(fit) != 1:
        raise ValueError(f"{len(fit)} rows of {file} fit {row!r}, not one")
    cell = fit[0][column]
    if not cell:
        raise ValueError(f"the cell of {column!r} is empty")
    if spec.endswith("s"):
        return format(cell, spec)
    number = float(cell)
    if not math.isfinite(number):
        raise ValueError(f"the cell of {column!r} is {cell}, not a finite number")
    return format(number, spec)


def _line(text: str, position: int) -> int:
    return text.count("\n", 0, position) + 1


def fill(template: str, root: Path = ROOT) -> tuple[str, list[str]]:
    """The template with every placeholder filled, and what could not be filled.

    ``template`` is the text with placeholders and ``root`` the folder their file
    names start from. Returns the filled text and one message per problem; a
    placeholder that can not be filled leaves nothing in its place.
    """
    problems: list[str] = []

    def replace(match: re.Match[str]) -> str:
        try:
            return _value(match[1], root)
        except ValueError as error:
            problems.append(f"line {_line(template, match.start())}: {match[0]}: {error}")
            return ""

    filled = _PLACEHOLDER.sub(replace, template)
    if "{{" in _PLACEHOLDER.sub("", template):
        problems.append("a '{{' has no closing '}}'")
    return filled, problems


def loose_numbers(template: str) -> list[str]:
    """Every number that neither a placeholder nor a constant accounts for.

    ``template`` is the text with placeholders. Returns one message per number, with
    its line.
    """

    def blank(match: re.Match[str]) -> str:
        # Keeps the line numbers.
        return re.sub(r"[^\n]", " ", match[0])

    rest = template
    for pattern in (_PLACEHOLDER, _NOT_NUMBERS, _ALLOWED):
        rest = pattern.sub(blank, rest)
    return [
        f"line {_line(rest, m.start())}: the number {m[0]} comes from no file"
        for m in _NUMBER.finditer(rest)
    ]


def _between_marks(old: str, filled: str) -> str:
    """``old`` with what stands between the two marks replaced by ``filled``."""
    if old.count(START) != 1 or old.count(END) != 1 or old.index(START) > old.index(END):
        raise ValueError(f"needs one {START} and after it one {END}")
    head, rest = old.split(START)
    tail = rest.split(END)[1]
    body = filled.strip("\n")
    return f"{head}{START}\n{body}\n{END}{tail}"


def main(argv: Sequence[str] | None = None, root: Path = ROOT) -> int:
    """Fill a text, or with ``--check`` compare it; the exit code is 0 or 1.

    ``argv`` are the arguments, by default those of the command line, and ``root``
    is the folder the file names in the placeholders start from. Raises
    :class:`OSError` when the template can not be read.
    """
    parser = argparse.ArgumentParser(
        prog="fill_numbers.py",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("template", type=Path)
    parser.add_argument("text", type=Path)
    parser.add_argument("--check", action="store_true", help="write nothing, only compare")
    args = parser.parse_args(argv)

    template = args.template.read_text(encoding="utf-8")
    expected, problems = fill(template, root)
    old = args.text.read_text(encoding="utf-8") if args.text.exists() else None
    if args.text.name == "README.md":
        try:
            expected = _between_marks(old or "", expected)
        except ValueError as error:
            problems.append(f"{args.text}: {error}")
    if args.check:
        problems += loose_numbers(template)
        # Only if everything could be filled is there a text to compare with.
        if not problems and old != expected:
            problems.append(f"{args.text} is out of date: run again without --check")
    for problem in problems:
        print(problem, file=sys.stderr)
    if problems:
        return 1
    if not args.check:
        args.text.write_text(expected, encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
